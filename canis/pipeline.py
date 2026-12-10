"""CANIS: generation-assisted 3D canonicalization."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from third_party.fcgf import FCGF

from .anchors import find_anchors
from .front import correct_front
from .generator import ProxyGenerator
from .registration import register
from .renderer import NUM_DIRECTIONS, ROLL_STEP, Renderer, crop_foreground, rotate_image
from .selector import ViewSelector, select_views

# Rotation from the proxy voxel grid to the canonical frame (+Y up, +X front).
GRID_TO_CANONICAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@dataclass
class View:
    direction: int
    roll: int
    image: Image.Image       # conditioning image
    mask: np.ndarray
    point_ids: np.ndarray    # input point visible at each pixel, -1 if none


@dataclass
class Result:
    rotation: np.ndarray     # canonical = rotation @ input
    score: float             # registration score of the first pass
    view: View               # selected view


class CanisPipeline:
    def __init__(self, config, checkpoint_dir="checkpoints", front_correction=False, device="cuda",
                 load_selector=True):
        checkpoint_dir = Path(checkpoint_dir)
        self.config, self.device = config, device
        self.generator = ProxyGenerator(checkpoint_dir, config["generation"], device)
        self.selector = None
        if load_selector:
            self.selector = ViewSelector(
                checkpoint_dir / "view_selector.safetensors", heads=("up", "informativeness")).to(device)
        self.front_model = None
        if front_correction:
            self.front_model = ViewSelector(
                checkpoint_dir / "view_selector_front.safetensors", heads=("front",)).to(device)
        self.fcgf = FCGF()
        self.fcgf.load_state_dict(load_file(checkpoint_dir / "fcgf.safetensors"))
        self.fcgf.to(device).eval()

    def __call__(self, shape, num_views=1, style=None, shape_guidance=False):
        """Canonicalize a `Shape`. Returns a `Result`, or None if the registration fails for every view.

        num_views: number of independently evaluated candidate views (1 for top-1, 3 for top-3); the highest-scoring
            pose is kept.
        style: how point clouds are rendered for generation, "color" or "shaded". Colors are used by default
            if the input has them. The view selector always sees gray points.
        shape_guidance: if True, run the optional shape-guided second pass (Supp. Sec. S1.6).
        """
        if self.selector is None:
            raise RuntimeError("View selector was not loaded (load_selector=False).")
        if style is None:
            style = "shaded" if shape.colors is None else "color"
        renderer = Renderer(shape, self.config["render"], self.device)

        # View selection
        images, world_to_view = self._render_directions(renderer)
        scores = self.selector(images, world_to_view)
        cameras = world_to_view.cpu().numpy().astype(np.float64)
        candidates = select_views(scores["informativeness"], scores["up"], cameras, num_views)

        # First pass: generate a proxy from each selected view and register the input to it
        pose, score, view = None, -np.inf, None
        for direction, roll in candidates:
            candidate = self._condition_view(renderer, direction, roll, style)
            candidate_pose, candidate_score = self._estimate_pose(shape.points, candidate)
            if candidate_score > score:
                pose, score, view = candidate_pose, candidate_score, candidate
        if pose is None:
            return None
        rotation = pose[:3, :3]

        # Optional second pass: shape-guided refinement starting from the first-pass pose
        if shape_guidance:
            refined, _ = self._estimate_pose(shape.points, view, initial_pose=pose)
            if refined is not None:
                refined = refined[:3, :3]
                if rotation_angle(refined, rotation) <= self.config["shape_guidance"]["max_angle"]:
                    rotation = refined

        if self.front_model is not None:
            logits = torch.from_numpy(self.front_model(images, world_to_view)["front"])
            probs = logits.softmax(-1).numpy().round(4)
            rotation = correct_front(rotation, cameras, probs, self.config["front_correction"]["threshold"])
        return Result(rotation, score, view)

    def _render_directions(self, renderer):
        images = [crop_foreground(*renderer.render(d))[0] for d in range(NUM_DIRECTIONS)]
        images = torch.from_numpy(np.stack([np.asarray(image) for image in images])).permute(0, 3, 1, 2)
        world_to_view = np.stack([renderer.world_to_view(d) for d in range(NUM_DIRECTIONS)])
        return images.to(self.device), torch.from_numpy(world_to_view).to(self.device)

    def _condition_view(self, renderer, direction, roll, style):
        image, mask = renderer.render(direction, style)
        point_ids = renderer.point_ids(direction)
        angle = -ROLL_STEP * roll
        image = rotate_image(image, angle, fill=image[0, 0])
        mask = rotate_image(mask, angle, fill=0)
        point_ids = rotate_image(point_ids, angle, fill=-1)
        return View(direction, roll, *crop_foreground(image, mask, point_ids))

    def _estimate_pose(self, points, view, initial_pose=None):
        """Generate a proxy from `view` and register `points` to it; returns (pose, score), pose None on failure.

        With an initial pose, the generation is guided by the input shape and the pose is refined.
        """
        seed = self.config["seed"]
        guidance = {}
        if initial_pose is not None:
            settings = self.config["shape_guidance"]
            aligned = points @ initial_pose[:3, :3].T @ GRID_TO_CANONICAL
            guidance = {"cfg_strength": settings["cfg_strength"], "alpha": settings["alpha"],
                        "reference": self.generator.encode_shape(aligned)}
        try:
            proxy = self.generator.generate(view.image, seed, **guidance)
        except RuntimeError as error:
            if "int32 range" not in str(error):
                raise
            return None, -np.inf
        if proxy is None or len(proxy.voxels) == 0:
            return None, -np.inf

        source_ids, target_ids = find_anchors(proxy, view.mask, view.point_ids, self.config["anchors"], seed)
        if len(source_ids) < 3:
            return None, -np.inf
        target = match_bounding_box(proxy.voxels.astype(np.float64) @ GRID_TO_CANONICAL.T, points)
        return register(
            points, target, source_ids, target_ids, self.fcgf, self.config["registration"], initial_pose)


def match_bounding_box(points, reference):
    """Scale and center `points` to the bounding-box diagonal and center of `reference`."""
    scale = np.linalg.norm(np.ptp(reference, axis=0)) / np.linalg.norm(np.ptp(points, axis=0))
    center = (points.min(0) + points.max(0)) * 0.5
    reference_center = (reference.min(0) + reference.max(0)) * 0.5
    return ((points - center) * scale + reference_center).astype(np.float32)


def rotation_angle(A, B):
    """Geodesic angle between two rotations in degrees."""
    return np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
