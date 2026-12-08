"""Candidate views: 12 directions on the sphere x 12 in-plane rolls (30 degrees apart)."""
import numpy as np
import torch
from PIL import Image
from pytorch3d.renderer import (
    AlphaCompositor, BlendParams, FoVOrthographicCameras, MeshRasterizer, PointLights, PointsRasterizationSettings,
    PointsRasterizer, PointsRenderer, RasterizationSettings, SoftPhongShader, look_at_view_transform)
from pytorch3d.structures import Meshes, Pointclouds

from .shape import GRAY

NUM_DIRECTIONS = 12
NUM_ROLLS = 12
ROLL_STEP = 360 // NUM_ROLLS
CAMERA_DISTANCE = 100.0
PICK_RADIUS = 2 * 15 / 512   # splat radius for picking input points (NDC)


def normalize(vector):
    return vector / np.linalg.norm(vector)


def view_directions():
    """Fibonacci sphere; returns the direction to the camera and the image-up vector of each view."""
    k = np.arange(NUM_DIRECTIONS) + 0.5
    y = 1 - 2 * k / NUM_DIRECTIONS
    phi = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - y * y)
    directions = np.stack([r * np.cos(phi), y, r * np.sin(phi)], axis=1)
    ups = []
    for d in directions:
        up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) <= 0.98 else np.array([0.0, 0.0, 1.0])
        ups.append(normalize(up - (up @ d) * d))
    return directions, np.stack(ups)


class Renderer:
    """Orthographic renderer of one shape.

    Point clouds have three styles: "gray" (uniform gray), "shaded" (gray with a headlight) and "color".
    """

    def __init__(self, shape, config, device="cuda"):
        self.device = device
        self.image_size = config["image_size"]
        self.point_radius = config["point_radius"]
        self.directions, self.ups = view_directions()

        self.points = torch.as_tensor(shape.points).float().to(device)[None]
        self.normals = torch.as_tensor(shape.normals, dtype=torch.float32, device=device)
        self.colors = None if shape.colors is None else torch.as_tensor(shape.colors).float().to(device)
        self.mesh = None
        extent = self.points[0]
        if shape.mesh is not None:
            # vertex normals from the CPU mesh
            self.mesh = Meshes(
                verts=[v.to(device) for v in shape.mesh.verts_list()],
                faces=[f.to(device) for f in shape.mesh.faces_list()],
                textures=shape.mesh.textures.to(device),
                verts_normals=[shape.mesh.verts_normals_packed().to(device)])
            extent = self.mesh.verts_packed()
        low, high = extent.min(0).values.tolist(), extent.max(0).values.tolist()
        self.center = tuple(0.5 * (a + b) for a, b in zip(low, high))

    def _eye(self, view):
        return tuple(np.asarray(self.center) + CAMERA_DISTANCE * normalize(self.directions[view]))

    def _camera(self, view):
        R, T = look_at_view_transform(
            eye=[self._eye(view)], at=[self.center], up=[tuple(self.ups[view])], device=self.device)
        return FoVOrthographicCameras(
            device=self.device, R=R, T=T, znear=100.0, zfar=-100.0, max_y=100.0, min_y=-100.0,
            max_x=100.0, min_x=-100.0, scale_xyz=100 * np.ones((1, 3)))

    def world_to_view(self, view):
        return self._camera(view).R[0].T.cpu().numpy()

    @torch.no_grad()
    def render(self, view, style="gray"):
        """Return the image (H, W, 3) and the mask (H, W) of view direction `view`, both uint8."""
        if self.mesh is None:
            return self._render_points(view, style)
        return self._render_mesh(view)

    def _render_mesh(self, view):
        camera = self._camera(view)
        settings = RasterizationSettings(
            image_size=self.image_size, blur_radius=0.0, faces_per_pixel=1, bin_size=0, cull_backfaces=False)
        fragments = MeshRasterizer(camera, settings)(self.mesh)
        lights = PointLights(
            device=self.device, ambient_color=((0.72,) * 3,), diffuse_color=((0.28,) * 3,),
            specular_color=((0.03,) * 3,), location=[self._eye(view)])
        shader = SoftPhongShader(
            device=self.device, cameras=camera, lights=lights, blend_params=BlendParams(1e-4, 1e-8, (1.0, 1.0, 1.0)))
        image = shader(fragments, self.mesh)[0, ..., :3].clamp(0.0, 1.0) * 255.0
        mask = fragments.pix_to_face[0, ..., 0] >= 0
        return image.byte().cpu().numpy(), mask.byte().cpu().numpy() * 255

    def _render_points(self, view, style):
        if style == "color":
            features = self.colors
        else:
            features = torch.full_like(self.points[0], GRAY)
            if style == "shaded":
                direction = torch.as_tensor(
                    normalize(self.directions[view]), dtype=torch.float32, device=self.device)
                features = features * (0.35 + 0.65 * (self.normals @ direction).abs()[:, None])
        cloud = Pointclouds(points=self.points, features=features[None])
        rasterizer = self._point_rasterizer(view, self.point_radius, points_per_pixel=10)
        compositor = AlphaCompositor(background_color=(1.0, 1.0, 1.0))
        image = PointsRenderer(rasterizer, compositor)(cloud)[0, ..., :3].cpu().numpy()
        mask = (rasterizer(cloud).idx[0, ..., 0] >= 0).cpu().numpy()
        return (image * 255).clip(0, 255).astype(np.uint8), mask.astype(np.uint8) * 255

    def _point_rasterizer(self, view, radius, points_per_pixel):
        settings = PointsRasterizationSettings(
            image_size=self.image_size, radius=radius, points_per_pixel=points_per_pixel, bin_size=0)
        return PointsRasterizer(cameras=self._camera(view), raster_settings=settings)

    @torch.no_grad()
    def point_ids(self, view):
        """Index of the input point visible at each pixel (H, W); -1 for the background."""
        rasterizer = self._point_rasterizer(view, PICK_RADIUS, points_per_pixel=30)
        return rasterizer(Pointclouds(points=self.points)).idx[0, ..., 0].cpu().numpy().astype(np.int32)


def rotate_image(array, angle, fill):
    """Rotate counter-clockwise by a multiple of 30 degrees; images use bicubic, labels nearest interpolation."""
    quarter_turns = round(angle / 90)
    array = np.rot90(array, quarter_turns % 4).copy()
    angle -= 90 * quarter_turns
    if angle == 0:
        return array
    if array.ndim == 3:
        resample, fill = Image.Resampling.BICUBIC, tuple(int(x) for x in fill)
    else:
        resample, fill = Image.Resampling.NEAREST, int(fill)
    return np.asarray(Image.fromarray(array).rotate(angle, resample=resample, fillcolor=fill))


def crop_foreground(image, mask, point_ids=None):
    """TRELLIS preprocessing: crop around the object with a 20% margin, black background.

    Returns the image (PIL), the mask, and the point indices (if given) at the original resolution.
    """
    size = mask.shape[0]
    rows, cols = np.where(mask > 0)
    if len(rows) == 0:
        raise ValueError("Empty rendering")
    cx, cy = (cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2
    half = int(max(np.ptp(cols), np.ptp(rows)) * 1.2) // 2
    box = [int(round(x)) for x in (cx - half, cy - half, cx + half, cy + half)]

    rgba = Image.fromarray(np.dstack([image, mask])).crop(box).resize((size, size), Image.Resampling.LANCZOS)
    rgba = np.asarray(rgba).astype(np.float32) / 255
    image = Image.fromarray((rgba[..., :3] * rgba[..., 3:] * 255).astype(np.uint8))

    def crop_labels(labels):
        labels = Image.fromarray(labels).crop(box)
        return np.asarray(labels.resize((size, size), Image.Resampling.NEAREST))

    mask = crop_labels(mask)
    if point_ids is not None:
        point_ids = crop_labels(point_ids + 1) - 1   # the crop pads with 0
        point_ids[mask == 0] = -1
    return image, mask, point_ids
