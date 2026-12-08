"""Rotating the SS latent during sampling (Supp. Sec. S3.3, Table S3).

The SS latent of each input is sampled from an upright view (seed 1, no shape guidance). After 2, 4 or 6 of the 12
updates it is rotated about a random axis and sampling continues. The final proxy is compared with the
unperturbed one (change) and with the canonical input (error) by a rotation-only ICP on the voxels. As a control,
the latent is rotated and rotated back. Nothing is registered.

  python -m experiments.latent_rotation run --manifest val.jsonl --out results/latent_rotation.jsonl [--per_modality 50]
  python -m experiments.latent_rotation summary results/latent_rotation.jsonl

The manifest has the format of training/common.py; the paper uses Objaverse-OA validation objects.
"""
import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from canis.generator import ProxyGenerator
from canis.pipeline import GRID_TO_CANONICAL
from canis.renderer import NUM_DIRECTIONS, ROLL_STEP, Renderer, crop_foreground, rotate_image
from canis.shape import load_shape
from training.common import (candidate_poses, canonical_from_raw, is_upright, random_rotation, read_jsonl,
                             stable_hash, symmetries)

STEPS_BEFORE_ROTATION = (2, 4, 6)
ANGLES = (15, 30, 60, 90, 180)
SEED = 1


def rotate_latent(x, R):
    """Rotate a latent (1, C, L, L, L) about the grid center (trilinear, zero padding)."""
    n = x.shape[-1]
    centers = (2 * torch.arange(n, device=x.device, dtype=x.dtype) + 1 - n) / n
    gx, gy, gz = torch.meshgrid(centers, centers, centers, indexing="ij")
    grid = torch.stack((gz, gy, gx), dim=-1)
    swap = torch.tensor([[0.0, 0, 1], [0, 1, 0], [1, 0, 0]], device=x.device, dtype=x.dtype)
    inverse = swap @ torch.as_tensor(R, device=x.device, dtype=x.dtype).T @ swap
    grid = (grid @ inverse.T).unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def sample(generator, x, cond, start, end, trajectory=None):
    """Updates start, ..., end - 1 of ProxyGenerator._sample, without shape guidance."""
    cfg = generator.config
    (cfg_start, cfg_end), strength, steps = cfg["cfg_interval"], cfg["cfg_strength"], cfg["steps"]
    t = np.linspace(1, 0, steps + 1)
    t = (cfg["rescale_t"] * t / (1 + (cfg["rescale_t"] - 1) * t)).tolist()
    model = generator.ss_flow
    for i in range(start, end):
        timestep = torch.tensor([1000 * t[i]], device=x.device, dtype=torch.float32)
        velocity = model(x, timestep, cond)
        if cfg_start <= t[i] <= cfg_end:
            velocity = (1 + strength) * velocity - strength * model(x, timestep, torch.zeros_like(cond))
        x = x - (t[i] - t[i + 1]) * velocity
        if trajectory is not None:
            trajectory.append(x)
    return x


@torch.no_grad()
def decode(generator, latent):
    voxels = torch.argwhere(generator.ss_decoder(latent)[0, 0] > 0).cpu().numpy().astype(np.float64)
    return voxels @ GRID_TO_CANONICAL.T


AXIS_ROTATIONS = [G for G in (np.diag(s) @ np.eye(3)[list(p)] for p in itertools.permutations(range(3))
                              for s in itertools.product((-1, 1), repeat=3)) if np.linalg.det(G) > 0]


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def normalize(points, n=512):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 10:
        raise ValueError("Too few voxels")
    points = points - points.mean(0)
    points = points / max(np.sqrt((points ** 2).sum(1).mean()), 1e-12)
    return points[np.linspace(0, len(points) - 1, n).astype(int)] if len(points) > n else points


def principal_axes(points):
    _, U = np.linalg.eigh(points.T @ points)
    U = U[:, ::-1]
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    return U


def fit_rotation(reference, observed, syms=(np.eye(3),), extra=()):
    """Angle (degrees) of the rotation that best maps `reference` onto `observed`, up to `syms`.

    ICP over rotations, started from the identity, `extra`, the 24 axis-aligned rotations and these combined
    with the principal axes; the start with the smallest Chamfer distance wins."""
    a, b = normalize(reference), normalize(observed)
    tree_a, tree_b = cKDTree(a), cKDTree(b)
    Ua, Ub = principal_axes(a), principal_axes(b)
    starts = [np.eye(3), *extra, *AXIS_ROTATIONS, *(Ub @ G @ Ua.T for G in AXIS_ROTATIONS)]
    best = None
    for R in starts:
        for _ in range(12):
            ids = tree_b.query(a @ R.T)[1]
            U, _, Vt = np.linalg.svd(a.T @ b[ids])
            new = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
            converged = np.linalg.norm(new - R) < 1e-5
            R = new
            if converged:
                break
        loss = np.mean(tree_b.query(a @ R.T)[0] ** 2) + np.mean(tree_a.query(b @ R)[0] ** 2)
        if best is None or loss < best[0]:
            best = (loss, R)
    return min(angle(best[1] @ s.T) for s in syms)


def try_fit(*args, **kwargs):
    try:
        return fit_rotation(*args, **kwargs)
    except ValueError:
        return None


def conditioning_view(row, modality, config, device):
    """The image of a fixed upright candidate, the canonical input points and the symmetries."""
    name, C, syms = row["object_id"], canonical_from_raw(row), symmetries(row)
    R0 = random_rotation(name, modality, 0)
    shape = load_shape(row["path"], config, seed=stable_hash(name, modality) % 2**31, rotation=R0 @ C)
    style = "gray"
    if modality == "pointcloud":
        shape = replace(shape, mesh=None)
        style = "color" if stable_hash(name, "pc_style") % 100 < 70 else "shaded"
    renderer = Renderer(shape, config, device)
    poses = candidate_poses(np.stack([renderer.world_to_view(d) for d in range(NUM_DIRECTIONS)]), R0, syms)
    upright = [p for p in poses if is_upright(p)]
    pose = min(upright, key=lambda p: stable_hash(name, modality, p["direction"], p["roll"])) if upright \
        else min(poses, key=lambda p: p["tilt"])
    image, mask = renderer.render(pose["direction"], style)
    turn = -ROLL_STEP * pose["roll"]
    image, _, _ = crop_foreground(rotate_image(image, turn, fill=image[0, 0]), rotate_image(mask, turn, fill=0))
    return image, shape.points @ R0, syms


def run_input(generator, row, modality, config, device):
    image, canonical, syms = conditioning_view(row, modality, config, device)
    cond = generator._encode_image(image)
    torch.manual_seed(SEED)
    size, steps = generator.ss_flow.resolution, generator.config["steps"]
    noise = torch.randn(1, generator.ss_flow.in_channels, size, size, size).to(device)
    trajectory = [noise]
    baseline = sample(generator, noise, cond, 0, steps, trajectory)
    base_voxels = decode(generator, baseline)
    result = dict(object_id=row["object_id"], modality=modality, baseline_error=try_fit(canonical, base_voxels, syms),
                  conditions=[])
    rng = np.random.default_rng(stable_hash("axis", row["object_id"], modality))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    for k in STEPS_BEFORE_ROTATION:
        for control in ("rotate", "rotate_back"):
            for degrees in ANGLES:
                R = Rotation.from_rotvec(axis * np.radians(degrees)).as_matrix()
                latent = rotate_latent(trajectory[k], R)
                if control == "rotate_back":
                    latent = rotate_latent(latent, R.T)
                voxels = decode(generator, sample(generator, latent, cond, k, steps))
                applied = GRID_TO_CANONICAL @ R @ GRID_TO_CANONICAL.T
                result["conditions"].append(dict(
                    step=k, angle=degrees, control=control,
                    change=try_fit(base_voxels, voxels, extra=[applied] if control == "rotate" else []),
                    error=try_fit(canonical, voxels, syms)))
    return result


def run(args):
    config = yaml.safe_load(open(args.config))
    generator = ProxyGenerator(args.checkpoint_dir, config["generation"], args.device)
    rows = read_jsonl(args.manifest)
    done = set()
    out = Path(args.out)
    if out.exists():
        done = {(r["object_id"], r["modality"]) for r in read_jsonl(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    for modality in ("mesh", "pointcloud"):
        chosen = sorted(rows, key=lambda r: stable_hash("latent_rotation", r["object_id"], modality))
        for row in chosen[:args.per_modality]:
            if (row["object_id"], modality) in done:
                continue
            result = run_input(generator, row, modality, config["render"], args.device)
            with open(out, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(row["object_id"], modality, flush=True)


def summary(args):
    results = read_jsonl(args.results)
    median = lambda values: np.median([v for v in values if v is not None])
    print(f"{len(results)} inputs; error of the unperturbed proxy: {median([r['baseline_error'] for r in results]):.1f} deg")
    conditions = [c for r in results for c in r["conditions"]]
    control = median([c["change"] for c in conditions if c["control"] == "rotate_back"])
    print(f"control (rotate and rotate back), median change: {control:.1f} deg")
    for quantity in ("change", "error"):
        print(f"\nmedian {quantity} (deg)   " + "  ".join(f"{a:>6}" for a in ANGLES))
        for k in STEPS_BEFORE_ROTATION:
            values = [median([c[quantity] for c in conditions if c["control"] == "rotate" and c["step"] == k
                              and c["angle"] == a]) for a in ANGLES]
            print(f"after update {k} of 12   " + "  ".join(f"{v:6.1f}" for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_modality", type=int, default=50)
    p.add_argument("--config", default="configs/canis.yaml")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("summary")
    p.add_argument("results")
    args = parser.parse_args()
    run(args) if args.command == "run" else summary(args)


if __name__ == "__main__":
    main()
