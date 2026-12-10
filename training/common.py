"""Helpers shared by the training scripts and the experiments.

A manifest is a JSON-lines file with one object per line. Each line has an object_id, the path of a GLB file and a
split ("train" or "val"), and optionally a source, the rotation `canonical_from_raw` from the GLB to the canonical
frame (+Y up, +X front), the `symmetry` rotations of the canonical shape, and `up_only` (true if no front is defined).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from canis.renderer import NUM_DIRECTIONS, NUM_ROLLS, ROLL_STEP

UP = np.array([0.0, 1.0, 0.0])
FRONT = np.array([1.0, 0.0, 0.0])


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def stable_hash(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def random_rotation(*parts):
    return Rotation.random(random_state=stable_hash(*parts) % 2**32).as_matrix()


def canonical_from_raw(row):
    return np.asarray(row.get("canonical_from_raw") or np.eye(3), dtype=np.float64)


def symmetries(row):
    return np.asarray(row.get("symmetry") or [np.eye(3)], dtype=np.float64).reshape(-1, 3, 3)


def roll_matrix(roll):
    """world_to_view of roll r = roll_matrix(r) @ world_to_view of roll 0."""
    a = np.radians(ROLL_STEP * roll)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def image_up(world_to_view, rotation, syms):
    """In-image angles (degrees) of the up direction and its symmetric copies, and the projected length."""
    angles = set()
    for g in syms:
        u = world_to_view @ rotation @ g @ UP
        if np.hypot(u[0], u[1]) > 1e-6:
            angles.add(round(float(np.degrees(np.arctan2(u[0], u[1]))), 3))
    u = world_to_view @ rotation @ UP
    return sorted(angles), float(np.hypot(u[0], u[1]))


def image_front(world_to_view, rotation, syms):
    """Front azimuth angles (degrees, about the up axis from the camera axis) and view weight."""
    angles, weights = [], []
    for g in syms:
        u = world_to_view @ rotation @ g @ UP
        f = world_to_view @ rotation @ g @ FRONT
        u = u / np.linalg.norm(u)
        cosine = float(u[2])
        if abs(cosine) > 0.95:
            continue
        axis = np.array([0.0, 0.0, 1.0]) - cosine * u
        axis /= np.linalg.norm(axis)
        angles.append(round(float(np.degrees(np.arctan2(f @ np.cross(u, axis), f @ axis))), 3))
        weights.append(float(np.sqrt(max(0.0, 1.0 - cosine * cosine))))
    return sorted(set(angles)), (round(float(np.mean(weights)), 4) if weights else 0.0)


def candidate_poses(world_to_view, rotation, syms):
    """Elevation and in-image roll of the object for all 144 candidates (direction, roll).

    For symmetric objects the most upright equivalent pose counts."""
    poses = []
    for direction in range(NUM_DIRECTIONS):
        for roll in range(NUM_ROLLS):
            view = roll_matrix(roll) @ world_to_view[direction]
            best = None
            for g in syms:
                R = view @ rotation @ g
                tilt = np.degrees(np.arccos(np.clip(R[1, 1], -1, 1)))
                if best is None or tilt < best["tilt"]:
                    best = dict(direction=direction, roll=roll, tilt=float(tilt),
                                elevation=float(np.degrees(np.arcsin(np.clip(-R[2, 1], -1, 1)))),
                                object_roll=float(np.degrees(np.arctan2(R[0, 1], R[1, 1]))))
            poses.append(best)
    return poses


def is_upright(pose):
    return abs(pose["object_roll"]) <= 15 and abs(pose["elevation"]) <= 45


def upright_rolls(world_to_view, rotation, syms):
    """The most upright roll of every direction."""
    poses = candidate_poses(world_to_view, rotation, syms)
    return [min(poses[d * NUM_ROLLS:(d + 1) * NUM_ROLLS], key=lambda p: p["tilt"])["roll"]
            for d in range(NUM_DIRECTIONS)]


def labelled_candidates(name, poses, max_upright=12, bands=((30, 75), (75, 135), (135, 180))):
    """Candidates that get outcome labels: up to 12 upright ones, evenly spaced, and one negative per band
    of |roll|."""
    upright = [p for p in poses if is_upright(p)]
    if len(upright) > max_upright:
        upright = [upright[i] for i in np.linspace(0, len(upright) - 1, max_upright).round().astype(int)]
    chosen = {(p["direction"], p["roll"]) for p in upright}
    negatives = []
    for low, high in bands:
        pool = [p for p in poses if (p["direction"], p["roll"]) not in chosen and low <= abs(p["object_roll"]) <= high]
        pool = [p for p in pool if abs(p["elevation"]) <= 45] or pool
        if pool:
            pick = min(pool, key=lambda p: stable_hash(name, low, p["direction"], p["roll"]))
            negatives.append(pick)
            chosen.add((pick["direction"], pick["roll"]))
    return [(p["direction"], p["roll"]) for p in upright + negatives]


def rotation_error(predicted, syms):
    """Angle (degrees) between a predicted canonical frame and the nearest symmetry of the true one.
    `predicted` is the identity when the prediction is exact."""
    cosines = (np.einsum("ij,nij->n", predicted, syms) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).min())


def up_error(predicted, syms):
    return float(min(np.degrees(np.arccos(np.clip((predicted @ g)[1, 1], -1, 1))) for g in syms))
