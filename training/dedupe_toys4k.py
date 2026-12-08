"""Training objects that duplicate a Toys4K object (voxel IoU >= 0.7 over the 24 axis-aligned rotations).

Each Toys4K object is compared with its 30 nearest training objects under a rotation-invariant shape descriptor.
The ids of the duplicates are written as a JSON list, to be passed with --exclude.

  python -m training.dedupe_toys4k --index data/ss_index.jsonl --toys4k_dir path/to/toys4k --out duplicates.json
"""
import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from canis.shape import load_shape
from evaluation.toys4k import load_objects

from .common import read_jsonl
from .prepare_generator_data import SURFACE_POINTS, voxelize

AXIS_ROTATIONS = [G for G in (np.diag(s) @ np.eye(3)[list(p)] for p in itertools.permutations(range(3))
                              for s in itertools.product((1, -1), repeat=3)) if np.linalg.det(G) > 0]


def descriptor(voxels):
    """Voxel count, covariance spectrum and radial histogram."""
    c = voxels.astype(np.float32) - 31.5
    eigen = np.sort(np.linalg.eigvalsh(np.cov(c.T)))[::-1]
    radius = np.linalg.norm(c - c.mean(0), axis=1)
    radius /= np.sqrt((radius ** 2).mean()) + 1e-6
    histogram = np.histogram(radius, bins=12, range=(0, 2.4))[0] / len(c)
    return np.concatenate([[np.log(len(c)) / 4], eigen / eigen.sum() * 2, histogram * 4]).astype(np.float32)


def flat(voxels):
    return voxels[:, 0] * 4096 + voxels[:, 1] * 64 + voxels[:, 2]


def iou(pair):
    a, b = pair
    b, best = flat(b.astype(np.int64)), 0.0
    for G in AXIS_ROTATIONS:
        rotated = flat(np.rint((a - 31.5) @ G.T + 31.5).astype(np.int64))
        common = len(np.intersect1d(rotated, b))
        best = max(best, common / (len(rotated) + len(b) - common))
    return best


def load_voxels(path):
    try:
        return np.load(path)["voxels"]
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True)
    parser.add_argument("--toys4k_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--config", default="configs/canis.yaml")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    config = dict(yaml.safe_load(open(args.config))["render"], surface_points=SURFACE_POINTS)
    test = [voxelize(load_shape(Path(args.toys4k_dir) / f"{name}.glb", config,
                                rotation=np.array(obj["canonical_from_glb"])).points)
            for name, obj in load_objects().items()]

    rows = read_jsonl(args.index)
    with Pool(args.workers) as pool:
        voxels = pool.map(load_voxels, [r["npz"] for r in rows], chunksize=256)
        train = [(r["object_id"], v) for r, v in zip(rows, voxels) if v is not None]
        train_descriptors = np.stack(pool.map(descriptor, [v for _, v in train], chunksize=512))
        pairs = []
        for i, d in enumerate(pool.map(descriptor, test)):
            nearest = np.argpartition(((train_descriptors - d) ** 2).sum(1), 30)[:30]
            pairs += [(i, j) for j in nearest]
        scores = pool.map(iou, [(test[i], train[j][1]) for i, j in pairs], chunksize=64)

    duplicates = sorted({train[j][0] for (i, j), s in zip(pairs, scores) if s >= args.threshold})
    Path(args.out).write_text(json.dumps(duplicates))
    print(f"{len(duplicates)} duplicates")


if __name__ == "__main__":
    main()
