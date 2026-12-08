"""Score Toys4K predictions (see the paper for the protocol).

The error is the symmetry-aware geodesic angle between the predicted and the true orientation, or the angle
between the up directions for objects without a front. One of the 24 axis-aligned rotations is fitted per
category and input type to align the frames. It is fitted on one half of the objects (split by a hash of the
name) and applied to the other half. Failed scenes count as 180 degrees.
"""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.toys4k import load_objects, scene_names

THRESHOLDS = (60, 45, 30, 15)
FIT_THRESHOLD = 30
UP = np.array([0.0, 1.0, 0.0])
AXIS_ROTATIONS = np.stack([
    R for R in (np.diag(signs) @ np.eye(3)[list(axes)]
                for axes in itertools.permutations(range(3)) for signs in itertools.product((1, -1), repeat=3))
    if np.linalg.det(R) > 0])   # the first one is the identity


def rotation_errors(alignments, predicted, obj):
    """Errors (K,) of one scene under K frame alignments; `predicted` is the rotation from the true frame."""
    aligned = np.einsum("kji,jl->kil", alignments, predicted)
    symmetries = np.array(obj["symmetries"])
    if obj["up_only"]:
        cosines = np.einsum("kij,njl,l->kni", aligned, symmetries.transpose(0, 2, 1), UP) @ UP
    else:
        cosines = (np.einsum("kij,nij->kn", aligned, symmetries) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosines.max(1), -1, 1)))


def fold(name):
    return int(hashlib.md5(f"t4k_{name}".encode()).hexdigest(), 16) % 2


def score(objects, predictions, modality, align=True):
    errors = {}   # scene -> errors under all alignments
    scenes = defaultdict(lambda: ([], []))   # category -> scenes of each fold
    for name, obj in objects.items():
        for scene in scene_names(name, obj):
            if scene.split("/")[1] != modality:
                continue
            scenes[obj["category"]][fold(name)].append(scene)
            rotation = predictions.get(scene)
            if rotation is None:
                errors[scene] = np.full(len(AXIS_ROTATIONS), 180.0)
            else:
                predicted = np.array(rotation) @ np.array(obj["rotations"][int(scene.split("/")[2])])
                errors[scene] = rotation_errors(AXIS_ROTATIONS, predicted, obj)

    final = {}
    for folds in scenes.values():
        for test, fit in (folds, folds[::-1]):
            best = 0
            if align and fit:
                best = int(sum(errors[s] <= FIT_THRESHOLD for s in fit).argmax())
            final.update({s: errors[s][best] for s in test})

    per_object = defaultdict(list)
    for scene, error in final.items():
        per_object[scene.split("/")[0]].append(error)
    accuracy = [100 * np.mean([np.mean(np.array(e) <= t) for e in per_object.values()]) for t in THRESHOLDS]
    return accuracy, np.median(list(final.values())), len(per_object)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, nargs="+", help="output file(s) of run_toys4k.py")
    parser.add_argument("--subset", action="store_true", help="only the ablation subset")
    parser.add_argument("--no_align", action="store_true", help="do not align the frames")
    args = parser.parse_args()

    rows = [json.loads(line) for path in args.predictions for line in path.read_text().splitlines()]
    predictions = {row["scene"]: row["rotation"] for row in rows}
    objects = load_objects(args.subset)
    print(f"{'':12s}" + "".join(f"{f'Acc@{t}':>8s}" for t in THRESHOLDS) + f"{'Median':>8s}{'Objects':>9s}")
    for modality in ("mesh", "pointcloud"):
        accuracy, median, count = score(objects, predictions, modality, align=not args.no_align)
        print(f"{modality:12s}" + "".join(f"{a:8.1f}" for a in accuracy) + f"{median:8.1f}{count:9d}")


if __name__ == "__main__":
    main()
