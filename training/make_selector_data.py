"""Training data of the view selector.

Each object is shown under `--rotations` random rotations, as a mesh and as a point cloud. An input is a folder
<object>/<modality>/rot_<k> with the 12 renderings the selector sees (views/dXX.jpg; point clouds in gray) and
meta.json with the cameras and the up and front labels of every rendering.

With --labels, the first pass of CANIS is also run from about 12 candidate views of each input, mostly upright
ones, and its rotation error is stored. --ss_flow takes the SS flow released with TRELLIS-OA.

  python -m training.make_selector_data render --manifest m.jsonl --out data/selector
  python -m training.make_selector_data render --manifest labelled.jsonl --out data/selector_labels \
      --labels --ss_flow path/to/trellis_oa/ckpts/ss_flow
  python -m training.make_selector_data index --data data/selector --out data/selector_index.jsonl
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from canis.pipeline import CanisPipeline
from canis.renderer import NUM_DIRECTIONS, Renderer, crop_foreground
from canis.shape import load_shape
from third_party.trellis.models import from_pretrained

from .common import (canonical_from_raw, candidate_poses, image_front, image_up, is_upright, labelled_candidates,
                     random_rotation, read_jsonl, rotation_error, stable_hash, symmetries, up_error)

SEEDS = {"train": [1], "val": [1, 7, 19]}


def name(direction, roll):
    return f"d{direction:02d}_r{roll:02d}"


def outcome_labels(pipe, shape, renderer, rotation, syms, candidates, seeds, style):
    labels = {}
    for direction, roll in candidates:
        view = pipe._condition_view(renderer, direction, roll, style)
        errors, up_ok = [], []
        for seed in seeds:
            pipe.config["seed"] = seed
            pose, _ = pipe._estimate_pose(shape.points, view)
            if pose is None:
                errors.append(180.0)
                up_ok.append(False)
            else:
                predicted = pose[:3, :3] @ rotation
                errors.append(rotation_error(predicted, syms))
                up_ok.append(up_error(predicted, syms) < 30)
        errors = np.array(errors)
        labels[name(direction, roll)] = dict(error=np.minimum(errors, 90).mean(), success=(errors <= 30).mean(),
                                             up_ok=np.mean(up_ok), n=len(seeds))
    return labels


def render(args):
    config = yaml.safe_load(open(args.config))
    excluded = set()
    for path in args.exclude:
        excluded.update(json.loads(Path(path).read_text()))
    pipe = None
    if args.labels:
        pipe = CanisPipeline(config, args.checkpoint_dir, load_selector=False)
        if args.ss_flow:
            pipe.generator.ss_flow = from_pretrained(args.ss_flow).cuda().eval()

    for row in read_jsonl(args.manifest):
        object_id = row["object_id"]
        if object_id in excluded or stable_hash(object_id) % args.num_shards != args.shard:
            continue
        C, syms, split = canonical_from_raw(row), symmetries(row), row.get("split", "train")
        for modality in args.modalities:
            for k in range(args.rotations):
                out = Path(args.out) / object_id / modality / f"rot_{k:02d}"
                if (out / "meta.json").exists():
                    continue
                R = random_rotation(object_id, modality, k)
                try:
                    shape = load_shape(row["path"], config["render"], seed=stable_hash(object_id, modality, k) % 2**31,
                                       rotation=R @ C)
                    if modality == "pointcloud":
                        shape = replace(shape, mesh=None)
                    renderer = Renderer(shape, config["render"])
                    (out / "views").mkdir(parents=True, exist_ok=True)
                    world_to_view, up, front = [], [], []
                    up_only = bool(row.get("up_only", False))
                    for d in range(NUM_DIRECTIONS):
                        crop_foreground(*renderer.render(d))[0].save(out / "views" / f"d{d:02d}.jpg", quality=95)
                        world_to_view.append(renderer.world_to_view(d))
                        angles, length = image_up(world_to_view[-1], R, syms)
                        up.append(dict(angles=angles, length=length))
                        if up_only:
                            front.append(dict(angles=[], weight=0.0))
                        else:
                            f_angles, f_weight = image_front(world_to_view[-1], R, syms)
                            front.append(dict(angles=f_angles, weight=f_weight))
                    poses = candidate_poses(world_to_view, R, syms)
                    meta = dict(object_id=object_id, split=split, modality=modality, rotation=R.tolist(),
                                world_to_view=np.array(world_to_view).tolist(), up=up, front=front, labels={},
                                upright=[name(p["direction"], p["roll"]) for p in poses if is_upright(p)])
                    if pipe:
                        candidates = labelled_candidates(f"{object_id}/{modality}/{k}", poses)
                        style = args.style
                        if style == "mix":
                            style = "color" if stable_hash(object_id, modality, k, "style") % 100 < 70 else "shaded"
                        meta["labels"] = outcome_labels(pipe, shape, renderer, R, syms, candidates,
                                                        SEEDS.get(split, [1]), style)
                except Exception as error:
                    print(f"skipped {out}: {error!r}"[:300], flush=True)
                    continue
                (out / "meta.json.tmp").write_text(json.dumps(meta))
                (out / "meta.json.tmp").replace(out / "meta.json")
                print(out, flush=True)


def build_index(args):
    rows = []
    for path in sorted(Path(args.data).glob("*/*/*/meta.json")):
        rows.append(dict(json.loads(path.read_text()), scene=str(path.parent.resolve())))
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} inputs, {sum(bool(r['labels']) for r in rows)} with outcome labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("render")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rotations", type=int, default=1)
    p.add_argument("--modalities", nargs="+", default=["mesh", "pointcloud"])
    p.add_argument("--labels", action="store_true")
    p.add_argument("--ss_flow", help="SS flow for the labels, without .safetensors")
    p.add_argument("--style", default="mix", choices=["mix", "color", "shaded", "gray"],
                   help="point-cloud rendering style for outcome labels (mix: 70% color, 30% shaded)")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--config", default="configs/canis.yaml")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p = sub.add_parser("index")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    render(args) if args.command == "render" else build_index(args)


if __name__ == "__main__":
    main()
