"""Run CANIS on Toys4K and write the predicted rotations, one JSON line per scene.

A finished scene is skipped, so the script can be restarted. Use --shard / --num_shards to split the scenes
over several GPUs, with one output file per shard; score.py accepts all of them at once.
"""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from canis.pipeline import CanisPipeline
from canis.shape import load_shape
from evaluation.toys4k import load_objects, scene_names


def point_style(scene):
    """Point clouds are rendered with colors (70%) or in shaded gray (30%)."""
    value = int(hashlib.sha256(f"{scene}pcS".encode()).hexdigest()[:12], 16)
    return "color" if value % 100 < 70 else "shaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True, help="folder with <object>.glb, e.g. airplane_000.glb")
    parser.add_argument("--output", type=Path, required=True, help="predictions (.jsonl)")
    parser.add_argument("--config", default="configs/canis.yaml")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--num_views", type=int, default=1)
    parser.add_argument("--front_correction", action="store_true")
    parser.add_argument("--shape_guidance", action="store_true", help="enable optional shape-guided refinement")
    parser.add_argument("--subset", action="store_true", help="only the ablation subset")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    objects = load_objects(args.subset)
    scenes = [scene for name in objects for scene in scene_names(name, objects[name])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["scene"] for line in args.output.read_text().splitlines()}

    pipeline = CanisPipeline(config, args.checkpoint_dir, args.front_correction)
    with open(args.output, "a") as f:
        for scene in scenes[args.shard::args.num_shards]:
            if scene in done:
                continue
            name, modality, index = scene.split("/")
            annotation = objects[name]
            rotation = np.array(annotation["rotations"][int(index)]) @ np.array(annotation["canonical_from_glb"])
            shape = load_shape(
                args.data_dir / f"{name}.glb", config["render"], seed=annotation["seed"], rotation=rotation)
            style = None
            if modality == "pointcloud":
                shape, style = replace(shape, mesh=None), point_style(f"t4k_{name}/pointcloud/rot_{int(index):02d}")
            result = pipeline(shape, args.num_views, style, shape_guidance=args.shape_guidance)
            prediction = None if result is None else result.rotation.tolist()
            f.write(json.dumps({"scene": scene, "rotation": prediction}) + "\n")
            f.flush()
            print(scene, "failed" if result is None else f"score {result.score:.3f}", flush=True)


if __name__ == "__main__":
    main()
