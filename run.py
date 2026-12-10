"""Canonicalize a mesh or a point cloud."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
import yaml

from canis.pipeline import CanisPipeline
from canis.shape import load_shape


def save_canonical(input_path, output_path, rotation, center, scale):
    """Apply the canonical pose to the original file; the result fits in the unit sphere, +Y up, +X front."""
    transform = np.eye(4)
    transform[:3, :3] = rotation / scale
    transform[:3, 3] = -transform[:3, :3] @ center
    if input_path.suffix.lower() == ".glb":
        scene = trimesh.load(input_path, force="scene")
        scene.apply_transform(transform)
        scene.export(output_path)
    else:
        cloud = o3d.io.read_point_cloud(str(input_path))
        o3d.io.write_point_cloud(str(output_path), cloud.transform(transform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help=".glb mesh, or .ply / .pcd point cloud")
    parser.add_argument("--output_dir", type=Path, default="outputs")
    parser.add_argument("--config", default="configs/canis.yaml")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--num_views", type=int, default=1, help="3 for the top-3 setting")
    parser.add_argument("--front_correction", action="store_true")
    parser.add_argument("--shape_guidance", action="store_true", help="enable optional shape-guided refinement")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    shape = load_shape(args.input, config["render"], seed=config["seed"])
    pipeline = CanisPipeline(config, args.checkpoint_dir, args.front_correction)
    result = pipeline(shape, args.num_views, shape_guidance=args.shape_guidance)
    if result is None:
        raise SystemExit("Canonicalization failed; try --num_views 3.")

    output_dir = args.output_dir / args.input.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    save_canonical(
        args.input, output_dir / f"canonical{args.input.suffix}", result.rotation, shape.center, shape.scale)
    result.view.image.save(output_dir / "selected_view.png")
    with open(output_dir / "pose.json", "w") as f:
        json.dump({
            "rotation": result.rotation.tolist(),   # canonical = rotation @ (input - center) / scale
            "center": np.asarray(shape.center).tolist(),
            "scale": shape.scale,
            "score": result.score,
        }, f, indent=2)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
