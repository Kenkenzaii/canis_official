"""Canonicalize a mesh or a point cloud."""
import argparse
import json
from pathlib import Path


def save_canonical(input_path, output_path, rotation, center, scale):
    """Apply the canonical pose to the original file; the result fits in the unit sphere, +Y up, +X front."""
    import numpy as np
    import open3d as o3d
    import trimesh

    transform = np.eye(4)
    transform[:3, :3] = rotation / scale
    transform[:3, 3] = -transform[:3, :3] @ center
    if input_path.suffix.lower() == ".glb":
        scene = trimesh.load(input_path, force="scene")
        scene.apply_transform(transform)
        scene.export(output_path)
    else:
        cloud = o3d.io.read_point_cloud(str(input_path))
        if not o3d.io.write_point_cloud(str(output_path), cloud.transform(transform)):
            raise OSError(f"Could not save {output_path}")


def save_result(input_path, output_dir, shape, result):
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    save_canonical(
        input_path, output_dir / f"canonical{input_path.suffix}", result.rotation, shape.center, shape.scale)
    result.view.image.save(output_dir / "selected_view.png")
    with open(output_dir / "pose.json", "w") as f:
        json.dump({
            "rotation": result.rotation.tolist(),   # canonical = rotation @ (input - center) / scale
            "center": np.asarray(shape.center).tolist(),
            "scale": shape.scale,
            "score": result.score,
        }, f, indent=2, allow_nan=False)


def add_inference_arguments(parser):
    parser.add_argument("--config", default="configs/canis.yaml")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--num_views", type=int, default=1, help="3 for the top-3 setting")
    parser.add_argument("--front_correction", action="store_true")
    parser.add_argument("--shape_guidance", action="store_true", help="enable optional shape-guided refinement")


def build_runner(args):
    """Load the weights once for any number of inputs."""
    import yaml
    from canis.pipeline import CanisPipeline
    from canis.shape import load_shape

    with open(args.config) as f:
        config = yaml.safe_load(f)
    pipeline = CanisPipeline(config, args.checkpoint_dir, args.front_correction)

    def run_one(input_path, output_dir):
        shape = load_shape(input_path, config["render"], seed=config["seed"])
        result = pipeline(shape, args.num_views, shape_guidance=args.shape_guidance)
        if result is None:
            raise RuntimeError("Canonicalization failed. Try --num_views 3.")
        save_result(input_path, output_dir, shape, result)

    return run_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help=".glb mesh, or .ply / .pcd point cloud")
    parser.add_argument("--output_dir", type=Path, default="outputs")
    add_inference_arguments(parser)
    args = parser.parse_args()
    output_dir = args.output_dir / args.input.stem
    run_one = build_runner(args)
    run_one(args.input, output_dir)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
