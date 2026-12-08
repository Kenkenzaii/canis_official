"""Training data for the sparse-structure (SS) flow.

Each object gets one .npz with the SS latent of its canonical shape, its 64^3 voxels and 12 conditioning images,
one per viewing direction, rolled to be upright. Some objects also get point-cloud images. Every object is rendered
under its own random rotation.

  python -m training.prepare_generator_data prepare --manifest train.jsonl --out data/ss [--shard 0 --num_shards 8]
  python -m training.prepare_generator_data index --data data/ss --out data/ss_index.jsonl --exclude duplicates.json
"""
import argparse
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from canis.renderer import NUM_DIRECTIONS, ROLL_STEP, Renderer, crop_foreground, rotate_image
from canis.shape import load_shape
from third_party.trellis.models import from_pretrained

from .common import canonical_from_raw, random_rotation, read_jsonl, stable_hash, symmetries, upright_rolls

CANONICAL_TO_GRID = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
SURFACE_POINTS = 500_000


def voxelize(points):
    """64^3 voxels of canonical points in the TRELLIS grid, scaled to fill it."""
    points = points @ CANONICAL_TO_GRID.T
    low, high = points.min(0), points.max(0)
    points = (points - (low + high) / 2) / (high - low).max()
    return np.unique(np.clip(((points + 0.5) * 64).astype(int), 0, 63), axis=0)


@torch.no_grad()
def encode(encoder, voxels):
    grid = torch.zeros(1, 1, 64, 64, 64, device="cuda")
    grid[0, 0, voxels[:, 0], voxels[:, 1], voxels[:, 2]] = 1
    return encoder(grid, sample_posterior=False)[0].float().cpu().numpy().astype(np.float16)


def render_upright(shape, rotation, syms, config, style="gray"):
    renderer = Renderer(shape, config)
    world_to_view = [renderer.world_to_view(d) for d in range(NUM_DIRECTIONS)]
    images = []
    for direction, roll in enumerate(upright_rolls(world_to_view, rotation, syms)):
        image, mask = renderer.render(direction, style)
        angle = -ROLL_STEP * roll
        image = crop_foreground(rotate_image(image, angle, fill=image[0, 0]), rotate_image(mask, angle, fill=0))[0]
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        images.append(np.frombuffer(buffer.getvalue(), np.uint8))
    return np.array(images, dtype=object)


def prepare(args):
    config = yaml.safe_load(open(args.config))["render"]
    encoder = from_pretrained(str(Path(args.checkpoint_dir) / "ss_encoder")).cuda().eval()
    for row in read_jsonl(args.manifest):
        name = row["object_id"]
        out = Path(args.out) / row.get("source", "objects") / f"{name}.npz"
        if stable_hash(name) % args.num_shards != args.shard or out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        C, syms = canonical_from_raw(row), symmetries(row)
        try:
            canonical = load_shape(row["path"], dict(config, surface_points=SURFACE_POINTS), rotation=C)
            voxels = voxelize(canonical.points)
            item = dict(latent=encode(encoder, voxels), voxels=voxels.astype(np.uint8))

            R = random_rotation(name, "mesh")
            shape = load_shape(row["path"], config, seed=stable_hash(name, "mesh") % 2**31, rotation=R @ C)
            item["images"] = render_upright(shape, R, syms, config)

            if stable_hash(name, "pc") % 1000 < 1000 * args.pc_fraction:
                style = "color" if stable_hash(name, "style") % 100 < 70 else "shaded"
                R = random_rotation(name, "pointcloud")
                shape = load_shape(row["path"], config, seed=stable_hash(name, "pc") % 2**31, rotation=R @ C)
                item["pc_images"] = render_upright(replace(shape, mesh=None), R, syms, config, style)
                item["pc_style"] = style
        except Exception as error:
            print(f"skipped {name}: {error!r}"[:300], flush=True)
            continue
        np.savez(out.with_suffix(".tmp.npz"), **item)
        out.with_suffix(".tmp.npz").replace(out)
        print(name, flush=True)


def build_index(args):
    repeat = dict(item.split("=") for item in args.repeat)
    excluded = set()
    for path in args.exclude:
        excluded.update(json.loads(Path(path).read_text()))
    rows = [dict(npz=str(path), object_id=path.stem, source=path.parent.name, repeat=int(repeat.get(path.parent.name, 1)))
            for path in sorted(Path(args.data).glob("*/*.npz"))
            if not path.name.endswith(".tmp.npz") and path.stem not in excluded]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} objects, {sum(r['repeat'] for r in rows)} samples per epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pc_fraction", type=float, default=0.3)
    p.add_argument("--config", default="configs/canis.yaml")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p = sub.add_parser("index")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", nargs="*", default=["objaverse_oa=4", "omni=4", "canoverse=1"],
                   help="how often each source appears per epoch")
    p.add_argument("--exclude", nargs="*", default=[], help="JSON lists of object ids")
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else build_index(args)


if __name__ == "__main__":
    main()
