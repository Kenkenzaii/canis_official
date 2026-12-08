"""Toys4K annotations.

evaluation/toys4k.json.gz stores for every object:
  category            object category
  up_only             True if the object has no front; only its up direction is evaluated
  subset              True if the object belongs to the ablation subset
  modalities          evaluated input types
  canonical_from_glb  rotation from the GLB file to the canonical frame (+Y up, +X front)
  rotations           the three input rotations (input = rotation @ canonical)
  symmetries          rotations that map the canonical shape to itself
  seed                seed for sampling points on the mesh
"""
import gzip
import json
from pathlib import Path

ANNOTATIONS = Path(__file__).with_name("toys4k.json.gz")


def load_objects(subset=False):
    with gzip.open(ANNOTATIONS, "rt") as f:
        objects = json.load(f)
    return {name: obj for name, obj in objects.items() if obj["subset"] or not subset}


def scene_names(name, obj):
    """Scene names of an object: <object>/<modality>/<rotation index>."""
    return [f"{name}/{modality}/{i}" for modality in obj["modalities"] for i in range(len(obj["rotations"]))]
