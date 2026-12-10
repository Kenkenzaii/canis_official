"""Semantic anchors: pair image regions with proxy regions through attention, and lift both to 3D."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

GRID, PATCH = 37, 14       # DINOv2 tokens per side and pixels per token
NUM_PREFIX_TOKENS = 5      # class and register tokens


@dataclass
class ImageRegion:
    tokens: np.ndarray     # indices of its image tokens
    center: np.ndarray     # (u, v), integer pixel
    nearest: np.ndarray    # foreground pixel closest to the center


def find_anchors(proxy, mask, point_ids, config, seed):
    """Return the indices of the paired anchors: points of the input and voxels of the proxy."""
    image_regions = find_image_regions(mask, config)
    proxy_regions = find_proxy_regions(proxy, config)
    if not image_regions or not proxy_regions:
        return np.empty(0, int), np.empty(0, int)

    voxel_scores = torch.stack([proxy.attention[:, r.tokens].mean(1) for r in image_regions], dim=1)
    region_scores = torch.stack([voxel_scores[voxels].mean(0) for voxels in proxy_regions])

    # Each selected image region takes its best proxy region that is still free.
    pairs, used = {}, set()
    for i in select_regions(image_regions, config["num_anchors"], seed):
        ranking = torch.argsort(region_scores[:, i], descending=True).tolist()
        best = next((j for j in ranking if j not in used), ranking[0])
        used.add(best)
        voxels = proxy_regions[best]
        pairs[i] = voxels[voxel_scores[voxels, i].argmax().item()]

    anchors = []
    for i in sorted(pairs):
        for u, v in (image_regions[i].center, image_regions[i].nearest):
            if point_ids[v, u] >= 0:
                anchors.append((point_ids[v, u], pairs[i]))
                break
    return tuple(np.array(anchors, dtype=int).reshape(-1, 2).T)


def find_image_regions(mask, config):
    """Group the foreground tokens into square blocks."""
    foreground = mask > 0
    is_foreground = foreground[PATCH // 2::PATCH, PATCH // 2::PATCH]   # decided by the center pixel of a token
    if not is_foreground.any():
        coverage = foreground.reshape(GRID, PATCH, GRID, PATCH).mean((1, 3))
        is_foreground = coverage >= 0.25
        if not is_foreground.any():
            is_foreground = coverage > 0
    blocks = defaultdict(list)
    for row, col in np.argwhere(is_foreground):
        blocks[row // config["image_region_size"], col // config["image_region_size"]].append((row, col))

    pixels = np.argwhere(foreground)[:, ::-1]   # (u, v)
    regions = []
    for _, tokens in sorted(blocks.items()):
        if len(tokens) < config["min_region_tokens"]:
            continue
        tokens = np.array(tokens)
        center = (tokens[:, ::-1] * PATCH + PATCH // 2).mean(0)   # (u, v)
        distances = ((pixels.astype(np.float32) - center.astype(np.float32)) ** 2).sum(1)
        regions.append(ImageRegion(
            tokens=NUM_PREFIX_TOKENS + tokens[:, 0] * GRID + tokens[:, 1],
            center=np.rint(center).astype(int),
            nearest=pixels[distances.argmin()]))
    return regions


def select_regions(regions, count, seed):
    """Farthest-point sampling on the region centers from a random start."""
    if len(regions) <= count:
        return list(range(len(regions)))
    centers = np.array([r.center for r in regions], dtype=np.float32)
    selected = [int(np.random.default_rng(seed).integers(len(regions)))]
    distances = np.full(len(regions), np.inf)
    while len(selected) < count:
        distances = np.minimum(distances, np.linalg.norm(centers - centers[selected[-1]], axis=1))
        selected.append(int(distances.argmax()))
    return selected


def find_proxy_regions(proxy, config):
    """Group the voxels into cells; returns the voxel indices of each cell."""
    cells = defaultdict(list)
    for i, voxel in enumerate(proxy.voxels):
        cells[tuple(voxel // config["proxy_region_size"])].append(i)
    regions = [np.array(voxels) for _, voxels in sorted(cells.items()) if len(voxels) >= config["min_region_voxels"]]

    count = config["max_proxy_regions"]
    if len(regions) > count:   # farthest-point sampling, starting next to the centroid
        centers = np.array([proxy.voxels[r, :2].astype(np.float32).mean(0) for r in regions])
        selected = [int(((centers - centers.mean(0)) ** 2).sum(1).argmin())]
        distances = ((centers - centers[selected[0]]) ** 2).sum(1)
        while len(selected) < count:
            selected.append(int(distances.argmax()))
            distances = np.minimum(distances, ((centers - centers[selected[-1]]) ** 2).sum(1))
        regions = [regions[i] for i in selected]
    return regions
