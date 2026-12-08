"""Canonicalization-aware view selection."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .renderer import NUM_DIRECTIONS, NUM_ROLLS, ROLL_STEP

# DINOv2 at a fixed commit
DINOV2_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NUM_BINS = 72                 # bins of the up and front heads
BIN_SIZE = 360 / NUM_BINS
HEADS = {"up": NUM_BINS, "informativeness": NUM_ROLLS, "front": NUM_BINS}
MIN_UP_LENGTH = 0.707         # shortest projected up vector of a view considered by `select_views`


def load_dinov2():
    return torch.hub.load(DINOV2_REPO, "dinov2_vitl14_reg", skip_validation=True)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def sdpa_attention(self, x, attn_bias=None):
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


def build_backbone(num_lora_blocks=8):
    """DINOv2 ViT-L/14 with registers, with LoRA on the last blocks."""
    model = load_dinov2()
    for block in model.blocks:
        block.attn.forward = sdpa_attention.__get__(block.attn)
    for block in model.blocks[-num_lora_blocks:]:
        block.attn.qkv = LoRALinear(block.attn.qkv)
        block.attn.proj = LoRALinear(block.attn.proj)
    return model


class ViewEncoder(nn.Module):
    """Pool the tokens of one view into a single feature, keeping their spatial layout."""

    def __init__(self, in_dim=1024, dim=256, num_queries=8, grid=37):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, dim))
        self.q = nn.Parameter(torch.zeros(num_queries, dim))
        self.attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.out = nn.Sequential(
            nn.LayerNorm((num_queries + 1) * dim), nn.Identity(), nn.Linear((num_queries + 1) * dim, dim),
            nn.GELU(), nn.Identity(), nn.Linear(dim, dim))
        self.cls = nn.Linear(in_dim, dim)

    def forward(self, cls, patches):
        x = self.proj(patches) + self.pos
        pooled, _ = self.attn(self.q[None].expand(len(x), -1, -1), x, x)
        return self.out(torch.cat([pooled.flatten(1), self.cls(cls)], dim=-1))


class CrossViewLayer(nn.Module):
    """Self-attention across views with a bias from their relative rotations."""

    def __init__(self, dim=256, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.o = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, bias):
        B, V, D = x.shape
        head_dim = D // self.num_heads
        q, k, v = self.qkv(self.n1(x)).reshape(B, V, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        attention = (q @ k.transpose(-1, -2)) / math.sqrt(head_dim) + bias
        x = x + self.o((attention.softmax(-1) @ v).transpose(1, 2).reshape(B, V, D))
        return x + self.ff(self.n2(x))


class ViewSelector(nn.Module):
    """Predict, from the unrolled view of every direction, the outputs of the given heads:

    up               the in-plane rotation that makes the object upright (72 bins)
    informativeness  how likely canonicalization is to succeed for each in-plane roll (12 rolls)
    front            the front direction about the up axis (72 bins)
    """

    def __init__(self, checkpoint, heads, dim=256, num_layers=4, num_heads=8):
        super().__init__()
        self.backbone = build_backbone()
        self.encoder = ViewEncoder(dim=dim)
        self.pose_mlp = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, num_layers * num_heads))
        self.layers = nn.ModuleList(CrossViewLayer(dim, num_heads) for _ in range(num_layers))
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleDict({name: nn.Linear(dim, HEADS[name]) for name in heads})
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        # The checkpoint holds everything except the frozen DINOv2 weights.
        missing, unexpected = self.load_state_dict(load_file(checkpoint), strict=False)
        missing = [k for k in missing if not k.startswith("backbone.") or ".down." in k or ".up." in k]
        if missing or unexpected:
            raise RuntimeError(f"Bad selector checkpoint: missing {missing}, unexpected {unexpected}")
        self.eval()

    @torch.no_grad()
    def forward(self, images, world_to_view):
        """`images` (V, 3, 518, 518) uint8, `world_to_view` (V, 3, 3); returns {head: (V, C) float array}."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.encoder(*self._extract_tokens(images))[None]
            V = world_to_view[None]
            relative = torch.einsum("bvij,bukj->bvuik", V, V).flatten(-2)
            bias = self.pose_mlp(relative).unflatten(-1, (len(self.layers), -1)).permute(3, 0, 4, 1, 2)
            for layer, layer_bias in zip(self.layers, bias):
                x = layer(x, layer_bias)
            x = self.norm(x)[0]
            return {name: head(x).float().cpu().numpy() for name, head in self.heads.items()}

    def _extract_tokens(self, images):
        x = self.backbone.prepare_tokens_with_masks((images.float() / 255 - self.mean) / self.std, None)
        for block in self.backbone.blocks:
            x = block(x)
        x = F.layer_norm(x, x.shape[-1:])
        return x[:, 0], x[:, 1 + self.backbone.num_register_tokens:]


def select_views(informativeness, up, world_to_view, num_views=1):
    """Return the conditioning views as a list of (direction, roll).

    A single view is the candidate with the highest informativeness. For several views, one up direction is
    fitted to the predictions of all directions; it fixes the roll of each direction, and the directions are
    then ranked by informativeness.
    """
    # informativeness[v, j] refers to view v rotated by +30j degrees, which is roll -j
    if num_views == 1:
        direction, j = np.unravel_index(informativeness.argmax(), informativeness.shape)
        return [(int(direction), int(-j % NUM_ROLLS))]

    up_angles = -BIN_SIZE * up.argmax(-1)
    candidates = _sphere_points(4000)
    angles, lengths = _project_up(np.einsum("vij,nj->nvi", world_to_view, candidates))
    agreement = (lengths * np.cos(np.radians(angles - up_angles))).sum(1)
    angles, lengths = _project_up(world_to_view @ candidates[agreement.argmax()])

    rotations = np.rint(-angles / ROLL_STEP).astype(int) % NUM_ROLLS
    valid = [v for v in range(NUM_DIRECTIONS) if lengths[v] >= MIN_UP_LENGTH] or range(NUM_DIRECTIONS)
    ranked = sorted(valid, key=lambda v: -informativeness[v, rotations[v]])
    return [(v, int(-rotations[v] % NUM_ROLLS)) for v in ranked[:num_views]]


def _sphere_points(n):
    i = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)


def _project_up(vectors):
    """Angle (degrees, from image-up) and length of vectors (..., 3) projected to the image plane."""
    return np.degrees(np.arctan2(vectors[..., 0], vectors[..., 1])), np.hypot(vectors[..., 0], vectors[..., 1])
