"""Canonical proxy generation with TRELLIS, with optional shape guidance and cross-attention recording."""
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from third_party.trellis.models import from_pretrained
from third_party.trellis.modules.sparse import SparseTensor
from third_party.trellis.modules.sparse.attention import SparseMultiHeadAttention

from .selector import IMAGENET_MEAN, IMAGENET_STD, load_dinov2

SLAT_MEAN = (-2.1687545776367188, -0.004347046371549368, -0.13352349400520325, -0.08418072760105133,
             -0.5271206498146057, 0.7238689064979553, -1.1414450407028198, 1.2039363384246826)
SLAT_STD = (2.377650737762451, 2.386378288269043, 2.124418020248413, 2.1748552322387695,
            2.663944721221924, 2.371192216873169, 2.6217446327209473, 2.684523105621338)


@dataclass
class Proxy:
    voxels: np.ndarray        # (N, 3) integer coordinates on the 32^3 grid
    attention: torch.Tensor   # (N, T) mean attention from the voxels to the image tokens
    vertices: np.ndarray
    faces: np.ndarray


class ProxyGenerator:
    def __init__(self, checkpoint_dir, config, device="cuda"):
        self.config, self.device = config, device

        def load(name):
            return from_pretrained(Path(checkpoint_dir) / name).to(device).eval()

        self.ss_encoder = load("ss_encoder")
        self.ss_decoder = load("ss_decoder")
        self.ss_flow = load("ss_flow")
        self.slat_flow = load("slat_flow")
        self.slat_decoder = load("slat_decoder_mesh")
        self.image_encoder = load_dinov2().to(device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    @torch.no_grad()
    def encode_shape(self, points):
        """Voxelize `points` (N, 3) and encode them as a sparse-structure latent."""
        points = points.astype(np.float32)
        points = points - points.mean(0)
        points = points / np.linalg.norm(points, axis=1).max() * 0.5
        points = np.clip(points, -0.5 + 1e-6, 0.5 - 1e-6)
        x, y, z = ((torch.tensor(points, dtype=torch.float32) + 0.5) * 64).long().unbind(1)
        grid = torch.zeros(1, 1, 64, 64, 64, device=self.device)
        grid[0, 0, x, y, z] = 1
        return self.ss_encoder(grid, sample_posterior=False)

    @torch.no_grad()
    def generate(self, image, seed, cfg_strength=None, reference=None, alpha=0.0):
        """Generate a proxy from a 518x518 PIL image.

        `reference` is the latent of the input shape for shape guidance, and `alpha` its initial weight.
        """
        cond = self._encode_image(image)
        torch.manual_seed(seed)

        # Stage 1: sparse structure
        size = self.ss_flow.resolution
        noise = torch.randn(1, self.ss_flow.in_channels, size, size, size).to(self.device)
        latent = self._sample(self.ss_flow, noise, cond, cfg_strength, reference, alpha)
        coords = torch.argwhere(self.ss_decoder(latent) > 0)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0:
            return None

        # Stage 2: structured latents
        noise = SparseTensor(torch.randn(len(coords), self.slat_flow.in_channels).to(self.device), coords)
        with record_cross_attention(self.slat_flow, self.config["attention_chunk"]) as record:
            slat = self._sample(self.slat_flow, noise, cond)
        slat = slat * torch.tensor([SLAT_STD], device=self.device) + torch.tensor([SLAT_MEAN], device=self.device)

        mesh = self.slat_decoder(slat)[0]
        return Proxy(
            voxels=record.coords[:, 1:].cpu().numpy(),
            attention=record.total / record.count,
            vertices=mesh.vertices.cpu().numpy().astype(np.float64),
            faces=mesh.faces.cpu().numpy())

    def _encode_image(self, image):
        image = np.array(image.convert("RGB")).astype(np.float32) / 255
        image = torch.from_numpy(image).permute(2, 0, 1).to(self.device)
        tokens = self.image_encoder(((image - self.mean) / self.std)[None], is_training=True)["x_prenorm"]
        return F.layer_norm(tokens, tokens.shape[-1:])

    def _sample(self, model, x, cond, cfg_strength=None, reference=None, alpha=0.0):
        """Euler sampling with classifier-free guidance; `x` starts as noise."""
        cfg = self.config
        steps, (cfg_start, cfg_end) = cfg["steps"], cfg["cfg_interval"]
        cfg_strength = cfg["cfg_strength"] if cfg_strength is None else cfg_strength
        t = np.linspace(1, 0, steps + 1)
        t = (cfg["rescale_t"] * t / (1 + (cfg["rescale_t"] - 1) * t)).tolist()
        for i in range(steps):
            timestep = torch.tensor([1000 * t[i]], device=self.device, dtype=torch.float32)
            velocity = model(x, timestep, cond)
            if cfg_start <= t[i] <= cfg_end:
                uncond = model(x, timestep, torch.zeros_like(cond))
                velocity = (1 + cfg_strength) * velocity - cfg_strength * uncond
            x = x - (t[i] - t[i + 1]) * velocity
            if reference is not None:
                weight = alpha * (1 - i / steps)
                x = (1 - weight) * x + weight * reference
        return x


class AttentionRecord:
    total, count, coords = 0, 0, None


@contextmanager
def record_cross_attention(flow_model, chunk):
    """Average the image-conditioned cross-attention over all steps, layers and heads."""
    record = AttentionRecord()

    def forward(self, x, context):
        q = self._reshape_chs(self._linear(self.to_q, x), (self.num_heads, -1))
        k, v = self._fused_pre(self._linear(self.to_kv, context), num_fused=2).unbind(dim=2)
        k, v = k[0], v[0]

        scale = 1.0 / math.sqrt(q.feats.shape[-1])
        out = torch.empty_like(q.feats)
        attention = []
        for start in range(0, len(q.feats), chunk):
            part = slice(start, start + chunk)
            scores = torch.einsum("qhd,khd->hqk", q.feats[part].float(), k.float()) * scale
            probs = torch.softmax(scores, dim=-1).to(v.dtype)
            out[part] = torch.einsum("hqk,khd->qhd", probs, v)
            attention.append(probs.float().mean(dim=0))

        if context.any():   # skip the unconditional branch of classifier-free guidance
            record.total = record.total + torch.cat(attention)
            record.count += 1
            record.coords = q.coords
        return self._linear(self.to_out, self._reshape_chs(q.replace(out), (-1,)))

    modules = [m for m in flow_model.modules() if isinstance(m, SparseMultiHeadAttention) and m._type == "cross"]
    for module in modules:
        module.forward = forward.__get__(module)
    try:
        yield record
    finally:
        for module in modules:
            del module.forward
