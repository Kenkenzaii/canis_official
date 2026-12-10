"""Train the view selector (Supp. Sec. S1.2) and the optional front-correction model (Supp. Sec. S1.6).

Stage "up" trains the up-direction head on renderings with known up axes. Stage "joint" starts from it and trains
both heads on inputs with outcome labels, with the loss L_up + L_bce + L_rank + 0.5 L_aux. Stage "front" trains the
separate 72-bin front-direction model on renderings with known front azimuths. All stages rotate all 12 renderings
of an input by the same random multiple of 90 degrees, with matching labels and cameras. The best epoch on the
validation objects is exported as view_selector.safetensors ("up"/"joint") or view_selector_front.safetensors ("front").

  torchrun --nproc_per_node 7 -m training.train_selector --index data/selector_index.jsonl --out runs/up \
      --stage up --batch 16 --epochs 3 --lr 3e-4 --warmup 1000
  torchrun --nproc_per_node 7 -m training.train_selector --index data/selector_labels_index.jsonl --out runs/joint \
      --stage joint --init runs/up/best.pt --batch 8 --epochs 3 --lr 1e-4 --warmup 300
  torchrun --nproc_per_node 7 -m training.train_selector --index data/selector_index.jsonl --out runs/front \
      --stage front --init runs/up/best.pt --batch 16 --epochs 3 --lr 3e-4 --warmup 1000
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from canis.renderer import NUM_DIRECTIONS, NUM_ROLLS, ROLL_STEP
from canis.selector import (BIN_SIZE, HEADS, IMAGENET_MEAN, IMAGENET_STD, NUM_BINS, CrossViewLayer, LoRALinear,
                            ViewEncoder, build_backbone)

from .common import read_jsonl, roll_matrix

UP_SIGMA = 7.5
RANK_TEMPERATURE = 15.0


def up_target(angles, shift):
    """Soft target over the in-plane rotation that makes the view upright."""
    centers = np.arange(NUM_BINS) * BIN_SIZE
    target = np.zeros(NUM_BINS)
    for angle in angles:
        diff = (centers - (-(angle + shift)) % 360 + 180) % 360 - 180
        target += np.exp(-0.5 * (diff / UP_SIGMA) ** 2)
    return target / max(target.sum(), 1e-9)


def front_target(angles):
    """Soft target over the front azimuth about the up axis (invariant to in-plane image rotation)."""
    centers = np.arange(NUM_BINS) * BIN_SIZE
    target = np.zeros(NUM_BINS)
    for angle in angles:
        diff = (centers - angle % 360 + 180) % 360 - 180
        target += np.exp(-0.5 * (diff / UP_SIGMA) ** 2)
    return target / max(target.sum(), 1e-9)


class SelectorDataset(torch.utils.data.Dataset):
    def __init__(self, index, split, labelled_only=False, front_only=False, augment=False, seed=0):
        rows = [r for r in read_jsonl(index) if r["split"] == split and (r["labels"] or not labelled_only)]
        if front_only:
            rows = [r for r in rows if any(f["angles"] and f["weight"] > 0 for f in r.get("front", ()))]
            if not rows:
                raise ValueError(f"No {split} rows with front labels in {index}; re-run make_selector_data.")
        self.rows = rows
        self.augment, self.rng = augment, random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        shift = self.rng.choice((0, 90, 180, 270)) if self.augment else 0
        images = []
        for d in range(NUM_DIRECTIONS):
            image = Image.open(Path(row["scene"]) / "views" / f"d{d:02d}.jpg").convert("RGB")
            images.append(torch.from_numpy(np.asarray(image.rotate(shift) if shift else image).copy()).permute(2, 0, 1))
        up = np.stack([up_target(u["angles"], shift) if u["angles"] else np.full(NUM_BINS, 1 / NUM_BINS)
                       for u in row["up"]])
        weight = np.array([np.clip((u["length"] - 0.3) / 0.4, 0, 1) if u["angles"] else 0.0 for u in row["up"]])
        front_entries = row.get("front")
        if front_entries:
            front = np.stack([front_target(f["angles"]) if f["angles"] else np.full(NUM_BINS, 1 / NUM_BINS)
                              for f in front_entries])
            front_weight = np.array([f["weight"] if f["angles"] else 0.0 for f in front_entries])
        else:
            front = np.full((NUM_DIRECTIONS, NUM_BINS), 1 / NUM_BINS)
            front_weight = np.zeros(NUM_DIRECTIONS)

        # informativeness[v, j] is view v rotated counter-clockwise by 30j degrees, i.e. roll -j.
        mask = np.zeros((NUM_DIRECTIONS, NUM_ROLLS), bool)
        success, error, up_ok = (np.zeros((NUM_DIRECTIONS, NUM_ROLLS)) for _ in range(3))
        for name, label in row["labels"].items():
            d, j = int(name[1:3]), -int(name[-2:]) % NUM_ROLLS
            j = (j - shift // ROLL_STEP) % NUM_ROLLS
            mask[d, j], success[d, j], error[d, j], up_ok[d, j] = True, label["success"], label["error"], label["up_ok"]
        world_to_view = np.asarray(row["world_to_view"], dtype=np.float32)
        if shift:
            world_to_view = np.einsum("ij,djk->dik", roll_matrix(-shift // ROLL_STEP), world_to_view)
        as_float = lambda x: torch.tensor(x, dtype=torch.float32)
        return dict(images=torch.stack(images), world_to_view=as_float(world_to_view), up_target=as_float(up),
                    up_weight=as_float(weight), front_target=as_float(front), front_weight=as_float(front_weight),
                    q_mask=torch.from_numpy(mask), q_success=as_float(success), q_error=as_float(error),
                    q_up_ok=as_float(up_ok), index=i)


class DropoutCrossViewLayer(CrossViewLayer):
    def __init__(self, dim, num_heads, dropout):
        super().__init__(dim, num_heads)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        B, V, D = x.shape
        head_dim = D // self.num_heads
        q, k, v = self.qkv(self.n1(x)).reshape(B, V, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        attention = (q @ k.transpose(-1, -2)) / math.sqrt(head_dim) + bias
        x = x + self.drop(self.o((attention.softmax(-1) @ v).transpose(1, 2).reshape(B, V, D)))
        return x + self.drop(self.ff(self.n2(x)))


class TrainableSelector(nn.Module):
    """canis.selector.ViewSelector with dropout, trainable LoRA and the auxiliary head of stage 2
    (does the proxy generated from the view have the right up axis?). The parameter names are the same."""

    def __init__(self, dim=256, num_layers=4, num_heads=8, dropout=0.1, num_lora_blocks=8):
        super().__init__()
        self.backbone = build_backbone(num_lora_blocks)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.lora_start = len(self.backbone.blocks) - num_lora_blocks
        for module in self.backbone.modules():
            if isinstance(module, LoRALinear):
                nn.init.kaiming_uniform_(module.down.weight, a=math.sqrt(5))
                nn.init.zeros_(module.up.weight)
                module.down.weight.requires_grad_(True)
                module.up.weight.requires_grad_(True)
        self.encoder = ViewEncoder(dim=dim)
        self.encoder.out[1], self.encoder.out[4] = nn.Dropout(dropout), nn.Dropout(dropout)
        nn.init.trunc_normal_(self.encoder.pos, std=0.02)
        nn.init.normal_(self.encoder.q, std=0.02)
        self.pose_mlp = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, num_layers * num_heads))
        self.layers = nn.ModuleList(DropoutCrossViewLayer(dim, num_heads, dropout) for _ in range(num_layers))
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleDict({"up": nn.Linear(dim, HEADS["up"]),
                                    "informativeness": nn.Linear(dim, HEADS["informativeness"]),
                                    "front": nn.Linear(dim, HEADS["front"]),
                                    "aux": nn.Linear(dim, NUM_ROLLS)})
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def tokens(self, images):
        backbone = self.backbone
        with torch.no_grad():
            x = backbone.prepare_tokens_with_masks((images.float() / 255 - self.mean) / self.std, None)
            for block in backbone.blocks[:self.lora_start]:
                x = block(x)
        for block in backbone.blocks[self.lora_start:]:
            x = checkpoint(block, x, use_reentrant=False) if self.training else block(x)
        x = F.layer_norm(x, x.shape[-1:])
        return x[:, 0], x[:, 1 + backbone.num_register_tokens:]

    def forward(self, images, world_to_view):
        B, V = images.shape[:2]
        x = self.encoder(*self.tokens(images.flatten(0, 1))).view(B, V, -1)
        relative = torch.einsum("bvij,bukj->bvuik", world_to_view, world_to_view).flatten(-2)
        bias = self.pose_mlp(relative).unflatten(-1, (len(self.layers), -1)).permute(3, 0, 4, 1, 2)
        for layer, layer_bias in zip(self.layers, bias):
            x = layer(x, layer_bias)
        x = self.norm(x)
        return {name: head(x) for name, head in self.heads.items()}

    def trainable_state(self):
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("backbone.") or ".down." in k or ".up." in k}


def losses(out, batch, stage):
    if stage == "front":
        weight = batch["front_weight"]
        l_front = -(batch["front_target"] * out["front"].float().log_softmax(-1)).sum(-1)
        loss = (l_front * weight).sum() / weight.sum().clamp(min=1)
        return dict(front=loss, total=loss)
    weight = batch["up_weight"]
    l_up = -(batch["up_target"] * out["up"].float().log_softmax(-1)).sum(-1)
    result = dict(up=(l_up * weight).sum() / weight.sum().clamp(min=1))
    result["total"] = result["up"]
    mask = batch["q_mask"]
    if stage == "up" or not mask.any():
        return result
    q = out["informativeness"].float().flatten(1)
    mask, error = mask.flatten(1), batch["q_error"].flatten(1)
    result["bce"] = F.binary_cross_entropy_with_logits(q[mask], batch["q_success"].flatten(1)[mask])
    result["aux"] = F.binary_cross_entropy_with_logits(
        out["aux"].float().flatten(1)[mask], batch["q_up_ok"].flatten(1)[mask])
    ranks = []
    for s in range(len(q)):
        m = mask[s]
        if m.sum() < 2 or error[s][m].max() - error[s][m].min() < 1.0:
            continue
        target = (-error[s][m] / RANK_TEMPERATURE).softmax(0)
        ranks.append(-(target * q[s][m].log_softmax(0)).sum())
    result["rank"] = torch.stack(ranks).mean() if ranks else q.sum() * 0
    result["total"] = result["up"] + result["bce"] + result["rank"] + 0.5 * result["aux"]
    return result


@torch.no_grad()
def evaluate(model, loader, device, rows, stage):
    """Up or front accuracy within 15 degrees, and success of the picked candidate (unlabelled picks count as failures)."""
    model.eval()
    hits, total, picks = 0.0, 0.0, {}
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["images"], batch["world_to_view"])
        if stage == "front":
            predicted = out["front"].float().argmax(-1)
            target, weight, min_weight = batch["front_target"], batch["front_weight"], 0.3
        else:
            predicted = out["up"].float().argmax(-1)
            target, weight, min_weight = batch["up_target"], batch["up_weight"], 0.99
        for b in range(len(predicted)):
            for v in range(NUM_DIRECTIONS):
                near = target[b, v].roll(-int(predicted[b, v]), 0)[[0, 1, 2, 3, -3, -2, -1]].sum()
                if weight[b, v] > min_weight:
                    hits, total = hits + float(near > 0.05), total + 1
            if stage != "front":
                row = rows[int(batch["index"][b])]
                if row["labels"]:
                    d, j = divmod(int(out["informativeness"][b].float().argmax()), NUM_ROLLS)
                    label = row["labels"].get(f"d{d:02d}_r{-j % NUM_ROLLS:02d}")
                    picks.setdefault(row["object_id"], []).append(label["success"] if label else 0.0)
    model.train()
    if stage == "front":
        return dict(front_accuracy_15=hits / max(total, 1))
    metrics = dict(up_accuracy_15=hits / max(total, 1))
    if picks:
        metrics["pick_success"] = float(np.mean([np.mean(v) for v in picks.values()]))
    return metrics


def export(state, path, stage):
    allowed = ("heads.front.",) if stage == "front" else ("heads.up.", "heads.informativeness.")
    save_file({k: v.contiguous() for k, v in state.items()
               if not k.startswith("heads.") or k.startswith(allowed)}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", choices=["up", "joint", "front"], default="up")
    parser.add_argument("--init", help="best.pt of the previous stage")
    parser.add_argument("--batch", type=int, default=8, help="inputs per GPU (12 images each)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--val_limit", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group(os.environ.get("SELECTOR_DIST_BACKEND", "nccl"))
    rank = dist.get_rank() if distributed else 0
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)

    model = TrainableSelector(dropout=args.dropout).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["model"], strict=False)
    labelled_only, front_only = args.stage == "joint", args.stage == "front"
    train = SelectorDataset(args.index, "train", labelled_only=labelled_only, front_only=front_only,
                            augment=True, seed=args.seed + rank)
    val = SelectorDataset(args.index, "val", labelled_only=labelled_only, front_only=front_only)
    if len(val.rows) > args.val_limit:
        val.rows = [val.rows[int(i * len(val.rows) / args.val_limit)] for i in range(args.val_limit)]
    sampler = torch.utils.data.DistributedSampler(train, shuffle=True, seed=args.seed) if distributed else None
    loader = torch.utils.data.DataLoader(
        train, batch_size=args.batch, sampler=sampler, shuffle=sampler is None, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val, batch_size=args.batch, num_workers=args.workers)
    net = nn.parallel.DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True) \
        if distributed else model

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1, s / max(1, steps)))))
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))
        print(f"{len(train)} training and {len(val)} validation inputs", flush=True)

    best, step, start = -1.0, 0, time.time()
    for epoch in range(args.epochs):
        if sampler:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = net(batch["images"], batch["world_to_view"])
            loss = losses(output, batch, args.stage)
            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if rank == 0 and step % 50 == 0:
                print(json.dumps(dict(step=step, epoch=epoch, seconds_per_step=round((time.time() - start) / step, 2),
                                      **{k: round(float(v), 4) for k, v in loss.items()})), flush=True)
        if rank == 0:
            metrics = dict(evaluate(model, val_loader, device, val.rows, args.stage), epoch=epoch, step=step)
            print("validation", json.dumps(metrics), flush=True)
            with open(out / "val.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")
            state = model.trainable_state()
            torch.save(dict(model=state, args=vars(args), metrics=metrics), out / "last.pt")
            if args.stage == "front":
                score, ckpt_name = metrics["front_accuracy_15"], "view_selector_front.safetensors"
            elif args.stage == "joint":
                score, ckpt_name = metrics.get("pick_success", metrics["up_accuracy_15"]), "view_selector.safetensors"
            else:
                score, ckpt_name = metrics["up_accuracy_15"], "view_selector.safetensors"
            if score > best:
                best = score
                torch.save(dict(model=state, args=vars(args), metrics=metrics), out / "best.pt")
                export(state, out / ckpt_name, args.stage)
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
