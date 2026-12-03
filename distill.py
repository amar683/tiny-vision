"""Distill our ViT-Tiny from DINOv2-small patch features (DINOv2 is a training-time teacher only).

  # 1. teacher features for every cached image, V views each, int8 shards (~3.9 GB per view)
  python distill.py features --cache cache --feats cache/feats --views 2
  # 2. train the student to match them (cosine + MSE), resumable, time-capped
  python distill.py train --cache cache --feats cache/feats --out runs/distill --epochs 30
  torchrun --nproc_per_node=2 distill.py train ...      # 2 GPUs

Views: view 0 is exactly the captioner's eval crop (resize short side + center crop); views
1.. are seeded random-resized crops. Crop boxes are recomputed from (image, view) at train
time, so the student sees the same pixels the teacher saw, plus a horizontal flip (target
grid flipped too), GPU colour jitter and, sometimes, a synthetic subtitle the teacher never
saw (so the student learns to look past text).

Targets: DINOv2 last_hidden_state at 224 px (16x16 patches) average-pooled to 8x8, plus CLS
= 65 x 384 per view. The student's 14x14 grid is adaptive-pooled to 8x8 and mapped to 384
dims by a linear head that is thrown away after distillation.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from vlm.cache import SHARD, ShardImages, to_uint8
from vlm.config import ENCODER_PRESETS, get_config
from vlm.encoder import VisionEncoder
from vlm.trainutil import Clock, Runtime, atomic_save, infinite, seed_worker

TEACHER = "facebook/dinov2-small"
T_RES, T_GRID, T_DIM = 224, 8, 384          # teacher input size, pooled grid, feature dim
N_TOK = T_GRID * T_GRID + 1                  # 64 pooled patches + CLS


def view_box(w, h, idx, view):
    """Crop box (l, t, r, b) for view `view` of image `idx`. Deterministic."""
    if view == 0:
        s = min(w, h)
        l, t = (w - s) / 2, (h - s) / 2
        return (l, t, l + s, t + s)
    rng = random.Random(idx * 1_000_003 + view)
    area = w * h
    for _ in range(10):
        a = area * rng.uniform(0.25, 1.0)
        r = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = math.sqrt(a * r), math.sqrt(a / r)
        if cw <= w and ch <= h:
            l, t = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
            return (l, t, l + cw, t + ch)
    return view_box(w, h, idx, 0)


def crop(img, idx, view, size):
    return img.resize((size, size), Image.BICUBIC, box=view_box(*img.size, idx, view))


def feat_paths(feats, view, shard):
    feats = Path(feats)
    return feats / f"v{view}_{shard:03d}.npy", feats / f"s{view}_{shard:03d}.npy"


# ---------------------------------------------------------------- 1. teacher features

class TeacherViews(Dataset):
    def __init__(self, imgs, indices, view):
        self.imgs, self.indices, self.view = imgs, indices, view

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        return to_uint8(crop(self.imgs.image(idx), idx, self.view, T_RES))


@torch.no_grad()
def teacher_forward(vit, px, rt):
    x = px.float().div_(255)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    with rt.autocast():
        h = vit(pixel_values=(x - mean) / std).last_hidden_state.float()   # (B, 1 + 16*16, 384)
    cls, patches = h[:, :1], h[:, 1:]
    g = int(patches.size(1) ** 0.5)
    patches = patches.transpose(1, 2).reshape(-1, T_DIM, g, g)
    patches = F.adaptive_avg_pool2d(patches, T_GRID).flatten(2).transpose(1, 2)
    return torch.cat([cls, patches], 1)                                     # (B, 65, 384)


def quantize(f):
    """Per-token symmetric int8: f ~= q * s / 127."""
    s = f.abs().amax(-1).clamp(min=1e-6)
    q = torch.round(f / s[..., None] * 127).clamp(-127, 127).to(torch.int8)
    return q, s.half()


def cmd_features(a):
    from transformers import Dinov2Model

    rt = Runtime(a.device)
    imgs = ShardImages(a.cache)
    feats = Path(a.feats)
    feats.mkdir(parents=True, exist_ok=True)
    if (feats / "DONE").exists():
        rt.print(f"features: {feats} already done")
        return
    vit = Dinov2Model.from_pretrained(TEACHER).to(rt.device).eval()
    n_shards = math.ceil(len(imgs) / SHARD)
    t0, done = time.time(), 0
    for k in range(n_shards):
        if k % rt.world != rt.rank:
            continue
        idx = list(range(k * SHARD, min(len(imgs), (k + 1) * SHARD)))
        for v in range(a.views):
            qp, sp = feat_paths(feats, v, k)
            if qp.exists() and sp.exists():
                continue
            loader = DataLoader(TeacherViews(imgs, idx, v), batch_size=a.batch_size, num_workers=a.workers)
            qs, ss = [], []
            for px in loader:
                q, s = quantize(teacher_forward(vit, px.to(rt.device, non_blocking=True), rt))
                qs.append(q.cpu())
                ss.append(s.cpu())
            for arr, p in ((torch.cat(qs).numpy(), qp), (torch.cat(ss).numpy(), sp)):
                tmp = p.with_name(p.stem + ".tmp.npy")
                np.save(tmp, arr)
                tmp.replace(p)
            done += len(idx)
            rt.print(f"features: shard {k} view {v} ({done / (time.time() - t0):.0f} img/s)")
    rt.barrier()
    if rt.main:
        # per-channel mean/std over shard 0 view 0, to standardize targets
        q = np.load(feat_paths(feats, 0, 0)[0]).astype(np.float32)
        s = np.load(feat_paths(feats, 0, 0)[1]).astype(np.float32)
        f = q * s[..., None] / 127
        np.savez(feats / "stats.npz", mean=f.mean((0, 1)), std=f.std((0, 1)) + 1e-4)
        (feats / "meta.json").write_text(json.dumps({"teacher": TEACHER, "views": a.views, "res": T_RES,
                                                     "grid": T_GRID, "images": len(imgs)}))
        (feats / "DONE").write_text("ok")
        rt.print(f"features: done in {time.time() - t0:.0f}s")
    rt.close()


# ---------------------------------------------------------------- 2. student training

class DistillDataset(Dataset):
    def __init__(self, imgs, feats, indices, views, size, train, overlay_p=0.0):
        self.imgs, self.feats, self.indices = imgs, Path(feats), indices
        self.views, self.size, self.train, self.overlay_p = views, size, train, overlay_p
        self._mm = {}

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        return {**self.__dict__, "_mm": {}}

    def _target(self, idx, view):
        k, j = divmod(idx, SHARD)
        key = (view, k)
        if key not in self._mm:
            qp, sp = feat_paths(self.feats, view, k)
            self._mm[key] = (np.load(qp, mmap_mode="r"), np.load(sp, mmap_mode="r"))
        q, s = self._mm[key]
        return np.array(q[j]), np.array(s[j])

    def __getitem__(self, i):
        idx = self.indices[i]
        view = random.randrange(self.views) if self.train else 0
        img = self.imgs.image(idx)
        if self.train and self.overlay_p and random.random() < self.overlay_p:
            from vlm.overlay import draw_overlay
            img = draw_overlay(img, random)
        img = crop(img, idx, view, self.size)
        q, s = self._target(idx, view)
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            grid = q[1:].reshape(T_GRID, T_GRID, T_DIM)[:, ::-1].reshape(-1, T_DIM)
            q = np.concatenate([q[:1], grid])
            sg = s[1:].reshape(T_GRID, T_GRID)[:, ::-1].reshape(-1)
            s = np.concatenate([s[:1], sg])
        return to_uint8(img), torch.from_numpy(np.ascontiguousarray(q)), torch.from_numpy(np.ascontiguousarray(s))


class Student(nn.Module):
    """ViT-Tiny + throwaway projection heads onto the teacher's 384-dim space."""

    def __init__(self, cfg):
        super().__init__()
        self.encoder = VisionEncoder(cfg)
        self.head = nn.Linear(cfg.enc_dim, T_DIM)
        self.cls_head = nn.Linear(cfg.enc_dim, T_DIM)

    def forward(self, px):
        x = self.encoder.features(px)                                   # (B, g*g, D)
        B, N, D = x.shape
        g = int(N ** 0.5)
        grid = F.adaptive_avg_pool2d(x.transpose(1, 2).reshape(B, D, g, g), T_GRID).flatten(2).transpose(1, 2)
        return torch.cat([self.cls_head(x.mean(1, keepdim=True)), self.head(grid)], 1)   # (B, 65, 384)


def color_jitter(x, strength=0.2, gray_p=0.05):
    """Per-image brightness / contrast / saturation jitter on [0,1] images, on the GPU."""
    B = x.size(0)
    r = lambda: 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * strength
    x = x * r()
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r() + m
    gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    sat = r() * (torch.rand(B, 1, 1, 1, device=x.device) > gray_p)
    x = (x - gray) * sat + gray
    return x.clamp(0, 1)


def distill_loss(pred, q, s, mean, std):
    t = (q.float() * (s.float() / 127)[..., None] - mean) / std
    pred = pred.float()
    cos = 1 - F.cosine_similarity(pred, t, dim=-1).mean()
    mse = F.mse_loss(pred, t)
    return cos + mse, cos, mse


def cmd_train(a):
    rt = Runtime(a.device, amp=not a.no_amp)
    torch.manual_seed(a.seed + rt.rank)
    random.seed(a.seed + rt.rank)
    out = Path(a.out)
    if rt.main:
        out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        rt.print(f"distill: {out} already finished")
        return
    feats = Path(a.feats)
    meta = json.loads((feats / "meta.json").read_text())
    stats = np.load(feats / "stats.npz")
    mean = torch.tensor(stats["mean"], device=rt.device)
    std = torch.tensor(stats["std"], device=rt.device)
    cfg = get_config(ENCODER_PRESETS[a.arch], image_size=a.image_size)

    imgs = ShardImages(a.cache)
    srcs = set(a.sources)
    train_idx = [i for i, r in enumerate(imgs.rows) if r["source"] in srcs and r["split"] in ("train", "val" if a.use_val else "train")]
    val_idx = [i for i, r in enumerate(imgs.rows) if r["source"] == "coco" and r["split"] == "val"][:a.val_images]
    if a.limit:
        train_idx = train_idx[:a.limit]
    train_ds = DistillDataset(imgs, feats, train_idx, meta["views"], cfg.image_size, True, a.overlay_p)
    val_ds = DistillDataset(imgs, feats, val_idx, 1, cfg.image_size, False)

    per_rank = a.batch_size // rt.world
    sampler = DistributedSampler(train_ds, rt.world, rt.rank, seed=a.seed) if rt.ddp else None
    loader = DataLoader(train_ds, batch_size=per_rank, shuffle=sampler is None, sampler=sampler,
                        num_workers=a.workers, drop_last=True, pin_memory=rt.device.type == "cuda",
                        persistent_workers=a.workers > 0, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_ds, batch_size=per_rank, num_workers=a.workers)
    steps_per_epoch = len(train_ds) // a.batch_size
    total = a.steps or a.epochs * steps_per_epoch
    warmup = min(a.warmup_epochs * steps_per_epoch, total // 10 + 1)

    model = Student(cfg).to(rt.device)
    rt.print(f"distill: student {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.2f}M params, "
             f"{len(train_ds)} train images x {meta['views']} views, {total} steps "
             f"({total / max(steps_per_epoch, 1):.1f} epochs), batch {a.batch_size}, world {rt.world}, device {rt.device}")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98))
    start, epoch = 0, 0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rt.scaler.load_state_dict(ck["scaler"])
        start, epoch = ck["step"], ck["epoch"]
        rt.print(f"distill: resumed at step {start} (epoch {epoch})")
    dmodel = rt.wrap(model)

    def lr_at(step):
        if step < warmup:
            return a.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))

    def save(step, ep):
        if rt.main:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": rt.scaler.state_dict(),
                         "step": step, "epoch": ep, "config": cfg.to_dict()}, out / "last.pt")
            atomic_save({"encoder": model.encoder.state_dict(), "config": cfg.to_dict(), "step": step},
                        out / "encoder.pt")

    @torch.no_grad()
    def validate():
        model.eval()
        tot, n = 0.0, 0
        for px, q, s in val_loader:
            x = px.to(rt.device).float().div_(127.5).sub_(1)
            with rt.autocast():
                pred = model(x)
            t = q.to(rt.device).float() * (s.to(rt.device).float() / 127)[..., None]
            tot += F.cosine_similarity(pred.float(), (t - mean) / std, dim=-1).mean(1).sum().item()
            n += px.size(0)
        model.train()
        return tot / max(n, 1)

    clock = Clock(a.time_limit_min, a.save_every_min)
    it = infinite(loader, sampler, epoch)
    model.train()
    t0, seen, step = time.time(), 0, start
    while step < total:
        ep, (px, q, s) = next(it)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x = px.to(rt.device, non_blocking=True).float().div_(255)
        x = color_jitter(x) * 2 - 1
        with rt.autocast():
            pred = dmodel(x)
        loss, cos, mse = distill_loss(pred, q.to(rt.device, non_blocking=True), s.to(rt.device, non_blocking=True), mean, std)
        rt.step(loss, opt, model.parameters())
        step += 1
        seen += px.size(0) * rt.world
        if step % a.log_every == 0 or step == 1:
            rt.print(f"step {step:6d}/{total}  ep {ep}  loss {loss.item():.4f} (cos {cos.item():.4f} mse {mse.item():.4f})  "
                     f"lr {lr_at(step):.2e}  {seen / (time.time() - t0):.0f} img/s  {clock.elapsed_min():.0f} min")
            t0, seen = time.time(), 0
        if step % a.eval_every == 0 or step == total:
            rt.print(f"--- val (coco val, view 0): patch cosine to teacher {validate():.4f}")
        if rt.any_flag(clock.save_due()) or step == total:
            save(step, ep)
        if rt.any_flag(clock.stop()) and step < total:
            save(step, ep)
            rt.print(f"distill: time limit reached at step {step}/{total}; saved {out / 'last.pt'}, rerun with --resume")
            rt.close()
            return
    if rt.main:
        (out / "DONE").write_text(json.dumps({"steps": total, "val_cosine": validate()}))
        rt.print(f"distill: finished, encoder in {out / 'encoder.pt'}")
    rt.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features", help="compute and cache teacher features")
    f.add_argument("--cache", required=True)
    f.add_argument("--feats", required=True)
    f.add_argument("--views", type=int, default=2)
    f.add_argument("--batch-size", type=int, default=256)
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--device", default="auto")

    t = sub.add_parser("train", help="train the student encoder")
    t.add_argument("--cache", required=True)
    t.add_argument("--feats", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--arch", default="vit-tiny", choices=list(ENCODER_PRESETS))
    t.add_argument("--image-size", type=int, default=224)
    t.add_argument("--sources", nargs="+", default=["coco", "flickr30k"])
    t.add_argument("--use-val", action="store_true", help="also train on val splits (not COCO test)")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--steps", type=int, default=0, help="override total steps (dry runs)")
    t.add_argument("--batch-size", type=int, default=256, help="global batch (split across GPUs)")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--min-lr", type=float, default=1e-5)
    t.add_argument("--warmup-epochs", type=int, default=1)
    t.add_argument("--weight-decay", type=float, default=0.05)
    t.add_argument("--overlay-p", type=float, default=0.15)
    t.add_argument("--val-images", type=int, default=1000)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--time-limit-min", type=float, default=0, help="save and exit after this many minutes")
    t.add_argument("--save-every-min", type=float, default=15)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--no-amp", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    a = ap.parse_args()
    cmd_features(a) if a.cmd == "features" else cmd_train(a)


if __name__ == "__main__":
    main()
