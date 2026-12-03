"""Shared training plumbing: device + mixed precision, optional DDP, atomic checkpoints, time limits.

Precision per device:
  cuda  fp16 autocast + GradScaler (Kaggle T4 / P100 have no bf16)
  mps   bf16 autocast (Apple GPUs)
  cpu   fp32
Run on 2 GPUs with:  torchrun --nproc_per_node=2 train.py ...
"""
import contextlib
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Runtime:
    """Device, DDP rank, autocast and grad scaling in one place."""

    def __init__(self, device="auto", amp=True):
        self.ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if self.ddp:
            self.rank = int(os.environ["RANK"])
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.world = int(os.environ["WORLD_SIZE"])
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
                dist.init_process_group("nccl")
                self.device = torch.device("cuda", self.local_rank)
            else:   # CPU DDP (gloo): only for testing the multi-GPU code paths locally
                dist.init_process_group("gloo")
                self.device = torch.device("cpu")
        else:
            self.rank, self.local_rank, self.world = 0, 0, 1
            self.device = pick_device(device)
        t = self.device.type
        self.dtype = None
        if amp and t == "cuda":
            self.dtype = torch.float16
        elif amp and t == "mps":
            self.dtype = torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        if t == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    @property
    def main(self):
        return self.rank == 0

    def print(self, *a, **k):
        if self.main:
            print(*a, **k, flush=True)

    def autocast(self):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def wrap(self, model):
        if not self.ddp:
            return model
        ids = [self.local_rank] if self.device.type == "cuda" else None
        return torch.nn.parallel.DistributedDataParallel(model, device_ids=ids)

    def step(self, loss, opt, params, clip=1.0, sync_grads=False):
        """Backward + (unscale) + clip + optimizer step. Returns the grad norm (skips on fp16 overflow).

        sync_grads: all-reduce gradients by hand, for models not wrapped in DDP (SCST calls
        encode/decode directly, which DDP's hooks would not see)."""
        params = list(params)
        opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if sync_grads and self.ddp:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad.div_(self.world)
        self.scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, clip)
        self.scaler.step(opt)
        self.scaler.update()
        return norm

    def all_reduce_mean(self, x):
        if not self.ddp:
            return x
        x = x.detach().clone()
        dist.all_reduce(x)
        return x / self.world

    def any_flag(self, flag):
        """True on every rank if flag is True on any rank (used to stop together)."""
        if not self.ddp:
            return flag
        t = torch.tensor([1.0 if flag else 0.0], device=self.device)
        dist.all_reduce(t)
        return t.item() > 0

    def barrier(self):
        if self.ddp:
            dist.barrier()

    def close(self):
        if self.ddp:
            dist.destroy_process_group()


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def atomic_save(obj, path):
    """torch.save via a temp file + rename, so a crash or a Kaggle timeout never leaves a bad file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Clock:
    """Wall-clock budget: stop() turns True time_limit_min minutes after start (0 = never).

    save_due() turns True every save_every_min minutes, for periodic last.pt saves.
    """

    def __init__(self, time_limit_min=0.0, save_every_min=10.0):
        self.t0 = self.last_save = time.time()
        self.limit = time_limit_min * 60
        self.every = save_every_min * 60

    def elapsed_min(self):
        return (time.time() - self.t0) / 60

    def stop(self):
        return self.limit > 0 and time.time() - self.t0 > self.limit

    def save_due(self):
        if time.time() - self.last_save > self.every:
            self.last_save = time.time()
            return True
        return False


def seed_worker(worker_id):
    """Distinct python/numpy random streams per DataLoader worker (and per rank, via torch's seed)."""
    import random

    import numpy as np
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def infinite(loader, sampler=None, epoch=0):
    """Yield (epoch, batch) forever; sets the DistributedSampler epoch so shuffles differ."""
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for b in loader:
            yield epoch, b
        epoch += 1
