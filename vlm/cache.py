"""Image cache for v2.0 training: Karpathy splits of COCO + Flickr30k, images resized once
(short side 256, JPEG q90) and packed into a few big shard files.

Why: Kaggle gives 4 CPU cores, and decoding full-size COCO JPEGs is the bottleneck. Small
JPEGs decode ~5x faster, and a handful of shard files (instead of 150k small files) save
and restore quickly as notebook output.

  python -m vlm.cache prep --input /kaggle/input --out cache     # finds the JSONs + images itself

Layout of <out>:
  index.json                 {"images": [{"source", "split", "refs"}...]}  (row i = image i)
  images/shard_000.bin/.idx.npy ...  JPEG bytes + offsets (SHARD images per shard)
  DONE                       written last
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SHARD = 8192
SHORT_SIDE = 256
MAX_LONG = 512
KARPATHY = {"coco": "dataset_coco.json", "flickr30k": "dataset_flickr30k.json"}


# ---------------------------------------------------------------- discovery

def find_files(roots, names):
    """First file found for each wanted basename under roots: {name: path}."""
    found = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            for f in filenames:
                if f in names and f not in found:
                    found[f] = os.path.join(dirpath, f)
            if len(found) == len(names):
                return found
    return found


def index_images(roots):
    """basename -> path for every .jpg under roots (skipping COCO test sets, which we never use)."""
    out = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            dirnames[:] = [d for d in dirnames if not re.match(r"test20\d\d", d)]
            for f in filenames:
                if f.lower().endswith((".jpg", ".jpeg")):
                    out.setdefault(f, os.path.join(dirpath, f))
    return out


def load_karpathy(json_path, source, images):
    """Rows {source, split, refs, path} for one Karpathy JSON. restval counts as train."""
    data = json.loads(Path(json_path).read_text())
    rows, missing = [], 0
    for im in data["images"]:
        path = images.get(im["filename"])
        if path is None and "cocoid" in im:                       # COCO 2017 naming
            path = images.get(f"{im['cocoid']:012d}.jpg")
        if path is None:
            missing += 1
            continue
        split = "train" if im["split"] == "restval" else im["split"]
        rows.append({"source": source, "split": split, "path": path,
                     "refs": [s["raw"].strip() for s in im["sentences"]]})
    return rows, missing


# ---------------------------------------------------------------- building

def _shrink(path):
    im = Image.open(path)
    w, h = im.size
    s = SHORT_SIDE / min(w, h)
    if s < 1:
        im.draft("RGB", (int(w * s) + 1, int(h * s) + 1))      # fast JPEG decode at 1/2, 1/4...
    im = im.convert("RGB")
    w, h = im.size
    s = min(SHORT_SIDE / min(w, h), MAX_LONG / max(w, h), 1.0)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _build_shard(job):
    k, paths, out = job
    dst = Path(out) / "images" / f"shard_{k:03d}.bin"
    if dst.exists() and dst.with_suffix(".idx.npy").exists():
        return k
    blobs = [_shrink(p) for p in paths]
    offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(b) for b in blobs])
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        for b in blobs:
            f.write(b)
    np.save(dst.with_suffix(".idx.tmp.npy"), offsets)
    os.replace(dst.with_suffix(".idx.tmp.npy"), dst.with_suffix(".idx.npy"))
    os.replace(tmp, dst)
    return k


def build(input_roots, out, sources=("coco", "flickr30k"), workers=None, limit=None):
    out = Path(out)
    if (out / "DONE").exists():
        print(f"cache: {out} already built")
        return
    (out / "images").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if (out / "index.json").exists():                 # resuming a half-built cache
        rows = json.loads((out / "index.json").read_text())["images"]
    else:
        jsons = find_files(input_roots, {KARPATHY[s] for s in sources})
        print(f"cache: Karpathy split files: {jsons}")
        need = [s for s in sources if KARPATHY[s] not in jsons]
        if need:
            sys.exit(f"cache: no Karpathy split JSON for {need} under {input_roots}")
        images = index_images(input_roots)
        print(f"cache: indexed {len(images)} jpg files in {time.time() - t0:.0f}s")
        rows = []
        for s in sources:
            r, missing = load_karpathy(jsons[KARPATHY[s]], s, images)
            print(f"cache: {s}: {len(r)} images, {missing} missing")
            if missing > 0.01 * (len(r) + missing):
                sys.exit(f"cache: too many {s} images missing; is its image dataset attached?")
            if limit:
                r = r[:limit]
            rows += r
        (out / "index.json").write_text(json.dumps({"images": rows}))
    jobs = [(k, [r["path"] for r in rows[i:i + SHARD]], str(out)) for k, i in enumerate(range(0, len(rows), SHARD))]
    with Pool(workers or os.cpu_count()) as pool:
        for n, k in enumerate(pool.imap_unordered(_build_shard, jobs), 1):
            print(f"cache: shard {k} done ({n}/{len(jobs)}, {time.time() - t0:.0f}s)", flush=True)
    (out / "DONE").write_text("ok")
    print(f"cache: {len(rows)} images in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- reading

class ShardImages:
    """Random access to the cached JPEGs. Opens the shard files lazily (safe in DataLoader workers)."""

    def __init__(self, cache):
        self.cache = Path(cache)
        self.rows = json.loads((self.cache / "index.json").read_text())["images"]
        self._bins = {}

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        return {**self.__dict__, "_bins": {}}

    def _shard(self, k):
        if k not in self._bins:
            p = self.cache / "images" / f"shard_{k:03d}.bin"
            self._bins[k] = (np.memmap(p, dtype=np.uint8, mode="r"), np.load(p.with_suffix(".idx.npy")))
        return self._bins[k]

    def image(self, i):
        data, off = self._shard(i // SHARD)
        j = i % SHARD
        return Image.open(io.BytesIO(data[off[j]:off[j + 1]].tobytes())).convert("RGB")

    def indices(self, split, sources=None):
        splits = {split} if isinstance(split, str) else set(split)
        return [i for i, r in enumerate(self.rows)
                if r["split"] in splits and (sources is None or r["source"] in sources)]


def to_uint8(img):
    """PIL -> (3, H, W) uint8 tensor. Normalization happens on the GPU (normalize_pixels)."""
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def normalize_pixels(px):
    """uint8 (0..255) -> the model's [-1, 1] input (same as data.image_transform). Floats pass through."""
    if px.dtype == torch.uint8:
        return px.float().div_(127.5).sub_(1.0)
    return px


def eval_resize(img, size):
    """Resize short side + center crop, as data.image_transform(train=False)."""
    from torchvision.transforms import functional as TF
    img = TF.resize(img, size, antialias=True)
    return TF.center_crop(img, size)


class CacheCaptionDataset(Dataset):
    """One item per image: (uint8 pixels, ids, targets), with a random reference caption when training.

    overlay_p: chance of drawing a synthetic subtitle (training only; the caption is unchanged).
    """

    def __init__(self, cache, split, tok, cfg, train, overlay_p=0.0, sources=("coco",)):
        self.imgs = cache if isinstance(cache, ShardImages) else ShardImages(cache)
        self.idx = self.imgs.indices(split, sources)
        self.tok, self.cfg, self.train, self.overlay_p = tok, cfg, train, overlay_p
        if train:
            from torchvision import transforms as T
            self.rrc = T.RandomResizedCrop(cfg.image_size, scale=(0.5, 1.0), antialias=True)

    def __len__(self):
        return len(self.idx)

    def references(self, i):
        return self.imgs.rows[self.idx[i]]["refs"]

    def pil(self, i):
        return self.imgs.image(self.idx[i])

    def __getitem__(self, i):
        from .data import encode_caption
        img = self.pil(i)
        refs = self.references(i)
        if self.train:
            if self.overlay_p and random.random() < self.overlay_p:
                from .overlay import draw_overlay
                img = draw_overlay(img, random)
            img = self.rrc(img)
            cap = random.choice(refs)
        else:
            img = eval_resize(img, self.cfg.image_size)
            cap = refs[0]
        ids, tgt = encode_caption(self.tok, cap, self.cfg.max_text_len)
        return to_uint8(img), ids, tgt


class CacheImageDataset(Dataset):
    """(uint8 pixels, item index): for SCST and eval, where all references are used."""

    def __init__(self, cache, split, cfg, train, overlay_p=0.0, sources=("coco",)):
        self.base = CacheCaptionDataset(cache, split, None, cfg, train, overlay_p, sources)

    def __len__(self):
        return len(self.base)

    def references(self, i):
        return self.base.references(i)

    def __getitem__(self, i):
        b = self.base
        img = b.pil(i)
        if b.train:
            if b.overlay_p and random.random() < b.overlay_p:
                from .overlay import draw_overlay
                img = draw_overlay(img, random)
            img = b.rrc(img)
        else:
            img = eval_resize(img, b.cfg.image_size)
        return to_uint8(img), i


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="build the image cache from Karpathy JSONs + image folders")
    p.add_argument("--input", nargs="+", required=True, help="folders to search (e.g. /kaggle/input)")
    p.add_argument("--out", required=True)
    p.add_argument("--sources", nargs="+", default=["coco", "flickr30k"])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="first N images per source (dry runs)")
    a = ap.parse_args()
    build(a.input, a.out, a.sources, a.workers, a.limit)


if __name__ == "__main__":
    main()
