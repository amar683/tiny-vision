"""Train the caption model: vision encoder + adapter + decoder.

  python train.py --dataset shapes --preset nano --steps 600          # sanity check, minutes
  python train.py --dataset jxie/flickr8k --preset tiny --steps 20000  # v1-style, HF dataset
  python train.py ... --encoder dinov2-small   # v1.0: frozen DINOv2, train adapter + decoder
  python train.py ... --resume                 # continue an interrupted run from <out>/last.pt

v2.0 (all weights ours; see kaggle/VISION.md), on the Karpathy cache from `python -m vlm.cache`:
  python train.py --cache cache --preset v2 --encoder vit-tiny-distilled \\
      --encoder-init runs/distill/encoder.pt --tokenizer bpe --text-overlay-p 0.3 --amp --out runs/caption
  python train.py --cache cache --scst --init-from runs/caption --amp --out runs/scst
  torchrun --nproc_per_node=2 train.py ...      # 2 GPUs (DDP)

Precision: --amp = fp16 autocast + GradScaler on CUDA, bf16 on MPS. --time-limit-min makes
a run save last.pt and exit cleanly (rerun with --resume), for Kaggle's 12 h sessions.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler, Subset

from vlm import BPETokenizer, Captioner, WordTokenizer, get_config, load_tokenizer
from vlm.cache import CacheCaptionDataset, CacheImageDataset, ShardImages, normalize_pixels
from vlm.config import ModelConfig
from vlm.data import (HFCaptionDataset, ShapesDataset, find_columns, iter_caption_texts,
                      shape_caption_texts)
from vlm.metrics import CiderD, cider_d
from vlm.trainutil import Clock, Runtime, atomic_save, infinite, seed_worker


def make_tokenizer(args, texts):
    if args.tokenizer == "bpe":
        return BPETokenizer.train(texts, vocab_size=args.vocab_size)
    return WordTokenizer.train(texts, max_vocab=args.max_vocab, **({"min_freq": 1} if args.dataset == "shapes" else {}))


def build_data(args, cfg_overrides, rt):
    """Returns tok, cfg, train_ds, val_ds. val_ds has .references(i) for CIDEr."""
    if args.cache:
        imgs = ShardImages(args.cache)
        srcs = tuple(args.sources)
        texts = (c for i in imgs.indices("train", srcs) for c in imgs.rows[i]["refs"])
        tok = make_tokenizer(args, texts)
        cfg = get_config(args.preset, vocab_size=len(tok), **cfg_overrides)
        train_ds = CacheCaptionDataset(imgs, "train", tok, cfg, True, args.text_overlay_p, srcs)
        val_ds = CacheCaptionDataset(imgs, "val", tok, cfg, False, 0.0, ("coco",))
        rt.print(f"cache {args.cache}: {len(train_ds)} train images ({'+'.join(srcs)}), {len(val_ds)} coco val images")
        return tok, cfg, train_ds, val_ds

    if args.dataset == "shapes":
        tok = make_tokenizer(args, shape_caption_texts())
        cfg = get_config(args.preset, vocab_size=len(tok), **cfg_overrides)
        train_ds = ShapesDataset(args.limit or 20000, tok, cfg, seed=1)
        val_ds = ShapesDataset(256, tok, cfg, seed=2)
        return tok, cfg, train_ds, val_ds

    from datasets import load_dataset

    ds = load_dataset(args.dataset)
    train_split = ds["train"]
    val_name = next((s for s in ("validation", "val", "test") if s in ds), None)
    if val_name is None:
        parts = train_split.train_test_split(test_size=0.05, seed=0)
        train_split, val_split = parts["train"], parts["test"]
    else:
        val_split = ds[val_name]
    if args.limit:
        train_split = train_split.select(range(min(args.limit, len(train_split))))
    image_col, cap_cols = find_columns(train_split)
    rt.print(f"dataset {args.dataset}: {len(train_split)} train / {len(val_split)} val, "
             f"image={image_col!r} captions={cap_cols}")
    tok = make_tokenizer(args, iter_caption_texts(train_split, cap_cols))
    cfg = get_config(args.preset, vocab_size=len(tok), **cfg_overrides)
    train_ds = HFCaptionDataset(train_split, tok, cfg, True, image_col, cap_cols)
    val_ds = HFCaptionDataset(val_split, tok, cfg, False, image_col, cap_cols)
    return tok, cfg, train_ds, val_ds


def set_tok(ds, tok):
    for d in (ds, getattr(ds, "dataset", None), getattr(ds, "base", None)):
        if d is not None and hasattr(d, "tok"):
            d.tok = tok


def use_cider_possible(args):
    return bool(args.cache and args.cider_images)


def pixels_only(batch):
    return torch.stack([x[0] for x in batch]), None


def param_groups(model, args):
    """Encoder params get lr * enc_lr_mult; no weight decay on norms / biases / embeddings' 1-d params."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        enc = n.startswith("encoder.")
        key = ("enc" if enc else "dec", p.dim() >= 2)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": args.weight_decay if p.dim() >= 2 else 0.0,
                           "lr_mult": args.enc_lr_mult if enc else 1.0, "is_enc": enc}
        groups[key]["params"].append(p)
    return list(groups.values())


def lr_at(step, args, total):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, total - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * p))


def even_subset(ds, n):
    """Evenly spaced rows (COCO-per-caption datasets store an image's 5 captions next to each other)."""
    n = min(len(ds), n)
    return [round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)]


@torch.no_grad()
def greedy_captions(model, tok, pixels_iter, rt, max_len=None):
    model.eval()
    out = []
    for px in pixels_iter:
        with rt.autocast():
            ids = generate(model, normalize_pixels(px.to(rt.device)), tok, max_len=max_len)
        out += [tok.decode(o) for o in ids.tolist()]
    return out


@torch.no_grad()
def generate(model, px, tok, max_len=None):
    """Greedy, like Captioner.generate but with an optional shorter length cap."""
    vis = model.encode(px)
    return sample(model, vis, tok, 1, greedy=True, max_len=max_len)


def sample(model, vis, tok, k, greedy=False, temperature=1.0, max_len=None):
    """k captions per image from precomputed visual tokens (no grad). Returns (B*k, L) ids, no bos."""
    B = vis.size(0)
    vis = vis.repeat_interleave(k, dim=0)
    ids = torch.full((B * k, 1), tok.bos, dtype=torch.long, device=vis.device)
    done = torch.zeros(B * k, dtype=torch.bool, device=vis.device)
    L = min(max_len or model.cfg.max_text_len, model.cfg.max_text_len) - 1
    for _ in range(L):
        logits = model.decode(vis, ids)[:, -1].float()
        logits[:, tok.pad] = float("-inf")
        logits[:, tok.bos] = float("-inf")
        if greedy:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, tok.eos), nxt)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        done |= nxt == tok.eos
        if done.all():
            break
    return ids[:, 1:]


@torch.no_grad()
def evaluate(model, val_loader, cider_loader, cider_refs, tok, rt, n_samples=3):
    """Val loss over val_loader; greedy CIDEr-D over cider_loader (if given)."""
    model.eval()
    losses = []
    for px, ids, tgt in val_loader:
        with rt.autocast():
            _, loss = model(normalize_pixels(px.to(rt.device)), ids.to(rt.device), tgt.to(rt.device))
        losses.append(loss.item())
    cider, samples = None, []
    if cider_loader is not None:
        hyps = greedy_captions(model, tok, (px for px, _ in cider_loader), rt)
        cider, _ = cider_d(hyps, cider_refs)
        samples = [(hyps[i], cider_refs[i][0]) for i in range(0, len(hyps), max(1, len(hyps) // n_samples))][:n_samples]
    model.train()
    return sum(losses) / max(len(losses), 1), cider, samples


def scst_loss(model, px, idx, refs_scorer, tok, args):
    """Self-critical sequence training: reward = CIDEr-D(sample) - baseline.

    Baseline is the greedy caption's CIDEr-D (Rennie et al. 2017), or with --scst-baseline mean
    the mean reward of the other samples of the same image."""
    model.eval()            # no dropout: samples, baseline and log-probs come from the same model
    vis = model.encode(px)                                            # with grad (end to end)
    B, K = vis.size(0), args.scst_samples
    with torch.no_grad():
        smp = sample(model, vis.detach(), tok, K, temperature=args.scst_temperature, max_len=args.scst_max_len)
        greedy = sample(model, vis.detach(), tok, 1, greedy=True, max_len=args.scst_max_len) \
            if args.scst_baseline == "greedy" else None
    hyps = [tok.decode(s) for s in smp.tolist()]
    items = [int(i) for i in idx.tolist()]
    r = torch.tensor([refs_scorer.score_one(h, items[j // K]) for j, h in enumerate(hyps)], device=px.device).view(B, K)
    if greedy is not None:
        g = [tok.decode(s) for s in greedy.tolist()]
        base = torch.tensor([refs_scorer.score_one(h, items[j]) for j, h in enumerate(g)], device=px.device)[:, None]
    else:
        base = (r.sum(1, keepdim=True) - r) / (K - 1)
    adv = (r - base).view(-1)

    # teacher-force the samples (with grad) to get their log-probs; mask after the first eos
    ids_in = torch.cat([torch.full((B * K, 1), tok.bos, dtype=torch.long, device=px.device), smp[:, :-1]], 1)
    logits = model.decode(vis.repeat_interleave(K, dim=0), ids_in).float()
    logp = F.log_softmax(logits, -1).gather(-1, smp[..., None]).squeeze(-1)
    is_eos = (smp == tok.eos).long()
    mask = (torch.cumsum(is_eos, 1) - is_eos) == 0                    # up to and including first eos
    loss = -(adv[:, None] * logp * mask).sum() / mask.sum().clamp(min=1)
    return loss, r.mean().item(), base.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="jxie/flickr8k", help="'shapes' or a Hugging Face dataset id")
    ap.add_argument("--cache", default=None, help="Karpathy image cache from `python -m vlm.cache` (v2.0)")
    ap.add_argument("--sources", nargs="+", default=["coco"], help="with --cache: caption training sources")
    ap.add_argument("--preset", default="tiny", choices=["nano", "tiny", "small", "v2", "v2-vit10m"])
    ap.add_argument("--encoder", default="scratch", choices=["scratch", "dinov2-small", "vit-tiny-distilled"],
                    help="dinov2-small = frozen DINOv2 (v1.0); vit-tiny-distilled = our ViT from distill.py, fine-tuned")
    ap.add_argument("--encoder-init", default=None, help="encoder.pt from distill.py (for vit-tiny-distilled)")
    ap.add_argument("--init-from", default=None, help="start from this run's ckpt.pt + tokenizer (SCST)")
    ap.add_argument("--tokenizer", default="word", choices=["word", "bpe"])
    ap.add_argument("--vocab-size", type=int, default=4096, help="BPE vocab size")
    ap.add_argument("--max-vocab", type=int, default=8000, help="word vocab size")
    ap.add_argument("--text-overlay-p", type=float, default=0.0, help="chance of a synthetic subtitle per image")
    ap.add_argument("--image-size", type=int, default=None, help="override preset image size")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--epochs", type=float, default=0, help="if > 0, set --steps from the train set size")
    ap.add_argument("--batch-size", type=int, default=64, help="global batch (split across GPUs)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--enc-lr-mult", type=float, default=1.0, help="encoder lr = lr * this")
    ap.add_argument("--freeze-encoder-steps", type=int, default=0, help="encoder lr 0 for the first N steps")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--cider-images", type=int, default=1000, help="val images for greedy CIDEr at each eval")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="use only N training examples")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="mixed precision: fp16 + GradScaler on CUDA, bf16 on MPS")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    ap.add_argument("--time-limit-min", type=float, default=0, help="save last.pt and exit after N minutes")
    ap.add_argument("--save-every-min", type=float, default=15)
    # SCST
    ap.add_argument("--scst", action="store_true", help="self-critical CIDEr-D fine-tuning (needs --cache, --init-from)")
    ap.add_argument("--scst-samples", type=int, default=5)
    ap.add_argument("--scst-baseline", default="greedy", choices=["greedy", "mean"])
    ap.add_argument("--scst-temperature", type=float, default=1.0)
    ap.add_argument("--scst-max-len", type=int, default=24)
    args = ap.parse_args()

    rt = Runtime(args.device, amp=args.amp)
    torch.manual_seed(args.seed + rt.rank)
    random.seed(args.seed + rt.rank)
    out = Path(args.out)
    if rt.main:
        out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        rt.print(f"{out} already finished (DONE marker); nothing to do")
        return
    resume_path = out / "last.pt"
    resuming = args.resume and resume_path.exists()

    overrides = {"image_size": args.image_size} if args.image_size else {}
    if args.encoder == "dinov2-small":
        overrides["encoder"] = args.encoder
    init = None
    if args.init_from:
        init_dir = Path(args.init_from)
        init = torch.load(init_dir / "ckpt.pt" if init_dir.is_dir() else init_dir, map_location="cpu", weights_only=True)
        init_dir = init_dir if init_dir.is_dir() else init_dir.parent

    if init is not None:
        assert args.cache, "--init-from / --scst need --cache"
        tok, cfg = load_tokenizer(init_dir / "tokenizer.json"), ModelConfig(**init["config"])
        train_ds, val_ds = cache_datasets(args, tok, cfg)
    elif resuming:
        tok, cfg = load_tokenizer(out / "tokenizer.json"), ModelConfig(**json.loads((out / "config.json").read_text()))
        if args.cache:
            train_ds, val_ds = cache_datasets(args, tok, cfg)
        else:
            _, _, train_ds, val_ds = build_data(args, overrides, rt)
            set_tok(train_ds, tok)
            set_tok(val_ds, tok)
    else:
        assert not args.scst, "--scst needs --init-from <caption run>"
        tok, cfg, train_ds, val_ds = build_data(args, overrides, rt)

    if rt.main and not resuming:
        tok.save(out / "tokenizer.json")
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    rt.barrier()

    model = Captioner(cfg, load_pretrained=cfg.encoder == "dinov2-small")
    if init is not None:
        model.load_state_dict(init["model"])
        rt.print(f"initialized from {args.init_from} (step {init.get('step')}, val CIDEr {init.get('val_cider')})")
    elif args.encoder == "vit-tiny-distilled" and not resuming:
        assert args.encoder_init, "--encoder vit-tiny-distilled needs --encoder-init <distill out>/encoder.pt"
        enc = torch.load(args.encoder_init, map_location="cpu", weights_only=True)
        ec = enc["config"]
        for k in ("enc_dim", "enc_depth", "enc_heads", "patch_size", "image_size"):
            assert ec[k] == getattr(cfg, k), f"encoder-init {k}={ec[k]} but model {k}={getattr(cfg, k)}"
        model.encoder.load_state_dict(enc["encoder"])
        rt.print(f"encoder initialized from {args.encoder_init} (distill step {enc.get('step')})")
    model.to(rt.device)
    rt.print(f"device={rt.device} world={rt.world} amp={rt.dtype} encoder={cfg.encoder} "
             f"params={model.num_params() / 1e6:.2f}M (trainable {model.num_params(True) / 1e6:.2f}M) "
             f"vocab={len(tok)} ({type(tok).__name__}) visual_tokens/frame={model.encoder.tokens_per_frame}")

    groups = param_groups(model, args)
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))

    per_rank = args.batch_size // rt.world
    sampler = DistributedSampler(train_ds, rt.world, rt.rank, seed=args.seed) if rt.ddp else None
    loader_kw = dict(num_workers=args.workers, persistent_workers=args.workers > 0,
                     pin_memory=rt.device.type == "cuda", worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, batch_size=per_rank, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(Subset(val_ds, even_subset(val_ds, 20 * per_rank)), batch_size=per_rank,
                            shuffle=False, num_workers=args.workers)
    cider_loader, cider_refs = None, None
    if hasattr(val_ds, "references") and args.cider_images:
        c_idx = even_subset(val_ds, args.cider_images)
        if args.cache:
            cider_loader = DataLoader(Subset(CacheImageDataset(val_ds.imgs, "val", cfg, False), c_idx),
                                      batch_size=per_rank, num_workers=args.workers)
        else:
            cider_loader = DataLoader(Subset(val_ds, c_idx), batch_size=per_rank, num_workers=args.workers,
                                      collate_fn=pixels_only)
        cider_refs = [val_ds.references(i) for i in c_idx]

    if args.epochs:
        args.steps = max(1, int(args.epochs * len(train_ds) / args.batch_size))
    total = args.steps
    scorer = None
    if args.scst:
        t0 = time.time()
        scorer = CiderD([train_ds.references(i) for i in range(len(train_ds))])
        rt.print(f"scst: CIDEr-D document frequencies from {len(train_ds)} train images ({time.time() - t0:.0f}s)")

    start, best, epoch = 0, None, 0
    if resuming:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        assert ck["config"] == cfg.to_dict(), "resume: config differs from the original run"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck:
            rt.scaler.load_state_dict(ck["scaler"])
        start, best, epoch = ck["step"], ck["best"], ck.get("epoch", 0)
        total = ck.get("total", total)
        rt.print(f"resumed from step {start}/{total} (best {best})")
        del ck
    if init is not None and not resuming and use_cider_possible(args) and init.get("val_cider") is not None:
        best = init["val_cider"]   # SCST must beat the model it starts from to save a ckpt.pt
        rt.print(f"best so far: the init model's val CIDEr-D {best:.3f}")
    dmodel = model if args.scst else rt.wrap(model)

    # "best" = highest val CIDEr when we can compute it, else lowest val loss
    use_cider = cider_loader is not None
    better = (lambda new, old: old is None or new > old) if use_cider else (lambda new, old: old is None or new < old)

    def save_last(step, ep):
        if rt.main:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": rt.scaler.state_dict(),
                         "config": cfg.to_dict(), "step": step, "epoch": ep, "best": best, "total": total},
                        out / "last.pt")

    def run_eval(step, ep):
        nonlocal best
        if rt.main:
            val_loss, cider, samples = evaluate(model, val_loader, cider_loader, cider_refs, tok, rt)
            metric = cider if use_cider else val_loss
            rt.print(f"--- eval step {step}: val_loss {val_loss:.3f}" + (f"  val CIDEr-D {cider:.3f}" if use_cider else ""))
            for pred, ref in samples:
                rt.print(f"    pred: {pred}\n    ref:  {ref}")
            if better(metric, best):
                best = metric
                atomic_save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step,
                             "val_loss": val_loss, "val_cider": cider}, out / "ckpt.pt")
                rt.print(f"--- new best, saved {out / 'ckpt.pt'}")
            else:
                rt.print(f"--- no improvement (best {best:.3f}); keeping previous checkpoint")
        best_t = torch.tensor([best if best is not None else float("nan")], device=rt.device)
        if rt.ddp:
            torch.distributed.broadcast(best_t, 0)
            best = best_t.item()
        save_last(step, ep)

    clock = Clock(args.time_limit_min, args.save_every_min)
    it = infinite(train_loader, sampler, epoch)
    model.train()
    t0, seen = time.time(), 0
    step = start
    while step < total:
        lr = lr_at(step, args, total)
        for g in opt.param_groups:
            frozen = g["is_enc"] and step < args.freeze_encoder_steps
            g["lr"] = 0.0 if frozen else lr * g["lr_mult"]
        ep, batch = next(it)
        if args.scst:
            px, idx = batch
            px = normalize_pixels(px.to(rt.device, non_blocking=True))
            with rt.autocast():   # model, not the DDP wrapper: rt.step all-reduces the grads itself
                loss, reward, base = scst_loss(model, px, idx, scorer, tok, args)
        else:
            px, ids, tgt = (x.to(rt.device, non_blocking=True) for x in batch)
            with rt.autocast():
                _, loss = dmodel(normalize_pixels(px), ids, tgt)
        rt.step(loss, opt, model.parameters(), sync_grads=args.scst)
        step += 1
        seen += px.size(0) * rt.world

        if step % args.log_every == 0 or step == start + 1:
            extra = f"  reward {reward:.3f} (baseline {base:.3f})" if args.scst else ""
            rt.print(f"step {step:6d}/{total}  ep {ep}  loss {loss.item():.3f}{extra}  lr {lr:.2e}  "
                     f"{seen / (time.time() - t0):.0f} img/s  {clock.elapsed_min():.0f} min")
            t0, seen = time.time(), 0

        if step % args.eval_every == 0 or step == total:
            run_eval(step, ep)
        elif rt.any_flag(clock.save_due()):
            save_last(step, ep)
        if step < total and rt.any_flag(clock.stop()):
            save_last(step, ep)
            rt.print(f"time limit reached at step {step}/{total}; saved {out / 'last.pt'} (rerun with --resume)")
            rt.close()
            return
    if rt.main:
        (out / "DONE").write_text(json.dumps({"steps": total, "best": best}))
        rt.print(f"finished: best {'val CIDEr-D' if use_cider else 'val_loss'} {best:.3f}, model in {out / 'ckpt.pt'}")
    rt.close()


def cache_datasets(args, tok, cfg):
    """(train, val) from the Karpathy cache. SCST trains on per-image items with all references."""
    imgs = ShardImages(args.cache)
    srcs = tuple(args.sources)
    if args.scst:
        train_ds = CacheImageDataset(imgs, "train", cfg, True, args.text_overlay_p, srcs)
    else:
        train_ds = CacheCaptionDataset(imgs, "train", tok, cfg, True, args.text_overlay_p, srcs)
    return train_ds, CacheCaptionDataset(imgs, "val", tok, cfg, False, 0.0, ("coco",))


if __name__ == "__main__":
    main()
