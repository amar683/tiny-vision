"""tiny-vision v2.0 vision training, end to end, resumable across Kaggle sessions.

  python kaggle/pipeline.py                     # on Kaggle: everything, from /kaggle/input to /kaggle/working/tv2
  python kaggle/pipeline.py --dry-run ...       # same stages, a few steps each (local check)

Stages (each skipped when its DONE marker exists, resumed from last.pt when half done):
  prep      Karpathy COCO + Flickr30k -> resized JPEG shards            (CPU, ~15 min)
  features  DINOv2-small teacher features, 2 views, int8 shards       (GPU, ~15 min)
  distill   ViT-Tiny student <- teacher features                        (GPU, longest)
  caption   ViT-Tiny + BPE decoder, cross-entropy, subtitle overlays   (GPU)
  scst      self-critical CIDEr-D fine-tuning                           (GPU)
  eval      Karpathy COCO test, greedy, clean + overlay (v2, and v1.0 for comparison)
  final     tv2/final/{ckpt.pt, tokenizer.json, config.json} = the v2 model

Resuming: attach the previous run's output as an input. Its tv2/ folder is found under
--input and copied into --work (only the parts still needed), then the stages continue.
Every stage gets a time limit so the whole session ends before Kaggle's 12 h cut-off.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
T0 = time.time()

STAGES = ["prep", "features", "distill", "caption", "scst", "eval", "final"]


def log(msg):
    print(f"[pipeline {(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def remaining_min(a):
    return a.hours * 60 - (time.time() - T0) / 60


def done(path):
    return (Path(path) / "DONE").exists()


def find_previous(roots, work):
    """Previous tv2/ output folders under the input roots, newest progress first."""
    found = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in root.glob("**/tv2/progress.json"):
            if Path(p).parent.resolve() == Path(work).resolve():
                continue
            try:
                found.append((json.loads(p.read_text()).get("updated", 0), p.parent))
            except Exception:
                pass
    return [p for _, p in sorted(found, key=lambda x: -x[0])]


def copy(src, dst):
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def restore(a, work):
    prevs = find_previous(a.input, work)
    if not prevs:
        log("no previous output attached; starting fresh")
        return
    prev = prevs[0]
    log(f"restoring from previous output {prev}")
    distill_needed = not done(prev / "runs" / "distill") and not done(work / "runs" / "distill")
    caption_needed = not done(prev / "runs" / "scst") or not done(prev / "eval")
    t = time.time()
    # image cache: needed by every training stage and by eval
    if done(prev / "cache") and not done(work / "cache") and caption_needed:
        for item in ["index.json", "images", "DONE"]:
            copy(prev / "cache" / item, work / "cache" / item)
    # teacher features: only while distillation is unfinished
    if distill_needed and done(prev / "cache" / "feats") and not done(work / "cache" / "feats"):
        copy(prev / "cache" / "feats", work / "cache" / "feats")
    for d in ["runs", "eval", "final", "progress.json", "results.json"]:
        if (prev / d).exists():
            copy(prev / d, work / d)
    log(f"restored in {time.time() - t:.0f}s")


def run(a, stage, cmd, ddp=False):
    """Run one stage as a subprocess (torchrun on >1 GPU), streaming its output."""
    if ddp and a.gpus > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.gpus}"] + cmd[1:]
    log(f"{stage}: {' '.join(str(c) for c in cmd)}")
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=REPO)
    log(f"{stage}: exit {r.returncode} after {(time.time() - t) / 60:.1f} min")
    if r.returncode != 0:
        sys.exit(f"stage {stage} failed (exit {r.returncode}); see the log above")


def limit(a, stage):
    """Minutes this stage may use: what is left of the session minus a safety margin."""
    m = remaining_min(a) - a.margin_min
    if stage in a.stage_limit:
        m = min(m, a.stage_limit[stage])
    return max(m, 0.01)


def write_progress(work, stage):
    p = work / "progress.json"
    prog = json.loads(p.read_text()) if p.exists() else {"stages": {}}
    prog["stages"][stage] = time.strftime("%Y-%m-%d %H:%M:%S")
    prog["updated"] = time.time()
    p.write_text(json.dumps(prog, indent=2))


def stop_for_now(stage, work):
    write_progress(work, f"{stage} (paused)")
    log(f"{stage}: paused by the time limit; its progress is saved in {work}.")
    log("NEXT: let this version finish saving, then attach its output and Save & Run All again (kaggle/VISION.md).")
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", default=["/kaggle/input"], help="where datasets / previous output are")
    ap.add_argument("--work", default="/kaggle/working/tv2")
    ap.add_argument("--hours", type=float, default=11.0, help="session budget from start (Kaggle kills at 12 h)")
    ap.add_argument("--margin-min", type=float, default=20, help="minutes kept free for saving output")
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible CUDA GPUs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--arch", default="vit-tiny", choices=["vit-tiny", "vit-10m"])
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--distill-epochs", type=int, default=40)
    ap.add_argument("--caption-epochs", type=float, default=20)
    ap.add_argument("--scst-epochs", type=float, default=8)
    ap.add_argument("--caption-sources", nargs="+", default=["coco"], help="add flickr30k to mix it in")
    ap.add_argument("--skip-v1-eval", action="store_true", help="don't evaluate v1.0 for comparison")
    ap.add_argument("--v1", default="amartomar683/tiny-vision", help="v1.0 model for the comparison eval")
    ap.add_argument("--stop-after", default=None, choices=STAGES, help="stop after this stage")
    ap.add_argument("--stage-limit", nargs="*", default=[], help="testing: STAGE=MINUTES caps, e.g. distill=0.1")
    ap.add_argument("--dry-run", action="store_true", help="a few steps per stage, tiny batches (local check)")
    a = ap.parse_args()
    a.stage_limit = {k: float(v) for k, v in (s.split("=") for s in a.stage_limit)}

    import torch
    if a.gpus is None:
        a.gpus = torch.cuda.device_count() if a.device in ("auto", "cuda") else 0
    a.workers = a.workers if a.workers is not None else max(1, (os.cpu_count() or 2) // max(1, a.gpus))
    amp = [] if a.device == "cpu" else ["--amp"]
    py = sys.executable
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log(f"repo {REPO}, work {work}, gpus {a.gpus}, workers/gpu {a.workers}, budget {a.hours} h, dry_run {a.dry_run}")
    if a.gpus:
        for i in range(a.gpus):
            log(f"  cuda:{i} {torch.cuda.get_device_name(i)}")

    restore(a, work)
    cache, feats = work / "cache", work / "cache" / "feats"
    runs = work / "runs"
    dev = ["--device", a.device]
    W = ["--workers", str(a.workers)]
    D = a.dry_run

    def finished(stage):
        write_progress(work, stage)
        if a.stop_after == stage:
            log(f"stopping after {stage} (--stop-after)")
            sys.exit(0)

    # ---- prep
    if not done(cache):
        run(a, "prep", [py, "-m", "vlm.cache", "prep", "--input", *a.input, "--out", cache,
                        "--workers", str(os.cpu_count() or 2)])
    finished("prep")

    # ---- features (teacher)
    if not done(runs / "distill") and not done(feats):
        run(a, "features", [py, "distill.py", "features", "--cache", cache, "--feats", feats, "--views", a.views,
                            "--batch-size", 16 if D else 256, *W, *dev], ddp=True)
    finished("features")

    # ---- distill
    d_out = runs / "distill"
    if not done(d_out):
        steps = ["--steps", "6", "--batch-size", "8", "--log-every", "2", "--eval-every", "3", "--val-images", "8"] if D \
            else ["--epochs", a.distill_epochs, "--batch-size", "256"]
        run(a, "distill", [py, "distill.py", "train", "--cache", cache, "--feats", feats, "--out", d_out,
                           "--arch", a.arch, *steps, *W, *dev, "--resume", "--save-every-min", "0.05" if D else "15",
                           "--time-limit-min", f"{limit(a, 'distill'):.2f}"], ddp=True)
        if not done(d_out):
            stop_for_now("distill", work)
    finished("distill")
    if feats.exists() and not D:
        shutil.rmtree(feats)   # 7-8 GB no longer needed; keeps the output under Kaggle's 20 GB
        log("removed teacher features (distillation is done)")

    # ---- caption (cross-entropy)
    c_out = runs / "caption"
    preset = "v2" if a.arch == "vit-tiny" else "v2-vit10m"
    if not done(c_out):
        sched = ["--steps", "8", "--batch-size", "8", "--warmup", "2", "--eval-every", "4", "--cider-images", "8",
                 "--log-every", "2", "--freeze-encoder-steps", "2", "--vocab-size", "400"] if D else \
            ["--epochs", a.caption_epochs, "--batch-size", "128", "--lr", "5e-4", "--min-lr", "2e-5", "--warmup", "1000",
             "--freeze-encoder-steps", "1000", "--eval-every", "2000", "--cider-images", "1000", "--log-every", "100"]
        run(a, "caption", [py, "train.py", "--cache", cache, "--sources", *a.caption_sources, "--preset", preset,
                           "--encoder", "vit-tiny-distilled", "--encoder-init", d_out / "encoder.pt",
                           "--tokenizer", "bpe", "--text-overlay-p", "0.3", "--enc-lr-mult", "0.5",
                           *sched, *W, *dev, *amp, "--out", c_out, "--resume",
                           "--save-every-min", "0.05" if D else "15",
                           "--time-limit-min", f"{limit(a, 'caption'):.2f}"], ddp=True)
        if not done(c_out):
            stop_for_now("caption", work)
    finished("caption")

    # ---- SCST
    s_out = runs / "scst"
    if not done(s_out):
        sched = ["--steps", "4", "--batch-size", "4", "--warmup", "1", "--eval-every", "2", "--cider-images", "8",
                 "--log-every", "1", "--scst-samples", "3"] if D else \
            ["--epochs", a.scst_epochs, "--batch-size", "64", "--lr", "3e-5", "--min-lr", "3e-6", "--warmup", "200",
             "--eval-every", "500", "--cider-images", "1000", "--log-every", "50"]
        run(a, "scst", [py, "train.py", "--cache", cache, "--sources", *a.caption_sources, "--scst",
                        "--init-from", c_out, "--text-overlay-p", "0.3", "--enc-lr-mult", "0.5",
                        *sched, *W, *dev, *amp, "--out", s_out, "--resume",
                        "--save-every-min", "0.05" if D else "15",
                        "--time-limit-min", f"{limit(a, 'scst'):.2f}"], ddp=True)
        if not done(s_out):
            stop_for_now("scst", work)
    finished("scst")

    # ---- final model folder (ckpt.pt + tokenizer.json + config.json)
    final = work / "final"
    import torch as _t

    def val_cider(run_dir):
        p = run_dir / "ckpt.pt"
        return _t.load(p, map_location="cpu", weights_only=True).get("val_cider") or -1 if p.exists() else -2
    best_run = s_out if val_cider(s_out) > val_cider(c_out) else c_out
    final.mkdir(exist_ok=True)
    for f in ["ckpt.pt", "tokenizer.json"]:
        shutil.copy2(best_run / f, final / f)
    ck = _t.load(final / "ckpt.pt", map_location="cpu", weights_only=True)
    (final / "config.json").write_text(json.dumps(ck["config"], indent=2))
    n_params = sum(v.numel() for k, v in ck["model"].items() if k != "head.weight")
    log(f"final model from {best_run.name}: {n_params / 1e6:.2f}M params, val CIDEr-D {ck.get('val_cider')}")

    # ---- eval: Karpathy COCO test, greedy, clean + overlay
    ev = work / "eval"
    ev.mkdir(exist_ok=True)
    lim = ["--limit", "8"] if D else []
    edev = ["--device", "cpu" if a.device == "cpu" else "auto"]
    models = [("v2", final)] + ([] if a.skip_v1_eval or D else [("v1.0", a.v1)])
    for name, run_dir in models:
        for ov in (False, True):
            out = ev / f"{name}_{'overlay' if ov else 'clean'}.json"
            if out.exists():
                continue
            cmd = [py, "eval.py", "--run", run_dir, "--cache", cache, "--split", "test", "--batch-size", "100",
                   *edev, *lim, "--out", out] + (["--overlay"] if ov else [])
            try:
                run(a, f"eval {name} {'overlay' if ov else 'clean'}", cmd)
            except SystemExit as e:
                if name == "v2":
                    raise
                log(f"v1.0 comparison eval failed ({e}); skipping it")
    results = {"params_M": round(n_params / 1e6, 2)}
    for f in sorted(ev.glob("*.json")):
        r = json.loads(f.read_text())
        results[f.stem] = {"CIDEr": round(r["CIDEr"], 4), "BLEU-4": round(r["BLEU-4"], 4), "images": r["images"]}
    (work / "results.json").write_text(json.dumps(results, indent=2))
    (ev / "DONE").write_text("ok")
    finished("eval")
    log("results (Karpathy COCO test, greedy, our CIDEr-D):")
    for k, v in results.items():
        log(f"  {k}: {v}")
    gate = results.get("v2_clean", {}).get("CIDEr")
    if gate is not None and not D:
        log(f"ship gate (clean CIDEr >= 1.145): {'PASS' if gate >= 1.145 else 'NOT MET'} ({gate:.3f})")
    finished("final")
    log("all stages done. Download tv2/final/ (and results.json) from the notebook output.")


if __name__ == "__main__":
    main()
