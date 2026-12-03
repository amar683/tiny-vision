"""Train the tiny-vision audio model: one Conformer, CTC speech head + FSD50K sound head.

Batches alternate between speech (LibriSpeech 960 h [+ Common Voice EN]) and sounds (FSD50K,
CC0/CC BY clips only). Runs on CUDA (fp16 + GradScaler; 2 GPUs via torchrun), MPS (bf16) or CPU.

  # Kaggle, 2x T4 (see kaggle/README.md):
  python train_audio.py --prepare-only --librispeech /kaggle/input/librispeech --fsd50k /kaggle/input/fsd50k \
         --common-voice /kaggle/input/common-voice --out /kaggle/working
  torchrun --standalone --nproc_per_node=2 train_audio.py ... --out /kaggle/working --resume

  # local dry run on a tiny subset
  python train_audio.py --librispeech data/ls --fsd50k data/fsd --steps 6 --out runs/audio-dry

--resume continues from the newest last.pt found in --out or --resume-from (default: any
/kaggle/input/*/last.pt, i.e. a previous session's output attached as an input). The run stops
cleanly before --time-limit-h, saving last.pt, so a 12 h Kaggle session never loses work.
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
import random
import shutil
import time
from datetime import timedelta
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from vlm.audio import CTCTokenizer, ctc_greedy, load_audio, normalize_text, tokens_to_words
from vlm.audio_model import SAMPLE_RATE, AudioConfig, AudioModel

VOICE_LABELS = {"Human_voice", "Speech", "Singing", "Crowd", "Chatter", "Conversation", "Choir"}
OPEN_LICENSES = ("publicdomain/zero", "/licenses/by/")  # CC0, CC BY (any version); NC / Sampling+ dropped


# ================================================================= data discovery
def _walk(root):
    for d, _, files in os.walk(root, followlinks=True):
        for f in files:
            yield os.path.join(d, f)


def _duration(path):
    import av
    try:
        with av.open(path) as c:
            if not c.streams.audio:
                return 0.0
            s = c.streams.audio[0]
            if s.duration is not None and s.time_base is not None:
                return float(s.duration * s.time_base)
            if c.duration:
                return c.duration / 1e6
            return len(load_audio(path)) / SAMPLE_RATE
    except Exception:
        return 0.0


def durations(paths, procs=None):
    with Pool(procs or os.cpu_count()) as pool:
        return pool.map(_duration, paths, chunksize=256)


def find_librispeech(root):
    """→ {split_name: [(path, text)]} for every */<split>/<spk>/<chap>/*.trans.txt under root."""
    splits = {}
    for p in _walk(root):
        if not p.endswith(".trans.txt"):
            continue
        parts = Path(p).parts
        split = next((x for x in reversed(parts) if x.startswith(("train-", "dev-", "test-"))), None)
        if split is None:
            continue
        d = os.path.dirname(p)
        with open(p) as f:
            for line in f:
                uid, _, text = line.strip().partition(" ")
                if uid:
                    splits.setdefault(split, []).append((os.path.join(d, uid + ".flac"), text))
    return splits


def find_common_voice(root, name="cv-valid-train.csv"):
    """Mozilla Common Voice v1 English (Kaggle mozillaorg/common-voice) → [(path, text)]."""
    csvs = [p for p in _walk(root) if os.path.basename(p) == name]
    if not csvs:
        return []
    base = os.path.dirname(csvs[0])
    with open(csvs[0], newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    fn0 = rows[0]["filename"]
    sub = os.path.dirname(fn0)
    prefix = next((c for c in (base, os.path.join(base, sub)) if os.path.exists(os.path.join(c, fn0))), base)
    out = []
    for r in rows:
        text = r.get("text") or ""
        if any(ch.isdigit() for ch in text):  # "3" read as "three": unrecoverable without a normalizer
            continue
        out.append((os.path.join(prefix, r["filename"]), text))
    return out


def find_fsd50k(root):
    files = {}
    audio_dirs = {}
    for p in _walk(root):
        b = os.path.basename(p)
        if b in ("vocabulary.csv", "dev.csv", "eval.csv", "dev_clips_info_FSD50K.json", "eval_clips_info_FSD50K.json"):
            files[b] = p
        elif b.endswith(".wav"):
            d = os.path.basename(os.path.dirname(p))
            audio_dirs.setdefault(d, os.path.dirname(p))
    missing = {"vocabulary.csv", "dev.csv", "eval.csv"} - set(files)
    assert not missing, f"FSD50K: missing {missing} under {root}"

    def pick(kind):
        for name in (f"FSD50K.{kind}_audio_16k", f"FSD50K.{kind}_audio"):
            if name in audio_dirs:
                return audio_dirs[name]
        raise AssertionError(f"FSD50K: no {kind} audio folder under {root}")

    with open(files["vocabulary.csv"], newline="") as f:
        vocab = [r for r in csv.reader(f) if r]
    classes = [r[1] for r in sorted(vocab, key=lambda r: int(r[0]))]
    idx = {c: i for i, c in enumerate(classes)}

    def licenses(name):
        if name not in files:
            return None
        info = json.load(open(files[name]))
        return {k: v.get("license", "") for k, v in info.items()}

    def rows(kind):
        lic = licenses(f"{kind}_clips_info_FSD50K.json")
        out, dropped = {}, 0
        with open(files[f"{kind}.csv"], newline="") as f:
            for r in csv.DictReader(f):
                fname = r["fname"]
                ok = lic is None or any(t in lic.get(fname, "") for t in OPEN_LICENSES)
                labels = r["labels"].split(",")
                item = (os.path.join(pick(kind), fname + ".wav"), [idx[l] for l in labels if l in idx],
                        r.get("split", "eval"), ok, any(l in VOICE_LABELS for l in labels))
                out.setdefault(item[2], []).append(item)
                dropped += not ok
        return out, dropped, lic is not None

    dev, dropped, has_lic = rows("dev")
    ev, ev_dropped, _ = rows("eval")
    return classes, dev, ev, dropped, ev_dropped, has_lic


def prepare(args, out):
    """Scan datasets, measure durations, train BPE-256. Writes manifest.json.gz + tokenizer.json."""
    t0 = time.time()
    man = {"speech": [], "dev": {}, "test": {}}
    ls = find_librispeech(args.librispeech)
    print("LibriSpeech splits:", {k: len(v) for k, v in sorted(ls.items())})
    train_items = [it for k, v in ls.items() if k.startswith("train-") for it in v]
    if args.common_voice:
        cv = find_common_voice(args.common_voice)
        print(f"Common Voice EN (cv-valid-train, no digits): {len(cv)} clips")
        train_items += cv
    rng = random.Random(0)
    if args.limit:
        rng.shuffle(train_items)
        train_items = train_items[:args.limit]
    texts = [normalize_text(t) for _, t in train_items]
    print(f"measuring {len(train_items)} durations ...", flush=True)
    durs = durations([p for p, _ in train_items])
    for (p, _), t, d in zip(train_items, texts, durs):
        # need enough 40 ms frames for CTC; drop empty, too long, too fast (misaligned) items
        if t and 0.5 <= d <= args.max_utt_seconds and len(t) / d < 25:
            man["speech"].append([p, round(d, 3), t])
    print(f"speech train: {len(man['speech'])} utts, {sum(d for _, d, _ in man['speech']) / 3600:.0f} h")

    for split in ("dev-clean", "dev-other", "test-clean", "test-other"):
        items = ls.get(split, [])
        if not items:
            continue
        ds = durations([p for p, _ in items])
        key = "dev" if split.startswith("dev") else "test"
        man[key][split] = [[p, round(d, 3), normalize_text(t)] for (p, t), d in zip(items, ds) if d > 0]

    classes, dev, ev, dropped, ev_dropped, has_lic = find_fsd50k(args.fsd50k)
    print(f"FSD50K: {len(classes)} classes; dev license filter {'ON' if has_lic else 'OFF (no clips_info json!)'}: "
          f"dropped {dropped} NC/Sampling+ clips")
    man["classes"] = classes
    for name, items in (("sound_train", dev.get("train", [])), ("sound_val", dev.get("val", [])),
                        ("sound_eval", ev.get("eval", []))):
        keep = [it for it in items if it[3] or name == "sound_eval"]
        if args.limit and name != "sound_eval":
            keep = keep[:args.limit]
        ds = durations([it[0] for it in keep])
        man[name] = [[p, round(d, 3), labels, ok] for (p, labels, _, ok, _), d in zip(keep, ds) if d > 0]
    man["noise"] = [p for p, d, labels, ok in man["sound_train"]
                    if not any(classes[i] in VOICE_LABELS for i in labels)]
    print(f"sound train {len(man['sound_train'])} / val {len(man['sound_val'])} / eval {len(man['sound_eval'])} "
          f"clips; {len(man['noise'])} voice-free noise clips")

    tok = CTCTokenizer.train([t for _, _, t in man["speech"]], vocab_size=args.vocab)
    (out / "tokenizer.json").write_text(tok.to_str())
    with gzip.open(out / "manifest.tmp", "wt") as f:
        json.dump(man, f)
    (out / "manifest.tmp").replace(out / "manifest.json.gz")
    print(f"prepared in {time.time() - t0:.0f}s → {out / 'manifest.json.gz'}, BPE vocab {len(tok)}")


def load_manifest(out):
    with gzip.open(out / "manifest.json.gz", "rt") as f:
        return json.load(f)


# ================================================================= datasets
def _pad(wavs):
    lens = torch.tensor([len(w) for w in wavs])
    x = torch.zeros(len(wavs), int(lens.max()))
    for i, w in enumerate(wavs):
        x[i, :len(w)] = w
    return x, lens


class SpeechSet(Dataset):
    def __init__(self, items, tok, noise=(), noise_p=0.0):
        self.items, self.tok, self.noise, self.noise_p = items, tok, list(noise), noise_p

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, _, text = self.items[i]
        wav = load_audio(path)
        if wav is None or len(wav) == 0:
            wav = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        if self.noise and random.random() < self.noise_p:
            wav = mix_noise(wav, load_audio(random.choice(self.noise)), random.uniform(5, 25))
        return torch.from_numpy(wav), torch.tensor(self.tok.encode(text), dtype=torch.long)

    @staticmethod
    def collate(batch):
        x, lens = _pad([b[0] for b in batch])
        tg = [b[1] for b in batch]
        return x, lens, torch.cat(tg), torch.tensor([len(t) for t in tg])


def mix_noise(wav, noise, snr_db):
    if noise is None or len(noise) < SAMPLE_RATE // 10:
        return wav
    if len(noise) < len(wav):
        noise = np.tile(noise, int(math.ceil(len(wav) / len(noise))))
    s = random.randint(0, len(noise) - len(wav))
    noise = noise[s:s + len(wav)]
    ps, pn = float(np.mean(wav ** 2)) + 1e-10, float(np.mean(noise ** 2)) + 1e-10
    return (wav + noise * math.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


class SoundSet(Dataset):
    def __init__(self, items, n_classes, crop_s=10.0, train=True, max_s=30.0):
        self.items, self.n, self.crop, self.train, self.max_s = items, n_classes, crop_s, train, max_s

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, _, labels, _ = self.items[i]
        wav = load_audio(path, max_seconds=self.max_s)
        if wav is None or len(wav) == 0:
            wav = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        if self.train:
            # random crop length (1–10 s) so the head also learns from short spans, like 2 s tag windows
            n = int(random.uniform(1.0, self.crop) * SAMPLE_RATE)
            if len(wav) > n:
                s = random.randint(0, len(wav) - n)
                wav = wav[s:s + n]
            wav = wav * random.uniform(0.3, 1.0)
        y = torch.zeros(self.n)
        y[labels] = 1.0
        return torch.from_numpy(np.ascontiguousarray(wav)), y

    @staticmethod
    def collate_mix(batch, p=0.5):
        """Mixup-by-addition: overlay another clip of the batch; labels = union (multi-label friendly)."""
        wavs, ys = [b[0] for b in batch], torch.stack([b[1] for b in batch])
        out = []
        for i, w in enumerate(wavs):
            j = random.randrange(len(wavs))
            if j != i and random.random() < p:
                o = wavs[j]
                o = o.repeat(int(math.ceil(len(w) / len(o))))[:len(w)] if len(o) < len(w) else o[:len(w)]
                g = 10 ** (random.uniform(-6, 0) / 20) * (w.pow(2).mean().sqrt() / (o.pow(2).mean().sqrt() + 1e-6))
                w = w + g * o
                ys[i] = torch.maximum(ys[i], ys[j])
            out.append(w)
        x, lens = _pad(out)
        return x, lens, ys

    @staticmethod
    def collate(batch):
        x, lens = _pad([b[0] for b in batch])
        return x, lens, torch.stack([b[1] for b in batch])


def length_batches(durs, budget_s, seed, max_items=512):
    """Bucketed batches: shuffle, sort within chunks by duration, pack to `budget_s` padded seconds."""
    rng = random.Random(seed)
    idx = list(range(len(durs)))
    rng.shuffle(idx)
    batches, chunk = [], 2000
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c:c + chunk], key=lambda i: durs[i])
        cur, longest = [], 0.0
        for i in part:
            longest2 = max(longest, durs[i])
            if cur and (longest2 * (len(cur) + 1) > budget_s or len(cur) >= max_items):
                batches.append(cur)
                cur, longest2 = [], durs[i]
            cur.append(i)
            longest = longest2
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


class Stream:
    """Endless, resumable stream of batches for one task; identical batch order on every rank."""

    def __init__(self, name, ds, make_batches, collate, workers, rank, world, state=None):
        self.name, self.ds, self.make, self.collate = name, ds, make_batches, collate
        self.workers, self.rank, self.world = workers, rank, world
        self.epoch, self.pos = (state["epoch"], state["pos"]) if state else (0, 0)
        self.it = None

    def _start(self):
        b = self.make(self.epoch)
        n = len(b) // self.world * self.world
        mine = b[:n][self.rank::self.world]
        assert mine, f"{self.name}: fewer batches than GPUs"
        if self.pos >= len(mine):
            self.epoch, self.pos = self.epoch + 1, 0
            return self._start()
        self.left = len(mine) - self.pos
        self.it = iter(DataLoader(self.ds, batch_sampler=mine[self.pos:], collate_fn=self.collate,
                                  num_workers=self.workers, pin_memory=torch.cuda.is_available(),
                                  prefetch_factor=4 if self.workers else None,
                                  worker_init_fn=_worker_init, persistent_workers=False))

    def next(self):
        if self.it is None or self.left == 0:
            if self.it is not None:
                self.epoch, self.pos = self.epoch + 1, 0
            self._start()
        self.left -= 1
        self.pos += 1
        return next(self.it)

    def state(self):
        return {"epoch": self.epoch, "pos": self.pos}


def _worker_init(wid):
    torch.set_num_threads(1)
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


# ================================================================= metrics
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(refs, hyps):
    errs = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    return errs / max(1, sum(len(r.split()) for r in refs))


def mean_ap(scores, targets):
    """Macro mAP over classes with ≥1 positive. scores/targets: (N, C) numpy."""
    aps = []
    for c in range(targets.shape[1]):
        y = targets[:, c]
        if y.sum() == 0:
            continue
        order = np.argsort(-scores[:, c], kind="stable")
        y = y[order]
        tp = np.cumsum(y)
        prec = tp / np.arange(1, len(y) + 1)
        aps.append(float((prec * y).sum() / y.sum()))
    return float(np.mean(aps)) if aps else 0.0


@torch.no_grad()
def eval_wer(model, items, tok, device, amp, batch_s=300, workers=2):
    model.eval()
    ds = SpeechSet(items, tok)
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    batches = length_batches([items[i][1] for i in range(len(items))], batch_s, 0)
    hyps = {}
    dl = DataLoader(ds, batch_sampler=batches, collate_fn=SpeechSet.collate, num_workers=workers)
    for bidx, (x, lens, _, _) in zip(batches, dl):
        with amp():
            logits, _, flen = model(x.to(device), lens.to(device))
        am = logits.argmax(-1).cpu()
        for k, i in enumerate(bidx):
            words = tokens_to_words(ctc_greedy(am[k, :int(flen[k])]), tok)
            hyps[i] = " ".join(w for _, _, w in words)
    refs = [items[i][2] for i in order]
    return wer(refs, [hyps[i] for i in order]), [(items[i][2], hyps[i]) for i in order[:3]]


@torch.no_grad()
def eval_map(model, items, n_classes, device, amp, batch=32, workers=2):
    model.eval()
    ds = SoundSet(items, n_classes, train=False)
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    scores = np.zeros((len(items), n_classes), dtype=np.float32)
    targets = np.zeros((len(items), n_classes), dtype=np.float32)
    dl = DataLoader(ds, batch_sampler=batches, collate_fn=SoundSet.collate, num_workers=workers)
    for bidx, (x, lens, y) in zip(batches, dl):
        with amp():
            _, s, _ = model(x.to(device), lens.to(device))
        scores[bidx] = s.float().sigmoid().cpu().numpy()
        targets[bidx] = y.numpy()
    return mean_ap(scores, targets)


# ================================================================= training
def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def find_resume(out, patterns):
    cands = [out / "last.pt"] + [Path(p) for pat in patterns for p in glob.glob(pat)]
    best, best_step = None, -1
    for c in cands:
        if c.exists():
            step = torch.load(c, map_location="cpu", weights_only=True)["step"]
            if step > best_step:
                best, best_step = c, step
    return best


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--librispeech", required=True, help="root containing train-*/dev-*/test-* LibriSpeech folders")
    ap.add_argument("--fsd50k", required=True, help="root containing FSD50K ground_truth/metadata/audio folders")
    ap.add_argument("--common-voice", default=None, help="root of Mozilla Common Voice v1 EN (optional)")
    ap.add_argument("--out", default="runs/audio")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from", nargs="*", default=["/kaggle/input/*/last.pt", "/kaggle/input/*/*/last.pt"])
    ap.add_argument("--steps", type=int, default=120_000, help="total optimizer steps of the whole run (all sessions)")
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--speech-seconds", type=float, default=400, help="padded audio seconds per speech batch per GPU")
    ap.add_argument("--sound-clips", type=int, default=32, help="clips per sound batch per GPU")
    ap.add_argument("--sound-crop", type=float, default=10.0)
    ap.add_argument("--sound-every", type=int, default=5, help="every N-th step is a sound step")
    ap.add_argument("--sound-weight", type=float, default=1.0)
    ap.add_argument("--noise-p", type=float, default=0.2, help="prob. of mixing a voice-free FSD50K clip into speech")
    ap.add_argument("--max-utt-seconds", type=float, default=35.0)
    ap.add_argument("--vocab", type=int, default=257, help="BPE-256 + blank")
    ap.add_argument("--limit", type=int, default=None, help="use only N speech and N sound clips (dry runs)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--dev-utts", type=int, default=300)
    ap.add_argument("--dev-clips", type=int, default=800)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every-min", type=float, default=20)
    ap.add_argument("--time-limit-h", type=float, default=11.25, help="stop + save after this wall time")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="MPS: bf16 autocast (CUDA always uses fp16 + GradScaler)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()

    ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    rank, world, local = 0, 1, 0
    if ddp:
        rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            dist.init_process_group("nccl", timeout=timedelta(hours=2), device_id=torch.device("cuda", local))
        else:  # CPU DDP (gloo): only for testing the multi-process logic locally
            dist.init_process_group("gloo", timeout=timedelta(hours=2))
    main_proc = rank == 0
    log = print if main_proc else (lambda *a, **k: None)

    if args.device == "auto":
        device = torch.device("cuda", local) if torch.cuda.is_available() else \
            torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    else:
        device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- resume source + data manifest
    resume_path = find_resume(out, args.resume_from) if args.resume else None
    if main_proc and not (out / "manifest.json.gz").exists():
        src = resume_path.parent if resume_path else None
        if src and (src / "manifest.json.gz").exists() and src != out:
            shutil.copy(src / "manifest.json.gz", out / "manifest.json.gz")
            log(f"reusing manifest from {src}")
        else:
            prepare(args, out)
    if args.prepare_only:
        return
    if ddp:
        dist.barrier()
    man = load_manifest(out)
    classes = man["classes"]

    ck = None
    if resume_path:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        tok = CTCTokenizer.from_str(ck["tokenizer"])
        assert ck["classes"] == classes, "resume: FSD50K class list differs from the manifest"
        log(f"resuming from {resume_path} (step {ck['step']})")
    else:
        tok_path = out / "tokenizer.json"
        if not tok_path.exists():
            if main_proc:
                tok_path.write_text(CTCTokenizer.train([t for _, _, t in man["speech"]], args.vocab).to_str())
            if ddp:
                dist.barrier()
        tok = CTCTokenizer.from_str(tok_path.read_text())

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    cfg = AudioConfig(**ck["config"]) if ck else AudioConfig(vocab=len(tok), n_classes=len(classes))
    model = AudioModel(cfg).to(device)
    log(f"device={device} world={world} params={model.num_params() / 1e6:.2f}M vocab={len(tok)} classes={len(classes)}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98), eps=1e-8)
    use_fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    step, best = 0, float("inf")
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if use_fp16 and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best", float("inf"))

    def amp():
        if use_fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        if args.amp and device.type == "mps":
            return torch.autocast("mps", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    raw = model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if device.type == "cuda" else None)

    # ---- data streams
    cpus = os.cpu_count() or 2
    sp_workers = args.workers if args.workers is not None else max(1, cpus // world - 1)
    snd_workers = 1 if sp_workers else 0
    speech_items, sound_items = man["speech"], man["sound_train"]
    sp_durs = [d for _, d, _ in speech_items]
    snd_durs = [min(d, args.sound_crop) for _, d, _, _ in sound_items]
    sp_set = SpeechSet(speech_items, tok, man["noise"], args.noise_p)
    snd_set = SoundSet(sound_items, len(classes), args.sound_crop)
    speech = Stream("speech", sp_set, lambda e: length_batches(sp_durs, args.speech_seconds, args.seed * 1000 + e),
                    SpeechSet.collate, sp_workers, rank, world, ck["streams"]["speech"] if ck else None)
    sound = Stream("sound", snd_set,
                   lambda e: length_batches(snd_durs, args.sound_clips * args.sound_crop, args.seed * 1000 + 7 + e,
                                            max_items=args.sound_clips),
                   SoundSet.collate_mix, snd_workers, rank, world, ck["streams"]["sound"] if ck else None)
    del ck

    sp_batches = len(length_batches(sp_durs, args.speech_seconds, 0)) // world
    log(f"speech: {len(speech_items)} utts ({sum(sp_durs) / 3600:.0f} h) ≈ {sp_batches} steps/epoch/GPU; "
        f"sound: {len(sound_items)} clips; total steps {args.steps}, sound every {args.sound_every}")

    dev_rng = random.Random(1)
    dev = {k: dev_rng.sample(v, min(args.dev_utts, len(v))) for k, v in man["dev"].items()}
    val_clips = dev_rng.sample(man["sound_val"], min(args.dev_clips, len(man["sound_val"])))

    def checkpoint(path, full=True):
        obj = {"model": raw.state_dict(), "config": cfg.to_dict(), "tokenizer": tok.to_str(),
               "classes": classes, "step": step}
        if full:
            obj.update(opt=opt.state_dict(), scaler=scaler.state_dict() if use_fp16 else None, best=best,
                       streams={"speech": speech.state(), "sound": sound.state()}, args=vars(args))
        save_atomic(obj, path)

    def evaluate():
        nonlocal best
        t = time.time()
        res = {"step": step}
        for k, items in dev.items():
            res[f"wer_{k}"], ex = eval_wer(raw, items, tok, device, amp)
            for r, h in ex[:2]:
                log(f"    ref: {r}\n    hyp: {h}")
        if val_clips:
            res["map_val"] = eval_map(raw, val_clips, len(classes), device, amp)
        log(f"--- eval {json.dumps(res)} ({time.time() - t:.0f}s)")
        with open(out / "eval_log.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        score = float(np.mean([v for k, v in res.items() if k.startswith("wer_")] or [0]))
        checkpoint(out / "model.pt", full=False)
        if score < best:
            best = score
            checkpoint(out / "best.pt", full=False)
        raw.train()

    # ---- loop
    model.train()
    log_acc = {"speech": [0.0, 0], "sound": [0.0, 0]}
    t_log, audio_s, last_save, steps_this_run = time.time(), 0.0, time.time(), 0
    stop = False
    while step < args.steps and not stop:
        kind = "sound" if args.sound_every and step % args.sound_every == args.sound_every - 1 else "speech"
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        if kind == "speech":
            x, lens, tg, tlens = speech.next()
        else:
            x, lens, y = sound.next()
        n_audio = float(lens.sum()) / SAMPLE_RATE * world
        x, lens = x.to(device, non_blocking=True), lens.to(device, non_blocking=True)
        with amp():
            ctc_logits, snd_logits, flen = model(x, lens, augment=True)
        if kind == "speech":
            lp = ctc_logits.float().log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(lp, tg.to(device), flen, tlens.to(device), blank=0,
                              reduction="mean", zero_infinity=True)
            loss = loss + 0.0 * snd_logits.float().sum()  # keep every param in the graph (DDP)
        else:
            bce = F.binary_cross_entropy_with_logits(snd_logits.float(), y.to(device), reduction="none")
            loss = args.sound_weight * bce.sum(1).mean() + 0.0 * ctc_logits.float().sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        scaler.step(opt)
        scaler.update()
        step += 1
        steps_this_run += 1
        log_acc[kind][0] += loss.detach()  # no .item() here: avoids a GPU sync every step
        log_acc[kind][1] += 1
        audio_s += n_audio

        if step % args.log_every == 0 or step == args.steps:
            dt = time.time() - t_log
            el = time.time() - t_start
            sph = steps_this_run / max(el, 1) * 3600
            rem_h = (args.steps - step) / max(sph, 1e-9)
            mem = f" mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f}G" if device.type == "cuda" else ""
            losses = "  ".join(f"{k} {float(v[0]) / v[1]:.3f}" for k, v in log_acc.items() if v[1])
            log(f"step {step:6d}  {losses}  lr {lr_at(step, args):.2e}  {audio_s / dt:.0f}x realtime  "
                f"{sph:.0f} steps/h  ETA {rem_h:.1f} h (≈{math.ceil(rem_h / args.time_limit_h) if sph else '?'} "
                f"more sessions)  ep {speech.epoch}.{speech.pos}/{sp_batches}{mem}", flush=True)
            log_acc = {"speech": [0.0, 0], "sound": [0.0, 0]}
            t_log, audio_s = time.time(), 0.0

        if step % args.eval_every == 0 or step == args.steps:
            if main_proc:
                evaluate()
            if ddp:
                dist.barrier()

        # synchronized stop/save decisions (all ranks must agree)
        if step % 20 == 0 or step == args.steps:
            flags = torch.tensor([time.time() - t_start > args.time_limit_h * 3600,
                                  time.time() - last_save > args.save_every_min * 60], dtype=torch.float32,
                                 device=device)
            if ddp:
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            stop = bool(flags[0])
            if flags[1] or stop:
                if main_proc:
                    checkpoint(out / "last.pt")
                last_save = time.time()

    if main_proc:
        checkpoint(out / "last.pt")
        if step >= args.steps:
            checkpoint(out / "model.pt", full=False)
        log(f"{'finished' if step >= args.steps else 'time limit reached'} at step {step}/{args.steps}; "
            f"saved {out / 'last.pt'}" + ("" if step >= args.steps else " — run the next session with --resume"))
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
