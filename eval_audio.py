"""Evaluate the tiny-vision audio model.

  python eval_audio.py --ckpt runs/audio/model.pt --librispeech /kaggle/input/librispeech \
                       --fsd50k /kaggle/input/fsd50k [--common-voice /kaggle/input/common-voice] --out eval_audio.json

Reports WER (greedy CTC, whole utterances, normalized lowercase text) on LibriSpeech test-clean and
test-other [+ Common Voice v1 cv-valid-test], and macro mAP on the FSD50K eval set (all clips, and
the CC0/CC BY subset), plus the parameter count and the CPU time to listen to N minutes of audio.
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from train_audio import (durations, eval_map, eval_wer, find_common_voice, find_fsd50k, find_librispeech)
from vlm.audio import CTCTokenizer, Listener, load_audio, normalize_text
from vlm.audio_model import SAMPLE_RATE, load_audio_model


def cpu_speed(ckpt, wavs, minutes):
    """Wall time for listen() (transcribe + tag, one pass) on `minutes` of real speech, on CPU."""
    pool = np.concatenate(wavs)
    n = int(minutes * 60 * SAMPLE_RATE)
    audio = np.tile(pool, int(np.ceil(n / len(pool))))[:n]
    lis = Listener(ckpt, device="cpu")
    lis.listen(audio[:SAMPLE_RATE * 30])  # warm-up
    t = time.time()
    words, tags = lis.listen(audio)
    return time.time() - t, len(words), len(tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--librispeech", required=True)
    ap.add_argument("--fsd50k", required=True)
    ap.add_argument("--common-voice", default=None)
    ap.add_argument("--limit", type=int, default=None, help="evaluate only N items per set (quick check)")
    ap.add_argument("--cpu-minutes", type=float, default=15.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="eval_audio.json")
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "auto" else
                          "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model, extras = load_audio_model(args.ckpt, device)
    tok = CTCTokenizer.from_str(extras["tokenizer"])
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if device.type == "cuda" else \
        (lambda: torch.autocast("cpu", enabled=False))
    res = {"ckpt": args.ckpt, "step": extras["step"], "params": model.num_params(),
           "params_M": round(model.num_params() / 1e6, 2)}
    rng = random.Random(0)

    def sub(items):
        return rng.sample(items, args.limit) if args.limit and len(items) > args.limit else items

    ls = find_librispeech(args.librispeech)
    speech_wavs = None
    for split in ("test-clean", "test-other"):
        items = sub(ls.get(split, []))
        if not items:
            continue
        ds = durations([p for p, _ in items])
        items = [[p, d, normalize_text(t)] for (p, t), d in zip(items, ds) if d > 0]
        res[f"wer_{split}"], ex = eval_wer(model, items, tok, device, amp)
        print(f"{split}: WER {100 * res[f'wer_{split}']:.2f}% ({len(items)} utts)  e.g. {ex[0]}", flush=True)
        if split == "test-clean":
            speech_wavs = [load_audio(p) for p, _, _ in items[:200]]

    if args.common_voice:
        cv = sub(find_common_voice(args.common_voice, "cv-valid-test.csv"))
        ds = durations([p for p, _ in cv])
        items = [[p, d, normalize_text(t)] for (p, t), d in zip(cv, ds) if d > 0 and normalize_text(t)]
        res["wer_cv_valid_test"], _ = eval_wer(model, items, tok, device, amp)
        print(f"cv-valid-test: WER {100 * res['wer_cv_valid_test']:.2f}%", flush=True)

    classes, _, ev, _, _, _ = find_fsd50k(args.fsd50k)
    assert classes == extras["classes"], "FSD50K vocabulary differs from the checkpoint's"
    items = sub(ev.get("eval", []))
    ds = durations([it[0] for it in items])
    clips = [[p, d, labels, ok] for (p, labels, _, ok, _), d in zip(items, ds) if d > 0]
    res["map_fsd50k_eval"] = eval_map(model, clips, len(classes), device, amp)
    open_clips = [c for c in clips if c[3]]
    res["map_fsd50k_eval_open_licenses"] = eval_map(model, open_clips, len(classes), device, amp)
    res["fsd50k_eval_clips"] = [len(clips), len(open_clips)]
    print(f"FSD50K eval mAP {res['map_fsd50k_eval']:.3f} (CC0/BY subset {res['map_fsd50k_eval_open_licenses']:.3f})")

    if args.cpu_minutes and speech_wavs:
        sec, nw, nt = cpu_speed(args.ckpt, speech_wavs, args.cpu_minutes)
        res.update(cpu_seconds=round(sec, 2), cpu_audio_minutes=args.cpu_minutes, cpu_threads=torch.get_num_threads())
        print(f"CPU: {args.cpu_minutes:g} min of audio → {sec:.1f}s ({nw} words, {nt} tag windows, "
              f"{torch.get_num_threads()} threads)")

    gates = {"wer_test_clean<=0.10": res.get("wer_test-clean", 1) <= 0.10,
             "wer_test_other<=0.20": res.get("wer_test-other", 1) <= 0.20,
             "map>=0.40": res["map_fsd50k_eval"] >= 0.40,
             "cpu_15min<=60s": res.get("cpu_seconds", 1e9) * 15 / max(args.cpu_minutes, 1e-9) <= 60}
    res["gates"] = gates
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(gates), "→", args.out)


if __name__ == "__main__":
    main()
