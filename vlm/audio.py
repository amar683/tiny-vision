"""Listening: load audio with PyAV, transcribe speech and tag sounds with the tiny audio model.

    wav = load_audio("talk.mp4")              # float32 mono 16 kHz numpy array, or None (no audio track)
    words = transcribe(wav)                   # [(start_s, end_s, "word"), ...]
    tags = sound_tags(wav)                    # [(start_s, end_s, [("Music", 0.81), ...]), ...]
    words, tags = listen(wav)                 # both from ONE encoder pass (what scenes should use)

The model is found at `model=` / $TINY_VISION_AUDIO_MODEL / runs/audio/model.pt.
"""
import os
import re
from pathlib import Path

import numpy as np
import torch

from .audio_model import FRAME_SEC, SAMPLE_RATE, load_audio_model

WINDOW_S = 30.0
OVERLAP_S = 5.0
TAG_WINDOW_S = 2.0
TAG_THRESHOLD = 0.3
DROP_TAGS = ("Speech",)
SILENCE_RMS = 1e-4          # ~ -80 dBFS: a window this quiet is skipped (no hallucinated words)


# ---------------------------------------------------------------- audio I/O
def load_audio(path, sr=SAMPLE_RATE, max_seconds=None):
    """Decode the first audio stream of any file PyAV/ffmpeg can read → float32 mono at `sr`.

    Returns None when the file has no audio track.
    """
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks, n, cap = [], 0, int(max_seconds * sr) if max_seconds else None
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                a = out.to_ndarray().reshape(-1)
                chunks.append(a)
                n += a.size
            if cap and n >= cap:
                break
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    wav = np.concatenate(chunks).astype(np.float32, copy=False)
    return wav[:cap] if cap else wav


# ---------------------------------------------------------------- text + tokenizer
_NON_ALPHA = re.compile(r"[^a-z' ]+")


def normalize_text(s):
    """Lowercase, keep letters/apostrophes/spaces. Used for training targets and WER."""
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = _NON_ALPHA.sub(" ", s)
    s = re.sub(r"(^|\s)'+|'+(\s|$)", " ", s)  # quotes, not apostrophes
    return " ".join(s.split())


class CTCTokenizer:
    """BPE-256 over lowercase letters + apostrophe (HF `tokenizers`), CTC blank = id 0."""

    BLANK = "<blank>"
    SPACE = "▁"

    def __init__(self, tok):
        self.tok = tok
        self.id2tok = {i: t for t, i in tok.get_vocab().items()}
        assert self.id2tok[0] == self.BLANK
        self.word_start = torch.tensor([self.id2tok[i].startswith(self.SPACE) for i in range(len(self))])

    @classmethod
    def train(cls, texts, vocab_size=257):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement=cls.SPACE, prepend_scheme="always")
        tok.decoder = decoders.Metaspace(replacement=cls.SPACE, prepend_scheme="always")
        alphabet = list("abcdefghijklmnopqrstuvwxyz'") + [cls.SPACE]
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[cls.BLANK],
                                      initial_alphabet=alphabet, limit_alphabet=len(alphabet),
                                      show_progress=False)
        tok.train_from_iterator(texts, trainer)
        return cls(tok)

    @classmethod
    def from_str(cls, s):
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_str(s))

    def to_str(self):
        return self.tok.to_str()

    def __len__(self):
        return self.tok.get_vocab_size()

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(list(ids)).strip()


# ---------------------------------------------------------------- CTC decoding
def ctc_greedy(frame_ids):
    """frame argmax ids (1D) → [(token_id, first_frame, last_frame)] with blanks/repeats collapsed."""
    ids = frame_ids.tolist()
    out, prev = [], 0
    for t, i in enumerate(ids):
        if i != 0 and i != prev:
            out.append([i, t, t])
        elif i != 0 and i == prev:
            out[-1][2] = t
        prev = i
    return out


def tokens_to_words(tokens, tokenizer, frame_offset=0):
    """[(id, f0, f1)] → [(start_s, end_s, word)] using the ▁ word-start marker."""
    words = []
    for i, f0, f1 in tokens:
        piece = tokenizer.id2tok[i]
        if piece.startswith(CTCTokenizer.SPACE) or not words:
            text = piece.lstrip(CTCTokenizer.SPACE)
            words.append([f0, f1, text])
        else:
            words[-1][1] = f1
            words[-1][2] += piece
    return [(round((f0 + frame_offset) * FRAME_SEC, 2), round((f1 + 1 + frame_offset) * FRAME_SEC, 2), w)
            for f0, f1, w in words if w]


# ---------------------------------------------------------------- the listener
class Listener:
    def __init__(self, path=None, device="cpu"):
        path = path or os.environ.get("TINY_VISION_AUDIO_MODEL") or "runs/audio/model.pt"
        if not Path(path).exists():
            raise FileNotFoundError(f"audio model not found: {path} (set TINY_VISION_AUDIO_MODEL)")
        self.device = torch.device(device)
        self.model, extras = load_audio_model(path, self.device)
        self.tokenizer = CTCTokenizer.from_str(extras["tokenizer"])
        self.classes = extras["classes"]

    @torch.inference_mode()
    def _encode_windows(self, wav, batch=4):
        """Run the encoder over 30 s windows (5 s overlap). Each frame is owned by exactly one window
        (the boundary sits in the middle of the overlap). Returns frame argmax ids (N,) and hidden (N, D)."""
        n = len(wav)
        win, hop = int(WINDOW_S * SAMPLE_RATE), int((WINDOW_S - OVERLAP_S) * SAMPLE_RATE)
        starts = [0]
        while starts[-1] + win < n:
            starts.append(starts[-1] + hop)
        fps = 1.0 / FRAME_SEC
        total = int(np.ceil(n / SAMPLE_RATE * fps))
        bounds = [int(round((s / SAMPLE_RATE + OVERLAP_S / 2) * fps)) for s in starts[1:]]
        lo = [0] + bounds
        hi = bounds + [total]
        ids = torch.zeros(total, dtype=torch.long)
        hid = torch.zeros(total, self.model.cfg.dim)
        for b in range(0, len(starts), batch):
            group = starts[b:b + batch]
            segs = [torch.from_numpy(np.ascontiguousarray(wav[s:s + win])) for s in group]
            lens = torch.tensor([len(x) for x in segs])
            x = torch.zeros(len(segs), int(lens.max()))
            for j, seg in enumerate(segs):
                x[j, :len(seg)] = seg
            h, mask, flen = self.model.encode(x.to(self.device), lens.to(self.device))
            am = self.model.ctc(h).argmax(-1).cpu()
            h = h.float().cpu()
            for j, s in enumerate(group):
                k = b + j
                f0 = int(round(s / SAMPLE_RATE * fps))
                a, z = lo[k] - f0, min(hi[k] - f0, int(flen[j]))
                if z <= a:
                    continue
                seg_ids = am[j, a:z].clone()
                if float(segs[j].pow(2).mean().sqrt()) < SILENCE_RMS:
                    seg_ids.zero_()
                ids[lo[k]:lo[k] + (z - a)] = seg_ids
                hid[lo[k]:lo[k] + (z - a)] = h[j, a:z]
        return ids, hid

    @torch.inference_mode()
    def _tags(self, hid, threshold=TAG_THRESHOLD, drop=DROP_TAGS, window_s=TAG_WINDOW_S):
        step = max(1, int(round(window_s / FRAME_SEC)))
        out, chunks, spans = [], [], []
        for f0 in range(0, len(hid), step):
            c = hid[f0:f0 + step]
            if len(c) * FRAME_SEC < 0.5 and chunks:
                break  # a sub-0.5 s tail tells us nothing
            chunks.append(c)
            spans.append((round(f0 * FRAME_SEC, 2), round((f0 + len(c)) * FRAME_SEC, 2)))
        if not chunks:
            return out
        L = max(len(c) for c in chunks)
        x = torch.zeros(len(chunks), L, hid.size(1))
        m = torch.zeros(len(chunks), L, dtype=torch.bool)
        for j, c in enumerate(chunks):
            x[j, :len(c)], m[j, :len(c)] = c, True
        head = self.model.sound
        probs = torch.cat([head(x[i:i + 256].to(self.device), m[i:i + 256].to(self.device)).float().sigmoid().cpu()
                           for i in range(0, len(chunks), 256)])
        drop = set(drop)
        for (s, e), p in zip(spans, probs):
            labels = [(self.classes[c].replace("_", " "), round(float(p[c]), 3)) for c in torch.nonzero(p >= threshold).flatten().tolist()
                      if self.classes[c] not in drop]
            out.append((s, e, sorted(labels, key=lambda t: -t[1])))
        return out

    def listen(self, audio, tags=True):
        """→ (words, sound windows). One encoder pass serves both heads."""
        wav = _as_wav(audio)
        if wav is None or len(wav) < SAMPLE_RATE // 10:
            return [], []
        ids, hid = self._encode_windows(wav)
        words = tokens_to_words(ctc_greedy(ids), self.tokenizer)
        return words, (self._tags(hid) if tags else [])

    def transcribe(self, audio):
        return self.listen(audio, tags=False)[0]

    def sound_tags(self, audio, threshold=TAG_THRESHOLD, drop=DROP_TAGS):
        wav = _as_wav(audio)
        if wav is None or len(wav) < SAMPLE_RATE // 10:
            return []
        return self._tags(self._encode_windows(wav)[1], threshold, drop)


def _as_wav(audio):
    if audio is None:
        return None
    if isinstance(audio, (str, Path)):
        return load_audio(audio)
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


_default = {}


def _listener(model=None):
    if isinstance(model, Listener):
        return model
    key = str(model)
    if key not in _default:
        _default[key] = Listener(model)
    return _default[key]


def transcribe(audio, model=None):
    """Word-level transcript [(start_s, end_s, word)] (30 s windows, 5 s overlap, greedy CTC)."""
    return _listener(model).transcribe(audio)


def sound_tags(audio, model=None, threshold=TAG_THRESHOLD):
    """Per-2-s-window sound labels [(start_s, end_s, [(label, prob)])], prob ≥ threshold, no "Speech"."""
    return _listener(model).sound_tags(audio, threshold)


def listen(audio, model=None):
    """(words, sound windows) from a single encoder pass."""
    return _listener(model).listen(audio)
