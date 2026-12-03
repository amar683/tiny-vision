"""tiny-vision audio model: one Conformer encoder ("one ear") with two heads.

    waveform 16 kHz ─► log-mel (pure torch STFT, 80 bins, 10 ms hop)
                    ─► 4x conv subsampling (40 ms frames)
                    ─► 12 x Conformer (256-dim, RoPE attention, depthwise conv k=31)
                    ├─► CTC head over BPE-256 (+ blank)        → speech
                    └─► attention pooling → 200-way sigmoid     → sound tags (FSD50K classes)

Everything is trained from scratch; no third-party weights. No torchaudio: the STFT and
the mel filterbank are plain torch, so CPU inference needs only torch + PyAV.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import SwiGLU, init_weights

SAMPLE_RATE = 16000
HOP = 160            # 10 ms
FRAME_SEC = 4 * HOP / SAMPLE_RATE  # 40 ms per encoder frame


@dataclass
class AudioConfig:
    n_mels: int = 80
    n_fft: int = 400           # 25 ms window
    dim: int = 256
    layers: int = 12
    heads: int = 4
    conv_kernel: int = 31
    sub_channels: int = 256    # channels of the 4x conv subsampler
    vocab: int = 257           # BPE-256 + CTC blank (id 0)
    n_classes: int = 200       # FSD50K vocabulary
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- frontend
def mel_filterbank(n_fft, n_mels, sr=SAMPLE_RATE, fmin=0.0, fmax=None):
    """HTK-style triangular mel filters, shape (n_fft//2+1, n_mels)."""
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mels = torch.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2, dtype=torch.float64)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    lo, mid, hi = hz[:-2], hz[1:-1], hz[2:]
    up = (freqs[:, None] - lo) / (mid - lo)
    down = (hi - freqs[:, None]) / (hi - mid)
    return torch.clamp(torch.minimum(up, down), min=0.0).float()


class LogMel(nn.Module):
    """waveform (B, N) float in [-1, 1] → normalized log-mel (B, T, n_mels), always in fp32."""

    def __init__(self, n_fft=400, n_mels=80):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("fb", mel_filterbank(n_fft, n_mels), persistent=False)

    @staticmethod
    def num_frames(n_samples):
        return n_samples // HOP + 1  # center=True

    def forward(self, wav, wav_lens):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            wav = wav.float()
            spec = torch.stft(wav, self.n_fft, HOP, window=self.window, center=True,
                              return_complex=True)  # (B, F, T)
            power = spec.real.pow(2) + spec.imag.pow(2)
            mel = torch.log(power.transpose(1, 2) @ self.fb + 1e-6)  # (B, T, M)
            lens = self.num_frames(wav_lens)
            mask = (torch.arange(mel.size(1), device=mel.device)[None] < lens[:, None]).unsqueeze(-1)
            # per-utterance, per-bin mean/variance normalization over valid frames (gain invariant)
            n = lens.clamp(min=1)[:, None, None].float()
            mean = (mel * mask).sum(1, keepdim=True) / n
            var = (((mel - mean) * mask) ** 2).sum(1, keepdim=True) / n
            mel = (mel - mean) / (var + 1e-5).sqrt()
            return mel.masked_fill(~mask, 0.0), lens


def spec_augment(mel, lens, freq_masks=2, freq_width=27, time_masks=10, time_frac=0.05):
    """SpecAugment (LD policy, adaptive time masks) applied in place to (B, T, M) on device."""
    B, T, M = mel.shape
    dev = mel.device
    f = torch.arange(M, device=dev)[None]
    for _ in range(freq_masks):
        w = torch.randint(0, freq_width + 1, (B, 1), device=dev)
        s = (torch.rand(B, 1, device=dev) * (M - w)).long()
        mel.masked_fill_(((f >= s) & (f < s + w))[:, None, :], 0.0)
    t = torch.arange(T, device=dev)[None]
    max_w = (lens.float() * time_frac).clamp(min=1)[:, None]
    for _ in range(time_masks):
        w = (torch.rand(B, 1, device=dev) * max_w).long()
        s = (torch.rand(B, 1, device=dev) * (lens[:, None] - w).clamp(min=1)).long()
        mel.masked_fill_(((t >= s) & (t < s + w))[:, :, None], 0.0)
    return mel


class Subsample4(nn.Module):
    """Two stride-2 3x3 convs over (time, freq): 10 ms → 40 ms frames."""

    def __init__(self, n_mels, channels, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1), nn.SiLU())
        f = (n_mels - 1) // 2 + 1
        f = (f - 1) // 2 + 1
        self.out = nn.Linear(channels * f, dim)

    @staticmethod
    def out_len(lens):
        return (((lens - 1) // 2 + 1) - 1) // 2 + 1

    def forward(self, x, lens):
        x = self.conv(x.unsqueeze(1))                  # (B, C, T/4, F/4)
        x = x.permute(0, 2, 1, 3).flatten(2)           # (B, T/4, C*F/4)
        return self.out(x), self.out_len(lens)


# ---------------------------------------------------------------- conformer
def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class RoPEAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        inv = 1.0 / (10000 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x, key_mask):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        ang = torch.arange(L, device=x.device).float()[:, None] * self.inv_freq[None]
        cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        mask = key_mask[:, None, None, :]  # (B, 1, 1, L), True = attend
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))


class ConvModule(nn.Module):
    def __init__(self, dim, kernel, dropout):
        super().__init__()
        self.pw1 = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.RMSNorm(dim)   # instead of BatchNorm: padding- and DDP-safe
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask):
        x = F.glu(self.pw1(x), dim=-1)
        x = x.masked_fill(~key_mask[..., None], 0.0)   # padding must not leak into the conv
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.pw2(F.silu(self.norm(x))))


class ConformerBlock(nn.Module):
    """Macaron Conformer block: ½FFN → MHSA → Conv → ½FFN → norm (pre-norm, RMSNorm, SwiGLU)."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.n_ff1, self.ff1 = nn.RMSNorm(d), SwiGLU(d)
        self.n_att, self.att = nn.RMSNorm(d), RoPEAttention(d, cfg.heads, cfg.dropout)
        self.n_conv, self.conv = nn.RMSNorm(d), ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.n_ff2, self.ff2 = nn.RMSNorm(d), SwiGLU(d)
        self.n_out = nn.RMSNorm(d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, m):
        x = x + 0.5 * self.drop(self.ff1(self.n_ff1(x)))
        x = x + self.drop(self.att(self.n_att(x), m))
        x = x + self.conv(self.n_conv(x), m)
        x = x + 0.5 * self.drop(self.ff2(self.n_ff2(x)))
        return self.n_out(x)


class SoundHead(nn.Module):
    """Attention pooling over frames (one query per head) → 200 sigmoid logits."""

    def __init__(self, dim, n_classes, heads=4):
        super().__init__()
        self.heads = heads
        self.score = nn.Linear(dim, heads)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, n_classes))

    def forward(self, h, mask):
        B, L, D = h.shape
        s = self.score(h).float().masked_fill(~mask[..., None], float("-inf")).softmax(1)  # (B, L, H)
        v = self.value(h).view(B, L, self.heads, D // self.heads).float()
        pooled = (s[..., None] * v).sum(1).reshape(B, D)
        return self.out(pooled.to(h.dtype))


class AudioModel(nn.Module):
    def __init__(self, cfg: AudioConfig = None):
        super().__init__()
        self.cfg = cfg = cfg or AudioConfig()
        self.frontend = LogMel(cfg.n_fft, cfg.n_mels)
        self.subsample = Subsample4(cfg.n_mels, cfg.sub_channels, cfg.dim)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.layers))
        self.ctc = nn.Linear(cfg.dim, cfg.vocab)
        self.sound = SoundHead(cfg.dim, cfg.n_classes)
        self.apply(init_weights)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def features(self, wav, wav_lens, augment=False):
        mel, lens = self.frontend(wav, wav_lens)
        if augment:
            mel = spec_augment(mel, lens)
        return mel, lens

    def encode(self, wav, wav_lens, augment=False):
        """→ hidden (B, L, dim), frame mask (B, L) True=valid, frame lengths (B,)."""
        mel, lens = self.features(wav, wav_lens, augment)
        x, lens = self.subsample(mel, lens)
        mask = torch.arange(x.size(1), device=x.device)[None] < lens[:, None]
        x = self.in_drop(x)
        for blk in self.blocks:
            x = blk(x, mask)
        return x, mask, lens

    def forward(self, wav, wav_lens, augment=False):
        h, mask, lens = self.encode(wav, wav_lens, augment)
        return self.ctc(h), self.sound(h, mask), lens


def load_audio_model(path, device="cpu"):
    """Load a checkpoint written by train_audio.py (best.pt/last.pt/model.pt).

    Returns (model, extras) where extras has 'tokenizer' (HF tokenizers JSON string) and 'classes'.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = AudioModel(AudioConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, {"tokenizer": ck["tokenizer"], "classes": ck["classes"], "step": ck.get("step")}
