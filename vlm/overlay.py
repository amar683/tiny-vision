"""Synthetic subtitles / text overlays, drawn with PIL.

Training draws them on a random share of images (the reference caption stays the same), so
the model learns to describe the scene, not the text. eval.py --overlay draws a seeded one
on every test image to measure how well it ignores them.

Styles, roughly as seen in real videos:
  - subtitle: 1-2 lines in the bottom band, white/yellow with a dark outline or a dark box
  - top: a single line in the top band (channel names, captions, tickers)
  - big: 1-2 large lines in the middle, outlined or on a box (title cards, memes)
"""
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WORDS = """the and you that was for are with his they this have from one had word but not what all
were when your can said there use each which she how their will other about out many then them
these some her would make like him into time has look two more write see number way could people
than first water been call who now find long down day did get come made may part over new sound
take only little work know place year live back give most very after thing our just name good
sentence man think say great where help through much before line right too mean old any same
tell boy follow came want show also around form three small set put end does another well large
must big even such because turn here why ask went men read need land different home move try
kind hand picture again change off play spell air away animal house point page letter mother
answer found study still learn should world high every near add food between own below country
plant last school father keep tree never start city earth eye light thought head under story saw
left few while along might close something seem next hard open example begin life always those
both paper together got group often run important until children side feet car mile night walk
white sea began grow took river four carry state once book hear stop without second later miss
idea enough eat face watch far really almost let above girl sometimes mountain cut young talk
soon list song being leave family okay yeah wow really what's don't i'm it's we're can't""".split()

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


@lru_cache(maxsize=None)
def _font_files():
    return [p for p in FONT_CANDIDATES if Path(p).exists()]


@lru_cache(maxsize=256)
def _font(idx, size):
    files = _font_files()
    if files:
        return ImageFont.truetype(files[idx % len(files)], size)
    return ImageFont.load_default(size=size)  # Pillow >= 10.1 bundles a scalable font


def _line(rng, n_min, n_max):
    words = [rng.choice(WORDS) for _ in range(rng.randint(n_min, n_max))]
    text = " ".join(words)
    if rng.random() < 0.5:
        text = text[0].upper() + text[1:]
    if rng.random() < 0.3:
        text += rng.choice([".", "!", "?", "...", ","])
    if rng.random() < 0.1:
        text = text.upper()
    return text


def _fit(draw, text, font_idx, size, max_w):
    """Shrink the font until the line fits max_w."""
    while True:
        font = _font(font_idx, size)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        if r - l <= max_w or size <= 8:
            return font, r - l, b - t, l, t
        size = max(8, int(size * 0.85))


def draw_overlay(img, rng):
    """Return a copy of img (PIL RGB) with a random text overlay. rng: random.Random."""
    img = img.convert("RGB").copy()
    W, H = img.size
    style = rng.choices(["subtitle", "top", "big"], weights=[0.65, 0.12, 0.23])[0]
    if style == "subtitle":
        lines = [_line(rng, 3, 8) for _ in range(rng.choice([1, 1, 2]))]
        size = max(8, int(H * rng.uniform(0.045, 0.075)))
    elif style == "top":
        lines = [_line(rng, 2, 6)]
        size = max(8, int(H * rng.uniform(0.04, 0.065)))
    else:
        lines = [_line(rng, 1, 4) for _ in range(rng.choice([1, 2]))]
        size = max(8, int(H * rng.uniform(0.08, 0.15)))

    color = rng.choices([(255, 255, 255), (255, 230, 40), (240, 240, 240), (20, 20, 20)],
                        weights=[0.6, 0.2, 0.1, 0.1])[0]
    dark = sum(color) < 200
    mode = rng.choices(["outline", "box", "plain"], weights=[0.5, 0.35, 0.15])[0]
    font_idx = rng.randrange(8)

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    metrics = [_fit(d, ln, font_idx, size, int(W * 0.92)) for ln in lines]
    gap = int(size * 0.25)
    total_h = sum(m[2] for m in metrics) + gap * (len(lines) - 1)
    if style == "subtitle":
        y = H - total_h - int(H * rng.uniform(0.04, 0.12))
    elif style == "top":
        y = int(H * rng.uniform(0.03, 0.10))
    else:
        y = (H - total_h) // 2 + int(H * rng.uniform(-0.15, 0.15))
    y = max(0, min(H - total_h, y))

    stroke = max(1, size // 12)
    box_alpha = rng.randint(140, 230)
    box_rgb = (240, 240, 240) if dark else (0, 0, 0)
    for (font, w, h, l, t), ln in zip(metrics, lines):
        x = (W - w) // 2 if style != "top" or rng.random() < 0.5 else int(W * 0.04)
        if mode == "box":
            pad = max(2, size // 5)
            d.rectangle((x - pad, y - pad, x + w + pad, y + h + pad), fill=box_rgb + (box_alpha,))
        kw = {}
        if mode == "outline":
            kw = dict(stroke_width=stroke, stroke_fill=(255, 255, 255) if dark else (0, 0, 0))
        d.text((x - l, y - t), ln, font=font, fill=color + (255,), **kw)
        y += h + gap
    img.paste(layer, (0, 0), layer)
    return img


def overlay_for_eval(img, seed):
    """Deterministic overlay for test image #seed (eval.py --overlay)."""
    return draw_overlay(img, random.Random(10_007 * seed + 17))
