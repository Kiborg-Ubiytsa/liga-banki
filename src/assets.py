"""Неизменяемые заготовки: рендерятся один раз и берутся из cache/ при каждом запуске.

Сюда же переедут модели/текстуры вашей симуляции: всё, что не зависит от конкретного боя.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SR = 44100
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
]


def font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def arena_geometry(w: int, h: int) -> tuple[float, float, float]:
    return w / 2, h * 0.53, w * 0.43


def background(cache: Path, w: int, h: int) -> Image.Image:
    path = cache / f"bg_{w}x{h}.png"
    if path.exists():
        return Image.open(path).convert("RGB")
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    # деревянный стол: полосы + шум
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    grain = np.sin(x / w * 40 + np.sin(y / 90.0) * 2.0) * 0.5 + 0.5
    noise = rng.normal(0, 1, (h, w)) * 0.06
    base = np.clip(0.35 + 0.18 * grain + noise, 0, 1)
    img = np.stack([base * 120 + 30, base * 80 + 20, base * 50 + 12], axis=-1).astype(np.uint8)
    im = Image.fromarray(img, "RGB")
    d = ImageDraw.Draw(im)
    cx, cy, r = arena_geometry(w, h)
    # дно банки (стекло, чуть светлее), тень, ободок
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).ellipse([cx - r - 30, cy - r - 10, cx + r + 30, cy + r + 50], fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(35))
    im = Image.composite(Image.new("RGB", (w, h), (10, 6, 4)), im, shadow)
    d = ImageDraw.Draw(im)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(196, 182, 150))   # песок на дне
    sand = Image.fromarray((rng.random((h, w)) * 40).astype(np.uint8), "L")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    im.paste(Image.new("RGB", (w, h), (150, 135, 105)), (0, 0), Image.composite(sand, Image.new("L", (w, h), 0), mask))
    d = ImageDraw.Draw(im)
    for k, (col, wd) in enumerate([((210, 230, 235), 18), ((140, 170, 180), 6)]):
        rr = r + 6 + k * 10
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=wd)
    # блик на стекле
    glare = Image.new("L", (w, h), 0)
    ImageDraw.Draw(glare).arc([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], 200, 250, fill=200, width=26)
    glare = glare.filter(ImageFilter.GaussianBlur(6))
    im = Image.composite(Image.new("RGB", (w, h), (255, 255, 255)), im, glare)
    im.save(path)
    return im


def _write_wav(path: Path, data: np.ndarray) -> None:
    data = np.clip(data, -1, 1)
    pcm = (data * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32767


def _kick(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    return np.sin(2 * math.pi * (50 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 9)


def _snare(n: int, rng) -> np.ndarray:
    t = np.arange(n) / SR
    return rng.normal(0, 0.5, n) * np.exp(-t * 22) + 0.3 * np.sin(2 * math.pi * 190 * t) * np.exp(-t * 15)


def music_loop(cache: Path, style: str) -> np.ndarray:
    """4-тактовая петля 120 BPM (8 с). Заглушка — замените на лицензированные треки (YouTube Audio Library)."""
    path = cache / f"music_{style}.wav"
    if path.exists():
        return _read_wav(path)
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    beat = SR // 2
    n = beat * 16
    out = np.zeros(n, np.float32)
    k, s = _kick(beat), _snare(beat // 2, rng)
    for i in range(16):
        st = i * beat
        if style == "drums" or i % 2 == 0:
            out[st:st + len(k)] += 0.8 * k[: n - st]
        if i % 4 == 2:
            out[st:st + len(s)] += 0.5 * s[: n - st]
        if style == "drums" and i % 2 == 1:
            out[st:st + beat // 4] += rng.normal(0, 0.12, beat // 4) * np.exp(-np.arange(beat // 4) / 800)
    t = np.arange(n) / SR
    if style == "synth":
        notes = [110, 110, 131, 98]
        f = np.repeat(notes, n // 4)[:n]
        out += 0.18 * np.sign(np.sin(2 * math.pi * f * t)) * (0.6 + 0.4 * np.sin(2 * math.pi * 2 * t))
    elif style == "epic":
        for fr in (55, 82.4, 110):
            out += 0.12 * np.sin(2 * math.pi * fr * t) * (0.5 + 0.5 * np.sin(2 * math.pi * 0.125 * t))
    out /= max(1.0, np.abs(out).max() / 0.8)
    _write_wav(path, out)
    return out


def impact_sfx(cache: Path) -> np.ndarray:
    path = cache / "impact.wav"
    if path.exists():
        return _read_wav(path)
    rng = np.random.default_rng(5)
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    x = 0.9 * np.sin(2 * math.pi * (70 + 200 * np.exp(-t * 40)) * t) * np.exp(-t * 12) + rng.normal(0, 0.4, n) * np.exp(-t * 35)
    _write_wav(path, x / np.abs(x).max() * 0.9)
    return _read_wav(path)


def build_audio(cache: Path, style: str, duration: float, hit_times: list[float], out: Path) -> None:
    loop = music_loop(cache, style)
    n = int(duration * SR)
    track = np.tile(loop, n // len(loop) + 1)[:n] * 0.55
    sfx = impact_sfx(cache)
    for ht in hit_times:
        st = int(ht * SR)
        if st < n:
            seg = sfx[: n - st]
            track[st:st + len(seg)] += 0.8 * seg
    fade = int(0.4 * SR)
    track[-fade:] *= np.linspace(1, 0, fade)
    _write_wav(out, track / max(1.0, np.abs(track).max()))
