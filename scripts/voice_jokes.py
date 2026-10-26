"""Озвучка анекдотов: config/jokes.yaml → assets/jokes/<id>.ogg + assets/jokes/index.json.

Запускается в GitHub Actions (workflow jokes-voice): там есть интернет для моделей Piper.
Конвейер выпусков TTS не запускает — берёт готовые файлы.

    python scripts/voice_jokes.py                    # озвучить новые и изменённые анекдоты
    python scripts/voice_jokes.py --force            # переозвучить всё
    python scripts/voice_jokes.py --only id1,id2     # только эти
    python scripts/voice_jokes.py --check            # + распознать каждую реплику (faster-whisper)
                                                     #   и записать разборчивость в assets/jokes/check.json
    python scripts/voice_jokes.py --fake-tts --out /tmp/x   # без Piper: «речь» из синтетики, проверка эффектов

Голоса — русские модели Piper (denis, dmitri, ruslan, irina) + эффекты ниже. Часть эффектов нарочно
неприятная (пережарка, заика, хор, шёпот, вокодер, сирена) — постирония; громкость у всех реплик
выровнена по RMS, пики ограничены: кринжово, но не больно.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import jokes  # noqa: E402
from src.audio import SR, bfilt, crush, cymbal, reverb  # noqa: E402

PIPER = {"denis": "ru_RU-denis-medium", "dmitri": "ru_RU-dmitri-medium",
         "ruslan": "ru_RU-ruslan-medium", "irina": "ru_RU-irina-medium"}
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/{spk}/medium/{name}{ext}"


# ------------------------------------------------------------------ базовые операции
def _t(n):
    return np.arange(n) / SR


def ffmpeg_af(x: np.ndarray, af: str) -> np.ndarray:
    """Моно-сигнал через фильтр ffmpeg (сдвиг высоты без смены темпа и т. п.)."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-i", "-",
                          "-af", af, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         input=x.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).astype(float)


def pitch(x: np.ndarray, semis: float) -> np.ndarray:
    """Высота на semis полутонов, длительность та же (asetrate + atempo — есть в любом ffmpeg)."""
    if abs(semis) < 1e-3:
        return x
    k = 2 ** (semis / 12)
    tempo = 1 / k
    chain = []
    while tempo < 0.5:
        chain.append("atempo=0.5")
        tempo /= 0.5
    while tempo > 2.0:
        chain.append("atempo=2.0")
        tempo /= 2.0
    chain.append(f"atempo={tempo:.6f}")
    y = ffmpeg_af(x, f"asetrate={int(round(SR * k))},aresample={SR}," + ",".join(chain))
    return _fit(y, len(x))


def _fit(y, n):
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def drive(x, g):
    m = np.abs(x).max() or 1.0
    return np.tanh(g * x / m) / np.tanh(g) * m


def bandpass(x, lo, hi, order=2):
    return bfilt(x, "bandpass", [lo, hi], order)


def lowshelf(x, f, gain):
    return x + (gain - 1) * bfilt(x, "lowpass", f)


def highshelf(x, f, gain):
    return x + (gain - 1) * bfilt(x, "highpass", f)


def ring(x, f, mix):
    return x * ((1 - mix) + mix * np.sin(2 * np.pi * f * _t(len(x))))


def tremolo(x, f, depth):
    return x * (1 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * f * _t(len(x)))))


def vib(x, f, depth_ms, base_ms=None, drift=0.0, seed=0):
    """Линия задержки с модуляцией: вибрато, «плывущий» голос, фленджер."""
    n = len(x)
    t = _t(n)
    base = (depth_ms + 0.5 if base_ms is None else base_ms) / 1000
    d = base + depth_ms / 1000 * np.sin(2 * np.pi * f * t)
    if drift:
        r = np.random.default_rng(seed)
        walk = np.cumsum(r.standard_normal(n // 2000 + 2))
        d += drift / 1000 * np.interp(np.arange(n), np.arange(len(walk)) * 2000, walk / (np.abs(walk).max() or 1))
    idx = np.arange(n) - np.maximum(d, 0) * SR
    return np.interp(idx, np.arange(n), x, left=0.0)


def flanger(x, f=0.35, depth_ms=3.0, mix=0.6):
    return x + mix * vib(x, f, depth_ms)


def comb(x, delay, fb, taps=5):
    d = int(delay * SR)
    y = x.copy()
    for k in range(1, taps + 1):
        y[d * k:] += fb ** k * x[:len(x) - d * k]
    return y


def echo(x, taps):
    """Эхо с хвостом: taps — [(задержка, громкость)]; длина растёт на последнюю задержку."""
    n = len(x) + int(max(d for d, _ in taps) * SR)
    y = np.zeros(n)
    y[:len(x)] += x
    for d, g in taps:
        k = int(d * SR)
        y[k:k + len(x)] += g * x
    return y


def room(x, decay, mix, seed=0):
    return reverb(np.pad(x, (0, int(decay * SR * 0.7))), decay, mix, seed)


def jar(x, amt):
    """Голос из банки: резонансы стекла и короткая «металлическая» гребёнка."""
    y = x.copy()
    for f0, q, g in ((720, 6, 1.0), (1650, 8, 0.8), (3100, 9, 0.6)):
        b, a = signal.iirpeak(f0, q, fs=SR)
        y += 1.5 * g * signal.lfilter(b, a, x)
    y = comb(y, 0.0023, 0.35, 4)
    y *= (np.abs(x).max() or 1) / (np.abs(y).max() or 1)
    return (1 - amt) * x + amt * y


def crackle(n, rate, seed):
    r = np.random.default_rng(seed)
    imp = (r.random(n) < rate / SR) * r.uniform(-1, 1, n)
    return bfilt(np.convolve(imp, np.exp(-np.arange(60) / 8))[:n], "highpass", 1500)


def stereo(x, pan=0.0):
    """Моно → стерео; pan −1 (левое ухо) … +1 (правое)."""
    a = (pan + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1) * np.sqrt(2)


def as_stereo(x):
    return x if x.ndim == 2 else stereo(x)


def rms_active(x):
    m = np.abs(x).reshape(len(x), -1).mean(1)
    if not len(m):
        return 1e-9
    act = m > 0.05 * (m.max() or 1)
    v = x[act] if act.any() else x
    return float(np.sqrt((v ** 2).mean())) + 1e-9


def level(x, db=-19.0, peak=0.92):
    x = x * (10 ** (db / 20) / rms_active(x))
    p = np.abs(x).max()
    if p > peak:                                    # мягкий лимитер вместо клиппинга
        x = np.tanh(x / p * 2.2) / np.tanh(2.2) * peak
    return x


def trim_tail(x, thr_db=-55):
    m = np.abs(x).reshape(len(x), -1).max(1)
    thr = (m.max() or 1) * 10 ** (thr_db / 20)
    idx = np.flatnonzero(m > thr)
    return x[: idx[-1] + int(0.05 * SR)] if len(idx) else x


# ------------------------------------------------------------------ «упоротые» эффекты
def fx_demon(x):
    """Бас из ада: голос ниже на 5 полутонов + тихая октава вниз; разборчивость держит «присутствие»."""
    low = pitch(x, -7)                             # x уже −5 → ещё на квинту ниже
    y = drive(x + 0.4 * low, 1.6)
    y = highshelf(y, 2500, 1.8)
    return room(y, 1.1, 0.18, 11)


def fx_robot(x):
    return comb(crush(ring(x, 78, 0.85), 7, 2), 0.007, 0.55, 4)


def fx_drunk(x):
    y = vib(x, 0.55, 7.0, base_ms=9.0, drift=4.0, seed=3)
    return tremolo(bfilt(y, "lowpass", 4200), 0.9, 0.25)


def fx_ghost(x):
    """Призрак: ниже, глухо, «засасывание» перед словами (реверс реверберации) и длинный хвост."""
    y = bfilt(x, "lowpass", 6500)
    lead = int(GHOST_LEAD * SR)
    rev = reverb(np.pad(y[::-1], (0, lead)), 1.0, 1.0, 7)[::-1]
    wet = room(tremolo(y, 5.0, 0.25), 1.6, 0.22, 8)
    out = np.zeros(lead + len(wet))
    out[lead:] += wet
    out[:len(rev)] += 0.12 * rev * ((np.abs(y).max() or 1) / (np.abs(rev).max() or 1))
    return out


GHOST_LEAD = 0.35


def fx_witch(x):
    return room(drive(flanger(x, 0.5, 3.0, 0.55), 1.5), 0.8, 0.15, 12)


def fx_phone(x):
    y = drive(bandpass(x, 380, 3200, 4), 3.0)
    y = crush(y, 10, 1)
    return y + 0.05 * (np.abs(y).max() or 1) * crackle(len(y), 9, 5)


def fx_megaphone(x):
    y = drive(bandpass(x, 550, 3800, 3), 7.0)
    return room(echo(y, [(0.11, 0.35)]), 1.2, 0.2, 13)


def fx_stadium(x):
    return room(echo(x, [(0.38, 0.38), (0.76, 0.2), (1.14, 0.1)]), 2.2, 0.22, 14)


def fx_slowed(x):
    return bfilt(room(x, 2.2, 0.22, 15), "lowpass", 8000)


def fx_deepfry(x):
    """Пережарка: бас ×5, перегруз, 5 бит — физически неприятно, громкость при этом обычная."""
    y = lowshelf(x, 180, 4.0)
    y = drive(y, 9)
    y = crush(y, 6, 3)
    y = highshelf(y, 3500, 2.0)
    return drive(y, 3)


def fx_stutter(x, seed=0):
    """Заика-глитч: повторы слогов, задом наперёд, дропауты, в конце — «зажёванная плёнка»."""
    r = np.random.default_rng(seed)
    chunk = int(0.17 * SR)
    out = []
    i = 0
    while i < len(x):
        c = x[i:i + chunk]
        u = r.random()
        if u < 0.16 and len(c) > int(0.09 * SR):
            g = c[: int(r.uniform(0.06, 0.11) * SR)]
            fade = np.minimum(1, np.minimum(np.arange(len(g)), np.arange(len(g))[::-1]) / 80)
            out += [g * fade] * int(r.integers(2, 5))
            out.append(c)
        elif u < 0.2:
            out.append(c[::-1])
        elif u < 0.25:
            out.append(np.zeros(int(0.05 * SR)))
            out.append(c)
        else:
            out.append(c)
        i += chunk
    y = np.concatenate(out)
    k = int(0.45 * SR)                             # tape stop
    if len(y) > 2 * k:
        tail = y[-k:]
        speed = np.linspace(1.0, 0.15, k)
        pos = np.cumsum(speed)
        pos = pos[pos < k - 1]
        y = np.concatenate([y[:-k], np.interp(pos, np.arange(k), tail) * np.linspace(1, 0.3, len(pos))])
    return y


def fx_choir(x, seed=0):
    """Нестройный хор: пять копий одного голоса на разных высотах, вразнобой и по разным ушам."""
    r = np.random.default_rng(seed)
    parts = [(0.0, 0.0), (-12, -0.8), (-5.15, 0.6), (3.9, -0.5), (7.2, 0.9)]
    n = len(x) + int(0.1 * SR)
    out = np.zeros((n, 2))
    for k, (st, pan) in enumerate(parts):
        y = pitch(x, st)
        off = 0 if st == 0 else int(r.uniform(0.01, 0.045) * SR)
        out[off:off + len(y)] += stereo(y * (0.45 if st else 1.0), pan)
    return np.stack([room(out[:, 0], 1.5, 0.3, 16), room(out[:, 1], 1.5, 0.3, 17)], 1)


def whisperize(x, seed=0):
    """Шёпот: амплитуды спектра те же, фазы случайные — тон пропадает, остаётся «воздух»."""
    r = np.random.default_rng(seed)
    f, t, Z = signal.stft(x, SR, nperseg=1024, noverlap=768)
    Z = np.abs(Z) * np.exp(1j * r.uniform(0, 2 * np.pi, Z.shape))
    _, y = signal.istft(Z, SR, nperseg=1024, noverlap=768)
    return _fit(y, len(x))


def fx_asmr(x, seed=0):
    """ASMR «слишком близко»: шёпот, бубнящий бас у микрофона, чмоканья, голос прыгает из уха в ухо."""
    r = np.random.default_rng(seed)
    y = highshelf(lowshelf(whisperize(x, seed), 220, 2.5), 5000, 1.8)
    n = len(y)
    clicks = np.zeros(n)
    for t0 in r.uniform(0, n / SR, int(n / SR * 2.5)):
        i = int(t0 * SR)
        m = min(220, n - i)
        clicks[i:i + m] += r.uniform(0.3, 0.8) * np.sin(2 * np.pi * r.uniform(1800, 3500) * _t(m)) \
            * np.exp(-_t(m) / 0.003)
    y = y + 0.25 * (np.abs(y).max() or 1) * clicks
    seg = 1.3
    side = np.sign(np.sin(np.pi * _t(n) / seg + 0.3))
    pan = _smooth_sig(side, 0.08) * 0.97
    a = (pan + 1) * np.pi / 4
    return np.stack([y * np.cos(a), y * np.sin(a)], 1) * np.sqrt(2)


def _smooth_sig(x, sec):
    k = max(1, int(sec * SR))
    c = np.cumsum(np.pad(np.asarray(x, float), (k // 2, k - k // 2), mode="edge"))
    return (c[k:] - c[:-k]) / k


def fx_vocoder(x):
    """Вокодер: речь «поёт» пилой по мелодии ля-минора; шипящие — шумом, чтобы оставалось разборчиво."""
    n = len(x)
    t = _t(n)
    melody = [220.0, 261.63, 329.63, 293.66, 246.94, 220.0, 196.0, 220.0]
    note = np.array(melody)[(t / 0.42).astype(int) % len(melody)]
    f0 = _smooth_sig(note, 0.03)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    saw = sum(np.sin(k * ph) / k for k in range(1, 40))
    saw += 0.5 * sum(np.sin(k * ph * 1.5) / k for k in range(1, 25))            # квинта сверху
    noise = np.random.default_rng(4).standard_normal(n)
    edges = np.geomspace(110, 9000, 22)
    out = np.zeros(n)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = bandpass(x, lo, hi, 2)
        env = bfilt(np.abs(band), "lowpass", 35)
        car = bandpass(noise if lo > 3500 else saw, lo, hi, 2)
        out += np.clip(env, 0, None) * car
    out *= (np.abs(x).max() or 1) / (np.abs(out).max() or 1)
    return out + 0.3 * x                           # чуть живого голоса — чтобы слова угадывались


PRESETS = {
    # почти чистые — завязка
    "диктор": dict(voice="dmitri", speed=1.06, pitch=0, fx=lambda x, s: room(jar(x, 0.22), 0.5, 0.12, 1)),
    "рассказчик": dict(voice="denis", speed=1.05, pitch=0, fx=lambda x, s: drive(bandpass(x, 90, 8000), 1.4)),
    "ведущая": dict(voice="irina", speed=1.05, pitch=0, fx=lambda x, s: room(x, 0.6, 0.12, 2)),
    # упоротые
    "белка": dict(voice="denis", speed=1.15, pitch=7, fx=lambda x, s: highshelf(x, 3000, 1.3)),
    "найткор": dict(voice="irina", speed=1.32, pitch=5, fx=lambda x, s: drive(highshelf(x, 2500, 1.6), 2.0)),
    "демон": dict(voice="ruslan", speed=0.9, pitch=-5, fx=lambda x, s: fx_demon(x)),
    "робот": dict(voice="dmitri", speed=1.0, pitch=-2, fx=lambda x, s: fx_robot(x)),
    "бабка": dict(voice="irina", speed=0.86, pitch=3, fx=lambda x, s: vib(tremolo(x, 7.5, 0.55), 6.5, 0.45)),
    "пьяный": dict(voice="denis", speed=0.8, pitch=-1, fx=lambda x, s: fx_drunk(x)),
    "призрак": dict(voice="dmitri", speed=0.92, pitch=-2, fx=lambda x, s: fx_ghost(x), lead=GHOST_LEAD),
    "ведьма": dict(voice="irina", speed=0.96, pitch=4, fx=lambda x, s: fx_witch(x)),
    "телефон": dict(voice="dmitri", speed=1.1, pitch=0, fx=lambda x, s: fx_phone(x)),
    "мегафон": dict(voice="ruslan", speed=1.08, pitch=0, fx=lambda x, s: fx_megaphone(x)),
    "эхо": dict(voice="denis", speed=1.0, pitch=0, fx=lambda x, s: fx_stadium(x)),
    "замедленный": dict(voice="dmitri", speed=0.82, pitch=-2, fx=lambda x, s: fx_slowed(x)),
    # нарочно дискомфортные
    "пережарка": dict(voice="denis", speed=1.06, pitch=1, fx=lambda x, s: fx_deepfry(x)),
    "заика": dict(voice="dmitri", speed=1.0, pitch=0, fx=lambda x, s: fx_stutter(x, s)),
    "хор": dict(voice="denis", speed=0.95, pitch=0, fx=lambda x, s: fx_choir(x, s)),
    "шёпот": dict(voice="irina", speed=0.92, pitch=0, fx=lambda x, s: fx_asmr(x, s)),
    "вокодер": dict(voice="dmitri", speed=0.95, pitch=0, fx=lambda x, s: fx_vocoder(x)),
}
assert set(PRESETS) == set(jokes.VOICES)


# ------------------------------------------------------------------ звуки после панчлайна
def st_rimshot():
    """Ба-дум-тсс."""
    out = np.zeros(int(1.6 * SR))

    def snare(dur=0.18):
        m = int(dur * SR)
        nz = bfilt(np.random.default_rng(1).standard_normal(m), "bandpass", [1200, 6000]) * np.exp(-_t(m) / 0.05)
        return nz + 0.6 * np.sin(2 * np.pi * 190 * _t(m)) * np.exp(-_t(m) / 0.04)

    def tom(f=105, dur=0.35):
        m = int(dur * SR)
        fr = f * (1 + 0.6 * np.exp(-_t(m) / 0.03))
        return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-_t(m) / 0.12)

    for t0, x, g in ((0.0, snare(), 0.8), (0.16, tom(), 1.0), (0.42, snare(), 0.7), (0.42, cymbal(1.1), 1.4)):
        i = int(t0 * SR)
        out[i:i + len(x)] += g * x[: len(out) - i]
    return out


def st_crickets():
    """Сверчки в неловкой тишине."""
    n = int(2.0 * SR)
    out = np.zeros(n)
    for f, off in ((4400, 0.2), (4900, 0.5)):
        t0 = off
        while t0 < 1.85:
            for k in range(3):
                i = int((t0 + k * 0.045) * SR)
                m = int(0.03 * SR)
                if i + m < n:
                    out[i:i + m] += np.sin(2 * np.pi * f * _t(m)) * np.sin(np.pi * np.arange(m) / m)
            t0 += 0.62
    return out * 0.5


def st_trombone():
    """Грустный тромбон: ва-ва-ва-ваааа."""
    notes = [(233.08, 0.3), (220.0, 0.3), (207.65, 0.3), (196.0, 1.0)]
    out = []
    for k, (f, d) in enumerate(notes):
        m = int(d * SR)
        t = _t(m)
        fr = f * (1 + (0.012 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3) if k == 3 else 0))
        ph = 2 * np.pi * np.cumsum(fr) / SR
        saw = sum(np.sin(h * ph) / h for h in range(1, 18))
        wah = np.minimum(1, t / 0.06) * np.exp(-np.maximum(0, t - d + 0.12) / 0.05)
        x = bfilt(saw, "lowpass", 1400) * wah
        out.append(x)
    return np.concatenate(out) * 0.7


def st_boom():
    """«Вайн-бум»: глубокий удар с перегрузом."""
    m = int(1.6 * SR)
    t = _t(m)
    f = 38 + 45 * np.exp(-t / 0.08)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.45)
    x[:300] += np.random.default_rng(2).standard_normal(300) * np.linspace(1, 0, 300)
    return reverb(drive(x, 4.0), 1.4, 0.25, 3)


def st_horn():
    """Сирена-горн: три гудка детюненной пилы — нарочно режет ухо."""
    out = []
    for d in (0.13, 0.13, 0.55):
        m = int(d * SR)
        t = _t(m)
        x = np.zeros(m)
        for f in (440.0, 443.0, 554.4, 659.3, 662.0):
            x += sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 12))
        x = bandpass(drive(x, 5.0), 300, 4200) * np.minimum(1, t / 0.008) * np.minimum(1, (d - t) / 0.02)
        out += [x, np.zeros(int(0.05 * SR))]
    return np.concatenate(out)


STINGS = {"бадумтсс": st_rimshot, "сверчки": st_crickets, "тромбон": st_trombone, "бум": st_boom,
          "сирена": st_horn}
assert set(STINGS) | {"нет"} == set(jokes.STINGS)


def bleep(word):
    m = int((0.14 + 0.055 * len(word)) * SR)
    x = np.sin(2 * np.pi * 1000 * _t(m))
    k = int(0.006 * SR)
    x[:k] *= np.linspace(0, 1, k)
    x[-k:] *= np.linspace(1, 0, k)
    return x


# ------------------------------------------------------------------ Piper
class TTS:
    def __init__(self, voices_dir: Path, fake: bool = False):
        self.dir = voices_dir
        self.fake = fake
        self.cache = {}

    def ensure(self):
        if self.fake:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        for spk, name in PIPER.items():
            for ext in (".onnx", ".onnx.json", "MODEL_CARD"):
                fn = self.dir / (f"{name}{ext}" if ext != "MODEL_CARD" else f"{name}.MODEL_CARD")
                if fn.exists() and fn.stat().st_size > 0:
                    continue
                url = HF.format(spk=spk, name=name if ext != "MODEL_CARD" else "", ext=ext)
                for attempt in range(4):
                    try:
                        urllib.request.urlretrieve(url, fn)
                        break
                    except Exception as e:
                        if ext == "MODEL_CARD":
                            fn.write_text(f"(нет карточки: {e})")
                            break
                        if attempt == 3:
                            raise
                        time.sleep(3 * (attempt + 1))
            card = (self.dir / f"{name}.MODEL_CARD").read_text(errors="ignore")
            lic = next((ln for ln in card.splitlines() if "icense" in ln), "license: ?")
            print(f"голос {name}: {lic.strip()}")

    def voice(self, spk):
        if spk not in self.cache:
            from piper import PiperVoice
            self.cache[spk] = PiperVoice.load(str(self.dir / f"{PIPER[spk]}.onnx"))
        return self.cache[spk]

    def say(self, spk: str, text: str, speed: float) -> np.ndarray:
        if self.fake:
            return fake_speech(text, speed, spk)
        v = self.voice(spk)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            try:
                from piper import SynthesisConfig
                v.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=1 / speed, noise_scale=0.6,
                                                                      noise_w_scale=0.7))
            except ImportError:                                     # piper-tts < 1.3
                v.synthesize(text, wf, length_scale=1 / speed)
        buf.seek(0)
        sr, data = wavfile.read(buf)
        x = data.astype(float) / 32768.0
        if x.ndim > 1:
            x = x.mean(1)
        fr = Fraction(SR, sr).limit_denominator(1000)
        return signal.resample_poly(x, fr.numerator, fr.denominator)


def fake_speech(text: str, speed: float, spk: str) -> np.ndarray:
    """Для проверки без Piper: слоги из импульсного тона через «формантные» фильтры."""
    syl = max(1, len(re.findall(r"[аеёиоуыэюя]", text.lower())))
    dur = syl * 0.17 / speed
    n = int(dur * SR)
    t = _t(n)
    f0 = {"irina": 210, "denis": 125, "dmitri": 110, "ruslan": 95}[spk] * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t))
    ph = np.cumsum(f0) / SR
    src = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)
    src = src + 0.05 * np.random.default_rng(len(text)).standard_normal(n)
    out = np.zeros(n)
    for fc, bw in ((600, 120), (1200, 150), (2500, 250)):
        b, a = signal.iirpeak(fc, fc / bw, fs=SR)
        out += signal.lfilter(b, a, src)
    env = np.clip(np.sin(np.pi * t / (dur / syl)), 0, 1) ** 0.6
    return out * env / (np.abs(out).max() or 1) * 0.5


# ------------------------------------------------------------------ сборка анекдота
def tts_text(s: str) -> str:
    s = s.replace("«", "").replace("»", "").replace('"', "").replace("…", "...").replace(" — ", ", ")
    return s.lower()


def render_line(tts: TTS, voice: str, text: str, seed: int, bleeps: list | None = None) -> np.ndarray:
    """Реплика: синтез (мат — «пипом»), эффект голоса, выравнивание громкости. Возвращает стерео;
    в bleeps дописывает, с какого сэмпла реплики звучит каждый «пип»."""
    P = PRESETS[voice]
    parts, marks, pos = [], [], 0
    for m in jokes.CENSOR.finditer(text):
        if text[pos:m.start()].strip(" ,"):
            parts.append(("say", text[pos:m.start()]))
        parts.append(("bleep", m.group(0)))
        pos = m.end()
    if text[pos:].strip(" ,.!?"):
        parts.append(("say", text[pos:]))
    chunks = []
    for kind, s in parts:
        if kind == "say":
            x = tts.say(P["voice"], tts_text(s), P["speed"])
            chunks.append(trim_tail(x, -50))
        else:
            b = bleep(s)
            marks.append((sum(len(c) for c in chunks), b))
            chunks.append(np.zeros(len(b)))
    x = np.concatenate(chunks) if chunks else np.zeros(int(0.2 * SR))
    x = pitch(x, P["pitch"])
    y = P["fx"](x, seed)
    y = as_stereo(np.asarray(y, float))
    y = level(trim_tail(y), -19.0)
    lead = int(P.get("lead", 0.0) * SR)        # эффект, который добавляет звук перед словами
    for i, b in marks:                         # «пип» — чистый, поверх эффекта, громкость речи
        i += lead
        if bleeps is not None:
            bleeps.append(i)
        b = level(b, -21.0)
        if i < len(y):
            m = min(len(b), len(y) - i)
            y[i:i + m] = stereo(b[:m])
    return y


def render_joke(tts: TTS, j: dict, seed: int, keep_lines: bool = False, bleeps: list | None = None):
    lines = j["lines"]
    spoken = [k for k, (v, _) in enumerate(lines) if v not in jokes.SPECIAL]
    last = spoken[-1] if spoken else -1
    out, line_audio, prev = [], [], None
    for k, (v, text) in enumerate(lines):
        if v == "пауза":
            out.append(np.zeros((int(float(text) * SR), 2)))
            prev = v
            continue
        if prev not in (None, "пауза"):
            out.append(np.zeros((int((0.34 if k == last else 0.22) * SR), 2)))
        if v == "звук":
            out.append(stereo(level(STINGS[text](), -20.0)))
        else:
            here = []
            y = render_line(tts, v, text, seed * 10 + k, here)
            if bleeps is not None:
                start = sum(len(c) for c in out)
                bleeps += [(start + i) / SR for i in here]
            out.append(y)
            if keep_lines:
                line_audio.append((v, text, y))
        prev = v
    if j["end"] != "нет":
        out.append(np.zeros((int(0.12 * SR), 2)))
        out.append(stereo(level(STINGS[j["end"]](), -20.5)))
    x = np.concatenate(out)
    p = np.abs(x).max() or 1.0
    x = x / p * min(p, 0.95)
    return x, line_audio


def write_ogg(x: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                    "-c:a", "libopus", "-b:a", "80k", str(path)],
                   input=x.astype(np.float32).tobytes(), check=True)


# ------------------------------------------------------------------ проверка разборчивости
def _norm(s: str) -> str:
    s = jokes.CENSOR.sub(" ", s.lower().replace("ё", "е"))
    return re.sub(r"[^а-яa-z0-9]+", "", s)


def cer(ref: str, hyp: str) -> float:
    a, b = _norm(ref), _norm(hyp)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for k, cb in enumerate(b, 1):
            cur[k] = min(prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + (ca != cb))
        prev = cur
    return prev[-1] / len(a)


class Checker:
    def __init__(self, model="small"):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(model, device="cpu", compute_type="int8")

    def heard(self, x: np.ndarray) -> str:
        mono = x.mean(1) if x.ndim == 2 else x
        a = signal.resample_poly(mono, 160, 441).astype(np.float32)
        segs, _ = self.m.transcribe(a, language="ru", beam_size=1, vad_filter=False)
        return " ".join(s.text.strip() for s in segs)


# ------------------------------------------------------------------ точка входа
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default=str(Path.home() / ".cache" / "piper-voices"))
    ap.add_argument("--out", default=str(jokes.ASSETS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fake-tts", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / "index.json"
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        idx = {}
    all_j = list(jokes.load())
    ids = {j["id"] for j in all_j}
    only = {s for s in args.only.split(",") if s}
    todo = [j for j in all_j if (not only or j["id"] in only)
            and (args.force or idx.get(j["id"], {}).get("hash") != jokes.joke_hash(j)
                 or not (out / idx.get(j["id"], {}).get("file", "-")).exists())]
    for gone in sorted(set(idx) - ids):                     # анекдот удалён из yaml — убрать и файл
        (out / idx[gone]["file"]).unlink(missing_ok=True)
        del idx[gone]
    print(f"анекдотов: {len(all_j)}, озвучить: {len(todo)}")

    tts = TTS(Path(args.voices), fake=args.fake_tts)
    tts.ensure()
    checker = Checker() if args.check else None
    check_path = out / "check.json"
    try:
        report = json.loads(check_path.read_text(encoding="utf-8")) if checker else {}
    except (OSError, ValueError):
        report = {}

    for n, j in enumerate(todo, 1):
        seed = int(jokes.joke_hash(j)[:6], 16)
        bl = []
        x, lines = render_joke(tts, j, seed, keep_lines=checker is not None, bleeps=bl)
        fn = f"{j['id']}.ogg"
        write_ogg(x, out / fn)
        idx[j["id"]] = {"file": fn, "hash": jokes.joke_hash(j), "dur": round(len(x) / SR, 2),
                        "bleep": jokes.has_bleep(j), "bleep_at": round(min(bl), 2) if bl else None,
                        "kind": j["kind"], "voices": sorted({v for v, _ in j["lines"]
                                                                       if v not in jokes.SPECIAL}),
                        "text": jokes.spoken_text(j)}
        msg = f"[{n}/{len(todo)}] {j['id']}: {len(x) / SR:.1f} с"
        if checker:
            rep = []
            for v, text, y in lines:
                h = checker.heard(y)
                rep.append({"voice": v, "text": text, "heard": h, "cer": round(cer(text, h), 3)})
            report[j["id"]] = rep
            msg += "  CER " + " ".join(f"{r['voice']}={r['cer']:.2f}" for r in rep)
        print(msg, flush=True)
        if n % 10 == 0:                                       # не терять сделанное при сбое
            idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")

    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    if checker:
        report = {k: v for k, v in report.items() if k in ids}
        check_path.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        by_voice = {}
        for rep in report.values():
            for r in rep:
                by_voice.setdefault(r["voice"], []).append(r["cer"])
        print("\nРазборчивость по голосам (CER: 0 — всё распознано, 1 — ничего):")
        for v, cs in sorted(by_voice.items(), key=lambda kv: np.mean(kv[1])):
            print(f"  {v:12s} {np.mean(cs):.2f}  (реплик: {len(cs)})")
    total = sum(e["dur"] for e in idx.values())
    print(f"готово: {len(idx)} файлов, {total / 60:.1f} мин озвучки")


if __name__ == "__main__":
    main()
