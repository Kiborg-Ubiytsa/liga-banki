"""Звук ролика: исходный синтез из spiders_short.py (бит, 808, удары, вжухи, сердцебиение,
финальный аккорд) + фирменные звуки «Лиги Банки»:

  * джингл — 4 ноты (тоника, малая терция, квинта, октава) с ударом на последней; мелодия и ритм
    постоянны, тембр меняется (pluck / brass / marimba), тональность — по ролику;
  * «чпок» крышки банки — открывает каждый ролик и звучит при сбросе пауков;
  * комикс-удары под «БАМ!» и фирменные звуки приёмов;
  * события сезона: премьера — лязг новой крышки, скрип резьбы и «чпок»; финал — дробь литавр,
    фанфара (та же фраза джингла, гармонизованная, с мажорным финалом), тарелка, гул трибун, салют.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.io import wavfile

from . import themes
from .brand import SCALES

SR = 44100
FPS = 30
_rng = np.random.default_rng(11)


def _t(n):
    return np.arange(n) / SR


def noise(n):
    return _rng.standard_normal(n)


def bfilt(x, kind, f, order=2):
    sos = signal.butter(order, f, kind, fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def kick(f0=160, f1=42, dur=0.45, tau=0.11, drive=2.0, click=0.4):
    n = int(dur * SR)
    t = _t(n)
    f = f1 + (f0 - f1) * np.exp(-t / 0.035)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / tau)
    m = min(n, 240)
    x[:m] += click * noise(m) * np.linspace(1, 0, m)
    return np.tanh(drive * x) / np.tanh(drive)


def b808(freq, dur, f_from=None):
    n = int(dur * SR)
    t = _t(n)
    f = np.full(n, freq) if f_from is None else freq + (f_from - freq) * np.exp(-t / 0.05)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.minimum(1, t / 0.004) * np.exp(-t / 0.6)
    x = np.tanh(3.0 * x * env) * 0.8
    tail = int(0.03 * SR)
    x[-tail:] *= np.linspace(1, 0, tail)
    return x


def hat(open_=False):
    n = int((0.4 if open_ else 0.07) * SR)
    x = bfilt(noise(n), "highpass", 7000, 4) * np.exp(-_t(n) / (0.1 if open_ else 0.016))
    return x * 0.5


def clap():
    n = int(0.45 * SR)
    x = np.zeros(n)
    for k, d in enumerate((0, 0.012, 0.024)):
        i = int(d * SR)
        m = n - i
        x[i:] += noise(m) * np.exp(-np.arange(m) / SR / (0.007 if k < 2 else 0.11))
    return bfilt(x, "bandpass", [900, 4000]) * 0.9


def sweep(x, fc_fn, width=0.6):
    n = len(x)
    out = np.zeros(n)
    B = 256
    zi = None
    for b in range(0, n, B):
        fc = fc_fn(b / n)
        lo, hi = max(40, fc * (1 - width)), min(SR / 2 - 500, fc * (1 + width))
        sos = signal.butter(2, [lo, hi], "bandpass", fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2))
        out[b:b + B], zi = signal.sosfilt(sos, x[b:b + B], zi=zi)
    return out


def whoosh(dur=0.7, f0=300, f1=5000, peak=0.65):
    n = int(dur * SR)
    p = np.linspace(0, 1, n)
    x = sweep(noise(n), lambda q: f0 * (f1 / f0) ** q)
    env = np.where(p < peak, (p / peak) ** 2, ((1 - p) / (1 - peak)) ** 1.5)
    return x * env * 1.6


def impact(big=False):
    dur = 2.2 if big else 1.0
    n = int(dur * SR)
    t = _t(n)
    x = kick(130, 28, dur, 0.5 if big else 0.22, 3.0, 0.8)
    x += bfilt(noise(n), "lowpass", 2500) * np.exp(-t / (0.3 if big else 0.12)) * 0.5
    if big:
        x += np.sin(2 * np.pi * 36 * t) * np.exp(-t / 1.0) * 0.6
    return x


# ------------------------------------------------------------------ мем-звуки (свои, синтезированные)
# Узнаваемые по жанру, но собранные с нуля: чужие мем-клипы (нарезки из фильмов и песен) ловят Content ID.
def airhorn(blasts=3):
    """Эйрхорн «как на турнирах»: три гудка пилой с лёгкой расстройкой, последний длиннее."""
    out = []
    for k in range(blasts):
        dur = 0.16 if k < blasts - 1 else 0.6
        m = int(dur * SR)
        t = _t(m)
        f = 466.0 * (1 + 0.012 * np.sin(2 * np.pi * 6 * t))
        x = sum(((2 * ((ff * t) % 1) - 1) for ff in (f, f * 1.006, f * 0.994, f * 2.0)))
        x = bfilt(x, "bandpass", [300, 4200]) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.04)
        out.append(np.tanh(1.6 * x / (np.abs(x).max() or 1)))
        out.append(np.zeros(int(0.05 * SR)))
    return np.concatenate(out) * 0.8


def vine_boom():
    """Глухой «бум» с хвостом — для «вот это поворот»."""
    n = int(1.4 * SR)
    t = _t(n)
    f = 55 + 70 * np.exp(-t / 0.05)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.55)
    x += 0.5 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR) * np.exp(-t / 0.25)
    x += bfilt(noise(n), "lowpass", 900) * np.exp(-t / 0.04) * 0.6
    return reverb(np.tanh(1.8 * x), decay=1.2, mix=0.35)


def record_scratch():
    """Скретч пластинки — «стоп-кадр, да, это я»."""
    n = int(0.42 * SR)
    t = _t(n)
    rate = np.interp(t, [0, 0.12, 0.2, 0.32, 0.42], [1.0, 2.6, -1.8, 2.2, 0.2])
    ph = np.cumsum(rate) / SR
    x = bfilt(noise(n), "bandpass", [600, 5000]) * (0.5 + 0.5 * np.sin(2 * np.pi * 40 * ph))
    x += 0.6 * np.sin(2 * np.pi * 300 * np.cumsum(np.abs(rate)) / SR)
    return x * np.minimum(1, t / 0.01) * np.minimum(1, (0.42 - t) / 0.03) * 0.7


def error_buzz():
    """«Ошибка!» — два низких гудка."""
    out = []
    for f in (180.0, 140.0):
        m = int(0.22 * SR)
        t = _t(m)
        x = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sin(2 * np.pi * f * 2 * t) * 0.3
        out += [bfilt(x, "lowpass", 2400) * np.minimum(1, (0.22 - t) / 0.02), np.zeros(int(0.04 * SR))]
    return np.concatenate(out) * 0.7


def squelch(dur=0.2):
    """Мокрый «чвяк» (gore): шум с падающей полосой и бульканьем."""
    n = int(dur * SR)
    t = _t(n)
    x = noise(n) * np.exp(-t / (dur * 0.35))
    fc = 1800 * np.exp(-t / (dur * 0.4)) + 250
    out = np.zeros(n)
    for k in range(0, n, 512):                    # полоса скользит вниз блоками
        seg = x[k:k + 512]
        out[k:k + len(seg)] = bfilt(seg, "bandpass", [max(80, fc[k] * 0.6), fc[k] * 1.4], 2)
    out += 0.4 * np.sin(2 * np.pi * (120 + 300 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.06)
    return np.tanh(2.0 * out / (np.abs(out).max() or 1)) * 0.8


MEMES = {"airhorn": (airhorn, 0.42), "boom": (vine_boom, 0.7), "scratch": (record_scratch, 0.55),
         "error": (error_buzz, 0.4)}


def crunch():
    n = int(0.16 * SR)
    x = np.zeros(n)
    for _ in range(6):
        i = _rng.integers(0, int(0.1 * SR))
        m = int(_rng.uniform(0.004, 0.014) * SR)
        g = noise(m) * np.hanning(m)
        x[i:i + m] += np.round(g * 4) / 4
    return bfilt(x, "bandpass", [1200, 6000]) * 0.8


def heartbeat():
    lub = bfilt(kick(75, 38, 0.3, 0.07, 1.5, 0.0), "lowpass", 220)
    dub = bfilt(kick(70, 36, 0.3, 0.06, 1.5, 0.0), "lowpass", 220) * 0.7
    out = np.zeros(int(0.5 * SR))
    out[:len(lub)] += lub
    i = int(0.17 * SR)
    out[i:i + len(dub)] += dub[:len(out) - i]
    return out * 1.4


def bell(f, dur=3.0):
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for k, a, tau in ((1, 1, 1.8), (2.0, 0.5, 1.1), (2.76, 0.35, 0.7), (5.4, 0.2, 0.35),
                      (8.9, 0.1, 0.18)):
        x += a * np.sin(2 * np.pi * f * k * t) * np.exp(-t / tau)
    return x * np.minimum(1, t / 0.002) * 0.3


def pad(freqs, dur, attack=1.2, release=2.5):
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for f in freqs:
        for det in (-0.004, 0, 0.0045):
            ff = f * (1 + det)
            for h in range(1, 9):
                if ff * h > 6000:
                    break
                x += np.sin(2 * np.pi * ff * h * t + _rng.uniform(0, 6.28)) / h
    x = bfilt(x, "lowpass", 1600)
    env = np.minimum(1, t / attack) * np.minimum(1, (dur - t) / release)
    return x * env / (len(freqs) * 3) * 1.2


def reverb(x, decay=1.8, mix=0.3, seed=0):
    r = np.random.default_rng(seed)
    n = int(decay * SR)
    t = _t(n)
    ir = r.standard_normal(n) * np.exp(-t / (decay / 6.9))
    ir = bfilt(ir, "lowpass", 5000)
    ir /= np.sqrt((ir ** 2).sum())
    wet = signal.fftconvolve(x, ir)[:len(x)]
    return x * (1 - mix) + wet * mix * 2.5


def ding(f, dur=0.5):
    """Короткий колокольчик без щелчка на обрыве (лайк, подписка)."""
    x = bell(f, dur)
    return x * np.linspace(1, 0, len(x)) ** 2


def place(buf, t, x, g=1.0):
    i = int(round(t * SR))
    if i < 0 or i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    buf[i:j] += x[:j - i] * g


# ------------------------------------------------------------------ фирменные звуки
def _note(f, dur, timbre):
    n = int(dur * SR)
    t = _t(n)
    if timbre == "brass":
        x = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 9))
        x = bfilt(x, "lowpass", 2600) * np.minimum(1, t / 0.025) * np.exp(-t / 0.55)
    elif timbre == "marimba":
        x = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t / 0.05)) \
            * np.exp(-t / 0.28)
    elif timbre == "musicbox":                 # музыкальная шкатулка: звонко и долго
        x = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2 * t) * np.exp(-t / 0.25)
             + 0.25 * np.sin(2 * np.pi * f * 5.04 * t) * np.exp(-t / 0.08)) * np.exp(-t / 0.9)
    elif timbre == "organ":                    # орган: регистры 16', 8', 4', 2 2/3', 2'
        x = sum(a * np.sin(2 * np.pi * f * h * t) for h, a in ((0.5, 0.5), (1, 1.0), (2, 0.6), (3, 0.35), (4, 0.3)))
        x = x * (1 + 0.12 * np.sin(2 * np.pi * 6.2 * t)) * np.minimum(1, t / 0.03) * np.exp(-t / 1.2) * 0.55
    elif timbre == "bones":                    # «ксилофон из костей»: сухо и деревянно
        x = (np.sin(2 * np.pi * f * t) + 0.6 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t / 0.03)
             + 0.3 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t / 0.012)) * np.exp(-t / 0.12)
        x[:200] += noise(200) * np.linspace(0.4, 0, 200)
    elif timbre in ("square", "pulse", "triangle"):   # приставочные тембры (8 бит)
        ph = (f * t) % 1.0
        if timbre == "square":
            x = np.where(ph < 0.5, 1.0, -1.0) * 0.42
        elif timbre == "pulse":
            x = np.where(ph < 0.25, 0.75, -0.25) * 0.6
        else:
            x = (2 * np.abs(2 * ph - 1) - 1) * 0.8
        x = bfilt(x, "lowpass", 7500) * np.exp(-t / 0.5)
    elif timbre == "pizz":                     # пиццикато струнных: щипок с «корпусом»
        x = sum(np.sin(2 * np.pi * f * h * t + h) * np.exp(-t * (7 + 5 * h)) / h ** 1.1 for h in range(1, 8))
        x = bfilt(x, "lowpass", 3200) + 0.25 * np.sin(2 * np.pi * f * 0.5 * t) * np.exp(-t / 0.06)
    elif timbre == "horn":                     # валторна: мягкая атака, тёплые обертоны, лёгкое вибрато
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1, t / 0.25)
        ph = 2 * np.pi * f * np.cumsum(vib) / SR
        x = sum(np.sin(ph * h) / h ** 1.5 for h in range(1, 8))
        x = bfilt(x, "lowpass", 1700) * np.minimum(1, t / 0.06) * np.exp(-t / 0.9) * 1.1
    elif timbre == "celesta":                  # челеста: «волшебный» колокольчик
        x = (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * f * 2 * t) * np.exp(-t / 0.3)
             + 0.2 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-t / 0.1)) * np.exp(-t / 0.75)
    elif timbre == "koto":                     # кото: яркий щипок с лёгким «подтягом» высоты
        bend = 1 + 0.012 * np.exp(-t / 0.05)
        ph = 2 * np.pi * f * np.cumsum(bend) / SR
        x = sum(np.sin(ph * h + 0.3 * h) * np.exp(-t * (2.5 + 3.2 * h)) / h ** 0.9 for h in range(1, 9))
        x = bfilt(x, "highpass", 180) * 0.9
    elif timbre == "guitar":                   # перегруженная гитара: квинтаккорд, как в опенинге
        x = sum(sum(np.sin(2 * np.pi * f * r * h * t) / h for h in range(1, 7)) for r in (1.0, 1.4983, 2.0))
        x = np.tanh(3.2 * x / 3) * np.exp(-t / 0.45) * np.minimum(1, t / 0.008)
        x = bfilt(x, "lowpass", 3800) * 0.55
    else:   # pluck
        x = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * (3 + 4 * h)) / h for h in range(1, 7))
    return x * np.minimum(1, t / 0.003)


def taiko(f=62.0, dur=0.9):
    """Барабан тайко: низкий удар мембраны с «шлепком» палочки."""
    n = int(dur * SR)
    t = _t(n)
    ph = 2 * np.pi * np.cumsum(f * (1 + 0.6 * np.exp(-t / 0.03))) / SR
    x = (np.sin(ph) + 0.35 * np.sin(1.58 * ph)) * np.exp(-t / 0.28)
    x[:400] += bfilt(noise(400), "bandpass", [200, 1800]) * np.linspace(0.9, 0, 400)
    return np.tanh(1.6 * x) * 0.8


def lid_pop():
    """«Чпок» крышки банки + стеклянный «дзынь»."""
    n = int(0.18 * SR)
    t = _t(n)
    f = 250 + 950 * np.exp(-t / 0.018)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.04)
    x[:120] += noise(120) * np.linspace(1, 0, 120) * 0.8
    out = np.zeros(int(0.9 * SR))
    out[:n] += x
    place(out, 0.03, bell(2600, 0.8) * 0.5)
    return out


def jingle(root, timbre="pluck", lid=None):
    """Фирменная фраза: тоника → малая терция → квинта → октава (с ударом). ≈0,9 с."""
    times = (0.0, 0.11, 0.22, 0.36)
    semis = (0, 3, 7, 12)
    durs = (0.2, 0.2, 0.2, 0.7)
    out = np.zeros(int(1.2 * SR))
    for tt, s, d in zip(times, semis, durs):
        place(out, tt + 0.05, _note(root * 2 ** (s / 12), d, timbre), 0.55 if s < 12 else 0.8)
    place(out, 0.0, lid if lid is not None else lid_pop(), 0.6)
    place(out, 0.41, kick(110, 40, 0.5, 0.15, 2.0, 0.3), 0.7)
    return out


# ------------------------------------------------------------------ события сезона: премьера и финал
def timpani(f=73.4, dur=1.4):
    n = int(dur * SR)
    t = _t(n)
    ff = f * (1 + 0.12 * np.exp(-t / 0.04))
    x = np.sin(2 * np.pi * np.cumsum(ff) / SR) * np.exp(-t / 0.55)
    x += 0.45 * np.sin(2 * np.pi * f * 1.5 * t + 1) * np.exp(-t / 0.35)
    x += 0.25 * np.sin(2 * np.pi * f * 1.98 * t + 2) * np.exp(-t / 0.25)
    m = min(n, 400)
    x[:m] += bfilt(noise(m), "lowpass", 1500) * np.linspace(0.8, 0, m)
    return x * np.minimum(1, t / 0.002) * 0.9


def drumroll(dur=0.3, f=73.4):
    """Дробь литавр с крещендо — подводка к удару «ФИНАЛ»."""
    out = np.zeros(int((dur + 1.4) * SR))
    t = 0.0
    while t < dur:
        q = t / dur
        place(out, t, timpani(f, 1.0), 0.18 + 0.6 * q ** 1.4)
        t += 0.028 + 0.012 * (1 - q)
    return out


def cymbal(dur=3.2):
    n = int(dur * SR)
    t = _t(n)
    x = bfilt(noise(n), "highpass", 3200, 2) * np.exp(-t / (dur / 4.5))
    for f, a in ((3150, 0.6), (4270, 0.5), (5830, 0.4), (7120, 0.3), (2380, 0.35)):
        x += a * 0.25 * np.sin(2 * np.pi * f * t + f) * np.exp(-t / (dur / 3.5))
    x[:600] += noise(600) * np.linspace(1.2, 0, 600)
    return x * 0.55


def event_fanfare(root, timbre="brass", major=True):
    """Фирменная фраза джингла, гармонизованная квинтами и октавами; на последней ноте — мажорный
    (в тематическом сезоне — тембр темы) аккорд с долгим звучанием."""
    out = np.zeros(int(2.8 * SR))
    times = (0.0, 0.12, 0.24, 0.40)
    semis = (0, 3, 7, 12)
    for tt, sm, d in zip(times[:3], semis[:3], (0.22, 0.22, 0.22)):
        for h, g in ((0, 0.5), (7, 0.3), (-12, 0.3)):
            place(out, tt, _note(root * 2 ** ((sm + h) / 12), d, timbre), g)
    chord = (0, 4, 7, 12, 16, 19) if major else (0, 3, 7, 12, 15, 19)
    t_last = times[3]
    n = int(2.2 * SR)
    tl = _t(n)
    sus = np.zeros(n)
    for c in chord:
        f = root * 2 ** ((12 + c - 12) / 12)
        for det in (-0.003, 0.003):
            sus += sum(np.sin(2 * np.pi * f * (1 + det) * h * tl + h) / h ** 1.3 for h in range(1, 7))
    sus = bfilt(sus, "lowpass", 3400) * np.minimum(1, tl / 0.03) * np.exp(-tl / 1.4) / len(chord) * 0.9
    sus *= 1 + 0.06 * np.sin(2 * np.pi * 5.5 * tl) * np.minimum(1, tl / 0.5)
    place(out, t_last, sus, 1.0)
    for c in (0, 12):
        place(out, t_last, _note(root * 2 ** (c / 12), 1.4, timbre), 0.55)
    place(out, 0.0, timpani(root / 4, 1.2), 0.6)
    place(out, t_last, timpani(root / 4, 1.6), 0.9)
    return out


def crowd(dur=3.0, seed=7, claps=True):
    """Гул трибун: полосовой шум с «гомоном» и редкими хлопками; быстро набирается, медленно стихает."""
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for lo, hi, g in ((300, 900, 0.9), (700, 2000, 0.7), (1500, 3800, 0.35)):
        am = bfilt(r.standard_normal(n), "lowpass", 7) * 9
        x += bfilt(r.standard_normal(n), "bandpass", [lo, hi]) * (0.75 + 0.25 * np.tanh(am)) * g
    if claps:
        k = 0
        while k < 90:
            place(x, r.uniform(0.05, dur * 0.85), clap() * r.uniform(0.15, 0.4))
            k += 1
    env = np.minimum(1, t / 0.35) * np.clip((dur - t) / (dur * 0.6), 0, 1) ** 1.5
    return x * env * 0.5


def firework():
    """Салют: тонкий свист вверх (0,35 с) → хлопок → треск. Хлопок — на 0,35 с от начала."""
    out = np.zeros(int(1.8 * SR))
    m = int(0.35 * SR)
    tm = _t(m)
    f = 1300 + 1500 * (tm / 0.35) ** 1.5
    place(out, 0, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1, tm / 0.05) * 0.12)
    place(out, 0.35, impact(False), 0.5)
    place(out, 0.35, bfilt(noise(int(0.25 * SR)), "lowpass", 3000) * np.exp(-_t(int(0.25 * SR)) / 0.05), 0.8)
    r = np.random.default_rng(9)
    for _ in range(70):
        q = r.uniform(0.0, 1.0) ** 0.6
        k = int(0.004 * SR)
        place(out, 0.45 + q * 1.0, noise(k) * np.hanning(k) * (1 - q) * r.uniform(0.3, 1.0), 0.6)
    return out


def lid_clank():
    """Новая металлическая крышка плашмя падает на банку."""
    n = int(1.4 * SR)
    t = _t(n)
    x = np.zeros(n)
    for f, a, tau in ((523, 1.0, 0.5), (1211, 0.6, 0.35), (1893, 0.45, 0.25), (2831, 0.3, 0.18),
                      (3977, 0.2, 0.1)):
        x += a * np.sin(2 * np.pi * f * t + f) * np.exp(-t / tau)
    x *= np.minimum(1, t / 0.001) * 0.35
    x[:800] += bfilt(noise(800), "bandpass", [800, 6000]) * np.linspace(1, 0, 800)
    place(x, 0.0, impact(False), 0.6)
    return x


def thread_twist(dur=0.45):
    """Крышку откручивают: скрип и щелчки резьбы."""
    out = np.zeros(int((dur + 0.3) * SR))
    place(out, 0, creak(dur, seed=6), 0.7)
    for k in range(7):
        m = int(0.012 * SR)
        place(out, 0.03 + k * dur / 7, bfilt(noise(m), "bandpass", [2000, 7000]) * np.hanning(m), 0.5)
    return out


def sparkle(root):
    """Восходящее арпеджио колокольчиков — «новое начинается»."""
    out = np.zeros(int(2.6 * SR))
    for k, sm in enumerate((0, 7, 12, 16, 19, 24)):
        place(out, 0.055 * k, bell(root * 4 * 2 ** (sm / 12), 1.6), 0.5)
    return out


# ------------------------------------------------------------------ звуки тематических сезонов
def creak(dur=0.55, seed=4):
    """Скрип крышки (как у старого сундука): «прилипание–срыв» с меняющейся частотой."""
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    out = np.zeros(n + int(0.05 * SR))
    t = 0.0
    while t < dur:
        q = t / dur
        rate = 35 + 140 * np.sin(np.pi * q) ** 1.5
        i = int(t * SR)
        out[i] += r.uniform(0.6, 1.0)
        t += 1 / rate * r.uniform(0.85, 1.15)
    out = bfilt(out, "bandpass", [500, 2600]) * 6
    out = out + 0.5 * bfilt(out, "bandpass", [1400, 1700])
    env = np.minimum(1, _t(len(out)) / 0.04) * np.minimum(1, (len(out) / SR - _t(len(out))) / 0.08)
    return out * env


def lid_creak():
    """Скрип, а потом фирменный «чпок»."""
    c = creak()
    out = np.zeros(len(c) + int(0.9 * SR))
    out[:len(c)] += c * 0.6
    place(out, len(c) / SR - 0.05, lid_pop(), 1.0)
    return out


def theremin(root, semis, dur):
    """Терменвокс: плавные глиссандо между нотами, вибрато нарастает."""
    n = int(dur * SR)
    t = _t(n)
    seg = n // len(semis)
    target = np.repeat([root * 2 ** (s / 12) for s in semis], seg)
    target = np.r_[target, np.full(n - len(target), target[-1])]
    f = signal.lfilter([0.0006], [1, -0.9994], target, zi=[target[0] * 0.9994])[0]
    f = f * (1 + 0.009 * np.minimum(1, t / 0.6) * np.sin(2 * np.pi * 5.6 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)
    env = np.minimum(1, t / 0.18) * np.minimum(1, (dur - t) / 0.45)
    return x * env * 0.5


def toll(f, dur=5.0):
    """Удар низкого колокола."""
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for k, a, tau in ((0.5, 0.8, 3.5), (1, 1.0, 2.6), (1.19, 0.5, 1.6), (1.5, 0.35, 1.2), (2.0, 0.4, 1.0),
                      (2.5, 0.2, 0.6), (3.0, 0.15, 0.4)):
        x += a * np.sin(2 * np.pi * f * k * t + k) * np.exp(-t / tau)
    x[:300] += noise(300) * np.linspace(0.5, 0, 300)
    return x * np.minimum(1, t / 0.002) * 0.3


def wind(n):
    """«Призрачный» ветер: шум с медленно гуляющей полосой."""
    total = n / SR
    return sweep(noise(n), lambda q: 520 + 330 * np.sin(2 * np.pi * q * total / 7.0)
                 + 120 * np.sin(2 * np.pi * q * total / 2.3), 0.25) * 0.9


def organ_pad(freqs, dur, attack=0.8, release=2.5):
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for f in freqs:
        for h, a in ((0.5, 0.45), (1, 1.0), (2, 0.55), (3, 0.3), (4, 0.25), (6, 0.12)):
            x += a * np.sin(2 * np.pi * f * h * t + _rng.uniform(0, 6.28))
    x = bfilt(x, "lowpass", 3200) * (1 + 0.1 * np.sin(2 * np.pi * 5.8 * t))
    env = np.minimum(1, t / attack) * np.minimum(1, (dur - t) / release)
    return x * env / (len(freqs) * 3)


LULLABY = (7, 8, 7, 3, 2, 3, -1, 0)         # «колыбельная» шкатулки: ми–фа–ми–до–си–до–соль#–ля


def crush(x, bits=6, hold=3):
    """«8-битное» звучание: понижение разрядности и частоты дискретизации."""
    y = np.repeat(x[::hold], hold)[:len(x)]
    m = np.abs(y).max() or 1.0
    q = 2 ** (bits - 1)
    return np.round(y / m * q) / q * m


def coin():
    """Монетка: два коротких квадратных писка вверх."""
    out = np.zeros(int(0.4 * SR))
    place(out, 0.0, _note(987.77, 0.07, "square"), 0.8)
    place(out, 0.07, _note(1318.5, 0.3, "square"), 0.8)
    return out


def fanfare(root):
    """Короткая победная фраза квадратной волной (своя мелодия)."""
    out = np.zeros(int(1.6 * SR))
    for tt, sm, d in ((0.0, 0, 0.1), (0.1, 4, 0.1), (0.2, 7, 0.1), (0.3, 12, 0.22), (0.55, 7, 0.1),
                      (0.65, 12, 0.6)):
        place(out, tt, _note(root * 2 ** (sm / 12), d + 0.15, "square"), 0.7)
        place(out, tt, _note(root / 2 * 2 ** (sm / 12), d + 0.15, "triangle"), 0.5)
    return out


def chip_pad(freqs, dur, attack=0.05, release=1.5):
    """Финальный аккорд по-приставочному: быстрое арпеджио по нотам аккорда."""
    n = int(dur * SR)
    out = np.zeros(n)
    step = 0.0625
    k = 0
    tt = 0.0
    while tt < dur - 0.05:
        f = freqs[k % len(freqs)]
        place(out, tt, _note(f * 2, step * 1.2, "square"), 1.0)
        k += 1
        tt += step
    t = _t(n)
    env = np.minimum(1, t / attack) * np.exp(-t / 3.0) * np.minimum(1, (dur - t) / release)
    return out * env * 0.5         # «колыбельная» шкатулки: ми–фа–ми–до–си–до–соль#–ля


# ------------------------------------------------------------------ «Кинопробы»: звуки съёмочной площадки
def projector(n):
    """Стрекот кинопроектора: щелчки грейфера 24 раза в секунду и гул мотора."""
    out = np.zeros(n)
    k = int(0.004 * SR)
    click = bfilt(noise(k), "bandpass", [1200, 5000]) * np.hanning(k)
    step = SR / 24
    i = 0.0
    while i < n - k:
        j = int(i)
        out[j:j + k] += click * (0.7 + 0.3 * _rng.random())
        i += step * (1 + 0.01 * _rng.standard_normal())
    t = _t(n)
    hum = 0.25 * np.sin(2 * np.pi * 100 * t) + 0.12 * np.sin(2 * np.pi * 200 * t)
    return out * 0.6 + hum * 0.15


def braam(root, dur=2.2):
    """«Браам» из трейлеров: низкий медный кластер с перегрузом."""
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    for sm, a in ((0, 1.0), (-12, 0.8), (7, 0.5), (12, 0.35), (3, 0.3)):
        f = root * 2 ** (sm / 12)
        x += a * sum(np.sin(2 * np.pi * f * h * t + h) / h ** 1.2 for h in range(1, 10))
    x = np.tanh(x * 0.9)
    x = bfilt(x, "lowpass", 900) * np.minimum(1, t / 0.05) * np.exp(-t / 1.0)
    return x * 0.55


def clapper_snap():
    """Хлопушка: сухой деревянный щелчок и короткий «тук»."""
    n = int(0.25 * SR)
    t = _t(n)
    x = bfilt(noise(n), "bandpass", [1500, 7000]) * np.exp(-t / 0.008) * 1.4
    x += np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.03) * 0.6
    return x


def shutter_burst(seed=3, dur=1.6):
    """Вспышки фотокамер на красной дорожке: россыпь щелчков затвора."""
    r = np.random.default_rng(seed)
    out = np.zeros(int((dur + 0.1) * SR))
    m = int(0.03 * SR)
    for _ in range(14):
        tt = r.uniform(0, dur)
        sh = bfilt(noise(m), "bandpass", [2000, 8000]) * np.exp(-_t(m) / 0.005)
        place(out, tt, sh, r.uniform(0.3, 0.8))
        place(out, tt + 0.045, sh * 0.6, r.uniform(0.2, 0.5))
    return out


def string_pad(freqs, dur, attack=1.5, release=2.0):
    """Финальный аккорд «струнными»: широкий хорус, медленное вибрато."""
    n = int(dur * SR)
    t = _t(n)
    x = np.zeros(n)
    vib = 1 + 0.003 * np.sin(2 * np.pi * 5.0 * t)
    for f in freqs:
        for det in (-0.006, -0.002, 0.002, 0.006):
            ph = 2 * np.pi * f * (1 + det) * np.cumsum(vib) / SR + _rng.uniform(0, 6.28)
            x += sum(np.sin(ph * h) / h for h in range(1, 7))
    x = bfilt(x, "lowpass", 2400)
    env = np.minimum(1, t / attack) * np.minimum(1, (dur - t) / release)
    return x * env / (len(freqs) * 4) * 1.2


def comic_whap(big=False):
    """Звук комикс-удара: хлопок + «бонк»."""
    n = int((0.28 if big else 0.18) * SR)
    t = _t(n)
    x = bfilt(noise(n), "bandpass", [600, 2600]) * np.exp(-t / 0.05)
    f = 110 + 300 * np.exp(-t / 0.03)
    x += 0.8 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.12 if big else 0.07))
    return x * (1.0 if big else 0.7)


def finisher_sfx(kind):
    if kind == "wrap":                         # шелест обёртки по кругу
        n = int(0.9 * SR)
        return sweep(noise(n), lambda q: 2500 + 2000 * np.sin(q * 14), 0.3) * np.hanning(n) * 0.9
    if kind == "sauce":                        # шипение соуса
        n = int(0.8 * SR)
        return bfilt(noise(n), "bandpass", [3000, 9000]) * np.exp(-_t(n) / 0.35) * 0.8
    if kind == "pancake":                      # шлёп сковородой (двойной удар)
        x = impact(True)
        y = np.zeros(len(x) + int(0.13 * SR))
        y[:len(x)] += x
        y[int(0.13 * SR):] += 0.7 * x
        return y * 0.7
    if kind == "shred":                        # быстрая нарезка
        out = np.zeros(int(0.7 * SR))
        for k in range(5):
            m = int(0.05 * SR)
            tk = _t(m)
            place(out, 0.09 * k, (np.sin(2 * np.pi * 2400 * tk) + 0.5 * noise(m)) * np.exp(-tk / 0.015), 0.5)
        return out
    if kind == "smoothie":                     # блендер: жужжание вниз
        n = int(1.0 * SR)
        t = _t(n)
        f = 600 * np.exp(-t / 0.4) + 80
        buzz = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR))
        return bfilt(buzz, "lowpass", 1800) * np.minimum(1, t / 0.05) * np.exp(-t / 0.5) * 0.45
    return np.zeros(1)


# ------------------------------------------------------------------ озвучка поверх ролика (src/jokes.py)
JOKE_BED = 0.52      # насколько приседают музыка, бит и сердцебиение под речью (≈ −6.5 дБ)
JOKE_SFX = 0.32      # удары и приёмы — меньше (≈ −3.4 дБ): бой должно быть слышно
JOKE_OVER = 2.3      # речь громче приседающей подложки во столько раз по RMS (≈ +7 дБ)


def _smooth(x, sec):
    if sec <= 0:
        return x
    a = np.exp(-1.0 / (sec * SR))
    y = signal.lfilter([1 - a], [1, -a], x)
    return signal.lfilter([1 - a], [1, -a], y[::-1])[::-1]       # без сдвига по времени


def joke_track(segs, n):
    """Озвучка (куски из jokes.plan) на полной длине ролика, огибающие приседания подложки (bed)
    и ударов (sfx), «присутствие» речи (0…1) и границы кусков. Без озвучки микс ровно прежний."""
    if isinstance(segs, dict):
        segs = [segs]
    voice, spans = np.zeros((n, 2)), []
    from .jokes import read_audio
    for J in segs or []:
        try:
            v = read_audio(J["file"], SR).astype(float)
        except Exception as e:                   # нет файла / ffmpeg — этот кусок пропускаем
            print("озвучка:", J.get("id"), e)
            continue
        i0 = int(J["t0"] * SR)
        m = max(0, min(len(v), n - i0))
        if m:
            voice[i0:i0 + m] += v[:m]
            spans.append((i0, i0 + m))
    if not spans:
        return None, 1.0, 1.0, None, []
    for c in range(2):                           # без гула: речь начинается от 90 Гц
        voice[:, c] = bfilt(voice[:, c], "highpass", 90)
    lvl = _smooth(np.abs(voice).mean(1), 0.008)
    pres = np.zeros(n)
    for i0, i1 in spans:
        ref = np.percentile(lvl[i0:i1], 95) + 1e-9
        pres[i0:i1] = np.clip(lvl[i0:i1] / (0.12 * ref), 0, 1)  # 1 — звучит голос, 0 — тишина
    return voice, *duck_envelope(pres), spans


JOKE_HOLD = 0.12     # с: подложка приседает чуть заранее и держится столько после звука (паузы между словами)
JOKE_RELEASE = 0.18  # с: постоянная возврата — после реплики музыка и удары за ≈0.5 с снова на обычном уровне


def duck_envelope(pres):
    """Огибающая приседания по «присутствию» голоса: атака с упреждением (≈0.1 с до слова), удержание
    на короткие паузы между словами, возврат ≈0.5 с. В паузах длиннее ≈0.4 с, между кусками озвучки
    и под тишиной всё остальное звучит на обычном уровне."""
    from scipy.ndimage import maximum_filter1d
    held = maximum_filter1d(pres, int(2 * JOKE_HOLD * SR))     # окно по центру: ±JOKE_HOLD
    a = np.exp(-1.0 / (JOKE_RELEASE * SR))
    rel = signal.lfilter([1 - a], [1, -a], held)               # плавный возврат после звука
    p = np.clip(np.maximum(_smooth(held, 0.015), rel), 0, 1)
    return 1 - JOKE_BED * p, 1 - JOKE_SFX * p, p


def add_voice(mixL, mixR, voice, pres, spans=None):
    """Каждый кусок речи на JOKE_OVER громче подложки в своём месте, но не громче самых громких
    моментов ролика (иначе нормализация по пику сделала бы тише весь ролик). Если так не выходит —
    подложка под этим куском приседает сильнее (до −5 дБ сверх обычного), а не речь тонет."""
    if spans is None:
        nz = np.flatnonzero(np.abs(voice).max(1) > 0)
        spans = [(nz[0], nz[-1] + 1)] if len(nz) else []
    mixL, mixR = mixL.copy(), mixR.copy()
    peak = max(np.abs(mixL).max(), np.abs(mixR).max(), 1e-9)
    for i0, i1 in spans:
        v = voice[i0:i1]
        talk = np.abs(v).mean(1) > 0.02 * (np.abs(v).max() or 1.0)
        if not talk.any():
            continue
        vr = np.sqrt((v[talk] ** 2).mean()) + 1e-9
        v = np.tanh(v / (3.5 * vr)) * 3.5 * vr                   # пики речи мягко прижаты (крест ≈ 11 дБ)
        vr = np.sqrt((v[talk] ** 2).mean()) + 1e-9
        g_peak = 0.9 * peak / (np.abs(v).max() + 1e-9)
        L, R = mixL[i0:i1], mixR[i0:i1]

        def bed_rms(a, b):
            return np.sqrt(((a[talk] ** 2 + b[talk] ** 2) / 2).mean()) + 1e-9

        g = JOKE_OVER * bed_rms(L, R) / vr
        if g > g_peak:
            k = 1 - (1 - max(g_peak / g, 0.56)) * pres[i0:i1]
            L, R = L * k, R * k
            g = min(JOKE_OVER * bed_rms(L, R) / vr, g_peak)
        g = max(g, 1.6 * bed_rms(L, R) / vr)                     # и всё-таки разборчиво
        mixL[i0:i1] = L + g * v[:, 0]
        mixR[i0:i1] = R + g * v[:, 1]
    return mixL, mixR


# ------------------------------------------------------------------ сведение
def build_audio(D, path, params):
    total = D["total"] / FPS
    n = int(total * SR) + SR
    ts = np.arange(n) / SR
    ft = np.arange(D["total"]) / FPS
    fr = D["frames"]
    slow = np.interp(ts, ft, [f["slow"] for f in fr])
    alive = np.interp(ts, ft, [f["alive"] for f in fr])
    act = np.interp(ts, ft, [f["activity"] for f in fr])
    final_t, intro_t = D["final_t"], D["intro_t"]
    notes, chord_k = SCALES.get(params.get("scale", "a_minor"), SCALES["a_minor"])
    M = themes.get(D.get("theme"))["music"]           # аранжировка тематического сезона
    layers = set(M["layers"])
    timbre = params.get("jingle_timbre", "pluck")
    timbre = M["timbres"].get(timbre, timbre)
    jroot = 220.0 * chord_k
    lid = lid_creak() if "creak" in layers else None

    drone, beat, sfx, hb, sk, music, chip = (np.zeros(n) for _ in range(7))
    duck = np.ones(n)

    def add_duck(t, depth=0.6, tau=0.3):
        i = int(t * SR)
        m = n - i
        duck[i:] = np.minimum(duck[i:], 1 - depth * np.exp(-np.arange(m) / SR / tau))

    tension = np.clip((12 - alive) / 11, 0, 1)
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * 0.11 * ts)
    for f, a in ((55, 1.0), (82.41, 0.55), (110, 0.35), (164.8, 0.15)):
        f = f * chord_k
        for h in range(1, 5):
            drone += a / h ** 1.4 * np.sin(2 * np.pi * f * h * ts + h)
    drone = bfilt(drone, "lowpass", 700) * lfo * (0.35 + 0.65 * tension)
    drone += bfilt(noise(n), "bandpass", [80, 500]) * 0.25
    if "wind" in layers:
        drone += wind(n) * (0.5 + 0.3 * np.sin(2 * np.pi * ts / 9.0) ** 2)
    if "projector" in layers:                  # стрекот кинопроектора под всем роликом
        drone += projector(n) * 0.7
    drone *= np.minimum(1, ts / 1.5)

    rate = np.clip(act, 0, 4) * 60
    imp = (_rng.random(n) < rate / SR).astype(float) * _rng.uniform(0.3, 1, n)
    kern = noise(90) * np.exp(-np.arange(90) / 18)
    sk = bfilt(np.convolve(imp, kern)[:n], "bandpass", [2500, 9000]) * (1 - 0.7 * slow)

    bpm = float(params.get("bpm", 140))
    stp = 60 / bpm / 4
    beat_end = final_t - 1.5
    duo_t = next((f / FPS for f, v in D["counter"] if v == 2 and f / FPS > intro_t), beat_end)
    k = 0
    t = intro_t
    while t < beat_end:
        s16, bar = k % 16, k // 16
        hot = t >= duo_t
        if s16 in (0, 10) or (bar % 2 == 1 and s16 == 7):
            place(beat, t, kick(), 0.95)
        if s16 == 8:
            place(beat, t, clap(), 0.6)
        if s16 % 2 == 0 or hot:
            place(beat, t, hat(), 0.35 if s16 % 4 == 2 else 0.22)
        if bar % 4 == 3 and s16 >= 12:
            place(beat, t + stp / 2, hat(), 0.18)
        if s16 == 14 and bar % 2 == 0:
            place(beat, t, hat(True), 0.2)
        if s16 == 0:
            place(beat, t, b808(notes[bar % 4], stp * 9), 0.75)
        if s16 == 10:
            place(beat, t, b808(notes[bar % 4], stp * 5, notes[bar % 4] * 1.5), 0.6)
        # фирменная фраза каждые 8 тактов — в тембре джингла, тихо, поверх бита
        if s16 == 0 and bar % 8 == 4:
            for kk, s in enumerate((0, 3, 7, 12)):
                place(beat, t + kk * stp, _note(jroot * 2 ** (s / 12), stp * 2.5, timbre), 0.22)
        if "arp" in layers and t >= intro_t + 0.5:     # чиптюн-арпеджио по шестнадцатым
            ar = notes[bar % 4] * 8 * 2 ** ((0, 3, 7, 12)[s16 % 4] / 12)
            place(chip, t, _note(ar, stp * 0.9, "square"), 0.45)
        if "ostinato" in layers and t >= intro_t + 0.5:     # остинато струнных, как в трейлере
            semi = (0, 0, 12, 0, 7, 0, 12, 7)[s16 % 8]
            place(chip, t, _note(notes[bar % 4] * 4 * 2 ** (semi / 12), stp * 0.9, "pizz"),
                  0.42 if s16 % 4 == 0 else 0.3)
        if "taiko" in layers and t >= intro_t + 0.5 and bar % 2 == 1 and s16 in (0, 6, 12):   # тайко
            place(beat, t, taiko(), 0.5 if s16 == 0 else 0.36)
        if "riff" in layers and t >= intro_t + 0.5 and bar % 2 == 0 and s16 in (0, 3, 6, 10):   # гитарный рифф
            place(chip, t, _note(notes[bar % 4] * 2, stp * (5 if s16 == 10 else 2.6), "guitar"), 0.3)
        if "lullaby" in layers and s16 == 0 and bar % 8 == 0 and bar > 0:      # шкатулка между фразами
            for kk, s in enumerate(LULLABY):
                place(beat, t + kk * 2 * stp, _note(jroot * 2 * 2 ** (s / 12), stp * 4, "musicbox"), 0.16)
        k += 1
        t += stp
    if "bitcrush" in layers:
        beat = crush(beat, 6, 3)
    beat = beat + chip                     # арпеджио — после биткраша, иначе тихие ноты съедаются
    beat_lp = bfilt(beat, "lowpass", 350)
    beat = beat * (1 - slow) + beat_lp * slow * 0.9

    hb_on = np.array([f.get("hb", False) for f in fr])
    dmin = np.array([f.get("dmin", 9) for f in fr])
    t = intro_t
    while t < final_t:
        fi = int(t * FPS)
        if hb_on[fi]:
            bpm_h = 75 + 70 * (1 - np.clip(dmin[fi] / 1.2, 0, 1))
            place(hb, t, heartbeat(), 0.9)
            t += 60 / bpm_h
        else:
            t += 0.05

    for (t, kind, kw) in D["ev"]:
        if kind == "thud":
            place(sfx, t, kick(110, 55, 0.25, 0.05, 1.5, 0.3), 0.5)
            place(sfx, t, bell(1800, 0.15) * 0.4, 0.4)
        elif kind == "jingle":
            place(music, t, jingle(jroot, timbre, lid), 0.9)
            add_duck(t, 0.5, 0.6)
            if "clapper" in layers and t < 1:
                place(sfx, max(0.0, t - 0.05), clapper_snap(), 0.8)
            if "bells" in layers and t < 1:
                place(music, t + 0.02, toll(jroot / 2), 0.55)
        elif kind == "lid":
            place(sfx, t, lid if lid is not None else lid_pop(), 0.7)
        elif kind == "slam":
            place(sfx, t, impact(False), 0.8)
            add_duck(t)
        elif kind == "slam_big":
            place(sfx, t, impact(True), 0.9)
            place(sfx, t, crunch(), 0.4)
            add_duck(t, 0.8)
            if "theremin" in layers:
                place(music, t + 0.1, theremin(jroot * 2, (0, 8, 7, 6, 0), 1.9), 0.45)
            if "braam" in layers:
                place(music, t, braam(jroot / 4), 0.6)
            if "taiko" in layers:
                place(sfx, t, taiko(55.0, 1.2), 0.9)
                place(sfx, t + 0.18, taiko(70.0, 0.8), 0.6)
        elif kind == "whoosh_in":
            place(sfx, t, whoosh(0.6, 300, 6000, 0.8), 0.5)
        elif kind == "whoosh_out":
            place(sfx, t, whoosh(0.5, 5000, 300, 0.3), 0.45)
        elif kind == "drop":
            place(sfx, t, impact(True), 1.0)
            cr = bfilt(noise(int(2.5 * SR)), "highpass", 4000) * np.exp(-_t(int(2.5 * SR)) / 0.7)
            place(sfx, t, cr, 0.18)
            add_duck(t, 0.7)
        elif kind == "pop" and "coin" in layers:
            place(sfx, t, coin(), 0.16)
        elif kind == "pop":
            m = int(0.08 * SR)
            f = 750 * np.exp(-_t(m) / 0.04) + 300
            place(sfx, t, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-_t(m) / 0.025), 0.25)
        elif kind == "slowin":
            m = int(0.7 * SR)
            f = 900 * np.exp(-_t(m) / 0.18) + 60
            dn = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-_t(m) / 0.35)
            place(sfx, t, dn, 0.25)
            place(sfx, t - 0.15, whoosh(0.7, 4000, 200, 0.25), 0.4)
        elif kind == "hit":
            big, fin = kw["big"], kw["final"]
            place(sfx, t, impact(big or fin), 1.0 if fin else 0.8 if big else 0.5)
            place(sfx, t, crunch(), 0.7 if big else 0.45)
            place(sfx, t + 0.04, crunch(), 0.35)
            add_duck(t, 0.85 if fin else 0.6 if big else 0.3)
            m = int(0.05 * SR)
            place(sfx, t + 0.02, np.sin(2 * np.pi * 1600 * _t(m)) * np.exp(-_t(m) / 0.012), 0.15)
        elif kind == "comic":
            place(sfx, t, comic_whap(kw.get("big", False)), 0.55)
        elif kind == "finisher":
            place(sfx, t + 0.03, finisher_sfx(kw["finisher"]), 0.6)
        elif kind == "vs":
            place(sfx, t, impact(True), 0.85)
            place(sfx, t - 0.3, whoosh(0.5, 400, 7000, 0.85), 0.5)
            add_duck(t, 0.7)
            if "theremin" in layers:
                place(music, t + 0.15, theremin(jroot * 2, (12, 6, 7), 1.8), 0.4)
            if "braam" in layers:
                place(music, t, braam(jroot / 4), 0.55)
            if "taiko" in layers:                     # VS: дробь тайко
                for k2 in range(4):
                    place(sfx, t + 0.12 * k2, taiko(60.0 + 6 * k2, 0.7), 0.55 + 0.1 * k2)
        elif kind == "reveal":
            place(sfx, t, impact(True), 0.7)
            bell_k = chord_k if chord_k >= 0.75 else chord_k * 2
            for k2, f in enumerate((880, 1318.5, 1760)):
                place(music, t + 0.05 + k2 * 0.09, bell(f * bell_k), 0.35)
            add_duck(t, 0.5)
            if "bells" in layers:
                place(music, t, toll(jroot / 2), 0.6)
            if "fanfare" in layers:
                place(music, t + 0.1, fanfare(jroot * 2), 0.5)
            if "shutter" in layers:                   # вспышки фотокамер на звезду
                place(sfx, t + 0.05, shutter_burst(int(t)), 0.45)
        elif kind == "tick":
            place(sfx, t, _note(jroot * 4, 0.12, "marimba"), 0.35)
        elif kind == "boost":                                 # схватил буст
            place(sfx, t, coin(), 0.5)
            place(music, t + 0.05, ding(1567.98, 0.4), 0.2)
        elif kind == "leg_pop":                               # добивание: лапа отлетает
            place(sfx, t, crunch(), 0.55)
            place(sfx, t, squelch(0.18) if kw.get("gore") else comic_whap(False), 0.45 if kw.get("gore") else 0.25)
        elif kind == "tear":                                  # gore: брюшко отрывается
            place(sfx, t, squelch(0.45), 0.7)
            place(sfx, t + 0.02, vine_boom(), 0.35)
        elif kind == "meme" and kw.get("sound") in MEMES:     # свои мем-звуки (см. MEMES)
            fn, g = MEMES[kw["sound"]]
            place(sfx, t, fn(), g)
        # --- призыв (src/cta.py): паук жмёт лайк и подписку ---
        elif kind == "cta_like":
            m = int(0.06 * SR)
            place(sfx, t, np.sin(2 * np.pi * np.cumsum(500 + 900 * _t(m) / 0.06) / SR) * np.exp(-_t(m) / 0.02), 0.3)
            for k2, f in enumerate((1318.5, 1760.0)):
                place(music, t + 0.03 + 0.07 * k2, ding(f, 0.5), 0.22)
        elif kind == "cta_sub":
            m = int(0.05 * SR)
            place(sfx, t, np.sin(2 * np.pi * 900 * _t(m)) * np.exp(-_t(m) / 0.012), 0.3)
            for k2 in range(3):                                     # колокольчик уведомлений
                place(music, t + 0.08 + 0.11 * k2, ding(2093.0 if k2 % 2 == 0 else 1975.5, 0.45), 0.2)
        # --- премьера сезона: крышка ---
        elif kind == "lid_drop":
            place(sfx, t, whoosh(0.35, 5000, 400, 0.4), 0.45)
        elif kind == "lid_slam":
            place(sfx, t, lid_clank(), 0.85)
            if "clapper" in layers:
                place(sfx, max(0.0, t - 0.04), clapper_snap(), 0.8)
            place(sfx, t, impact(True), 0.8)
            place(music, t, jingle(jroot, timbre, lid), 0.9)
            add_duck(t, 0.6, 0.5)
            if "bells" in layers:
                place(music, t + 0.02, toll(jroot / 2), 0.55)
            if "theremin" in layers:
                place(music, t + 0.5, theremin(jroot * 2, (0, 7, 12), 1.0), 0.3)
        elif kind == "lid_twist":
            place(sfx, t, thread_twist(), 0.8)
            place(sfx, t, cymbal(1.2)[::-1][-int(0.45 * SR):] * 0.6, 0.6)
        elif kind == "lid_pop":
            place(sfx, t, lid_pop(), 1.0)
            place(sfx, t, cymbal(2.4), 0.5)
            place(sfx, t, impact(False), 0.6)
            place(sfx, t, whoosh(0.5, 400, 7000, 0.35), 0.5)
            place(music, t + 0.03, sparkle(jroot), 0.5)
            add_duck(t, 0.5, 0.4)
        # --- финал сезона ---
        elif kind == "drumroll":
            place(music, t, drumroll(0.27, jroot / 4 * 1.335), 0.8)
        elif kind == "fanfare":
            big = kw.get("big", False)
            ff = event_fanfare(jroot, M["timbres"].get("brass", "brass"), major=not D.get("theme"))
            if "bitcrush" in layers:                      # 8 бит: фанфара тоже «приставочная»
                ff = crush(ff, 7, 2)
            place(music, t, ff, 1.0 if big else 0.95)
            place(sfx, t, cymbal(3.2), 0.55)
            if not big:
                place(sfx, t, impact(True), 0.9)
            add_duck(t, 0.75, 0.8)
        elif kind == "crowd":
            place(music, t, crowd(kw.get("dur", 3.0), 7 + int(t)), 0.55 if kw.get("big") else 0.45)
        elif kind == "firework":
            place(sfx, t - 0.35, firework(), 0.5)
        elif kind == "crown_land":
            place(sfx, t, bell(1760 * (chord_k if chord_k >= 0.75 else chord_k * 2), 1.4), 0.4)
            place(sfx, t, _note(jroot * 2, 0.3, "marimba"), 0.4)

    m = int(2.6 * SR)
    p = np.linspace(0, 1, m)
    rs = sweep(noise(m), lambda q: 250 * 24 ** q, 0.5) * p ** 2.2 * 1.4
    rs += np.sin(2 * np.pi * np.cumsum(140 * 6 ** p) / SR) * p ** 3 * 0.25
    place(sfx, final_t - 2.6, rs, 0.6)
    chord_semis = M["chord"]
    if D.get("kind") == "final" and not D.get("theme"):       # финал: торжественный мажор
        chord_semis = (0, 7, 12, 16, 19, 24)
    chord = [110.0 * 2 ** (sm / 12) * chord_k for sm in chord_semis]
    padf = {"organ": organ_pad, "chip": chip_pad, "strings": string_pad}.get(M.get("pad"), pad)
    place(music, final_t + 0.05, padf(chord, total - final_t + 0.5, 1.5, 2.0), 0.9)

    sfx_wet = reverb(sfx, 1.6, 0.25, 1)
    beat = reverb(beat, 0.9, 0.12, 2)
    voice, bed_g, sfx_g, pres, spans = joke_track(D.get("voice") or D.get("joke"), n)
    bedL = (0.30 * drone + 0.55 * beat) * duck + 0.75 * hb + 0.10 * sk + 0.6 * reverb(music, 2.5, 0.35, 3)
    bedR = (0.30 * drone + 0.55 * beat) * duck + 0.75 * hb + 0.10 * np.roll(sk, 300) \
        + 0.6 * reverb(music, 2.5, 0.35, 5)
    mixL = bedL * bed_g + 0.9 * sfx_wet * sfx_g
    mixR = bedR * bed_g + 0.9 * reverb(sfx, 1.6, 0.25, 4) * sfx_g
    if voice is not None:
        mixL, mixR = add_voice(mixL, mixR, voice, pres, spans)
    st = np.stack([mixL, mixR], 1)
    st = st[: int(total * SR)]
    fade = int(0.6 * SR)
    st[-fade:] *= np.linspace(1, 0, fade)[:, None]
    st = np.tanh(1.3 * st / np.abs(st).max())
    st = st / np.abs(st).max() * 0.93
    wavfile.write(path, SR, (st * 32767).astype(np.int16))
