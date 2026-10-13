"""Внешность пауков (узоры, аксессуары, корона) и комикс-графика (звёзды, линии действия).

Все функции возвращают списки matplotlib-артистов; координаты мировые (банка радиуса 1),
кроме starburst — он в экранных координатах оверлея (0..1).
"""
from __future__ import annotations

import zlib

import numpy as np
import matplotlib
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Wedge, Arc, Ellipse

from .brand import GEAR_COLORS, GOLD


def contrast(rgb) -> tuple:
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (0.95, 0.92, 0.85) if lum < 0.45 else (0.12, 0.09, 0.07)


def gear_color(sid: str) -> str:
    return GEAR_COLORS[zlib.crc32(sid.encode()) % len(GEAR_COLORS)]


def pattern(kind, a, r, d, n, body, al, lwz):
    """Узор на брюшке (центр a, радиус r, направление головы d, нормаль n)."""
    col = (*contrast(body), 0.85 * al)
    lw = max(0.6, 0.12 * r * lwz)
    out = []
    if kind == "stripes":
        segs = []
        for off in (-0.45, 0.0, 0.45):
            c = a + d * off * r
            h = np.sqrt(1 - off ** 2) * r * 0.78
            segs.append([c - n * h, c + n * h])
        out.append(LineCollection(segs, colors=[col], linewidths=lw, capstyle="round", zorder=10.5))
    elif kind == "dots":
        for p in (a + d * r * 0.35 + n * r * 0.33, a + d * r * 0.35 - n * r * 0.33,
                  a - d * r * 0.25 + n * r * 0.42, a - d * r * 0.25 - n * r * 0.42, a - d * r * 0.6):
            out.append(Circle(p, r * 0.14, fc=col, ec="none", zorder=10.5))
    elif kind == "cross":
        segs = [[a - d * r * 0.6, a + d * r * 0.55],
                [a + d * r * 0.15 - n * r * 0.45, a + d * r * 0.15 + n * r * 0.45]]
        out.append(LineCollection(segs, colors=[(0.97, 0.95, 0.88, 0.9 * al)], linewidths=lw,
                                  capstyle="round", zorder=10.5))
    elif kind == "hourglass":
        t1 = [a + d * r * 0.02, a + d * r * 0.55 + n * r * 0.28, a + d * r * 0.55 - n * r * 0.28]
        t2 = [a - d * r * 0.02, a - d * r * 0.55 + n * r * 0.28, a - d * r * 0.55 - n * r * 0.28]
        for t in (t1, t2):
            out.append(Polygon(t, closed=True, fc=(0.93, 0.18, 0.16, 0.95 * al), ec="none", zorder=10.5))
    elif kind == "zigzag":
        pts = [a + d * r * (0.6 - 1.2 * k / 5) + n * r * (0.3 if k % 2 else -0.3) for k in range(6)]
        out.append(LineCollection([pts], colors=[col], linewidths=lw, capstyle="round",
                                  joinstyle="round", zorder=10.5))
    return out


def gear(kind, sid, c, rc, d, n, head, al, lwz):
    """Аксессуар на головогруди (центр c, радиус rc)."""
    gc = matplotlib.colors.to_rgb(gear_color(sid))
    dark = (0.08, 0.06, 0.05, al)
    hd = np.degrees(head)
    lw = max(0.6, 0.006 * lwz)
    out = []
    if kind == "glasses":
        for s in (-1, 1):
            e = c + d * rc * 0.62 + n * s * rc * 0.36
            out.append(Circle(e, rc * 0.27, fc=(0.7, 0.9, 1.0, 0.35 * al), ec=dark, lw=lw * 1.2, zorder=12.5))
        out.append(LineCollection([[c + d * rc * 0.62 + n * rc * 0.1, c + d * rc * 0.62 - n * rc * 0.1]],
                                  colors=[dark], linewidths=lw, zorder=12.5))
    elif kind == "cap":
        out.append(Wedge(c, rc * 1.02, hd + 90, hd + 270, fc=(*gc, al), ec=dark, lw=lw, zorder=12.5))
        out.append(Wedge(c, rc * 1.45, hd - 55, hd + 55, width=rc * 0.42, fc=(*(np.array(gc) * 0.7), al),
                         ec=dark, lw=lw, zorder=12.4))
    elif kind == "tophat":
        out.append(Circle(c - d * rc * 0.15, rc * 0.95, fc=(0.10, 0.10, 0.12, al), ec=dark, lw=lw, zorder=12.5))
        out.append(Circle(c - d * rc * 0.15, rc * 0.62, fc=(0.16, 0.16, 0.18, al), ec=(*gc, al),
                          lw=lw * 2.2, zorder=12.6))
    elif kind == "headband":
        out.append(Circle(c, rc * 0.92, fc="none", ec=(*gc, al), lw=lw * 2.4, zorder=12.5))
        tail = c - d * rc * 1.0
        out.append(LineCollection([[tail, tail - d * rc * 0.7 + n * rc * 0.35],
                                   [tail, tail - d * rc * 0.8 - n * rc * 0.2]],
                                  colors=[(*gc, al)], linewidths=lw * 1.8, capstyle="round", zorder=12.5))
    elif kind == "bow":
        m = c - d * rc * 1.05
        for s in (-1, 1):
            out.append(Polygon([m, m + n * s * rc * 0.9 + d * rc * 0.35, m + n * s * rc * 0.9 - d * rc * 0.35],
                               closed=True, fc=(*gc, al), ec=dark, lw=lw, zorder=12.5))
        out.append(Circle(m, rc * 0.18, fc=(*gc, al), ec=dark, lw=lw, zorder=12.6))
    elif kind == "chain":
        out.append(Arc(c, rc * 2.3, rc * 2.3, theta1=hd + 120, theta2=hd + 240,
                       ec=(1.0, 0.82, 0.25, al), lw=lw * 2.4, zorder=12.5))
        out.append(Circle(c - d * rc * 1.17, rc * 0.24, fc=(1.0, 0.82, 0.25, al), ec=dark, lw=lw, zorder=12.6))
    elif kind == "headphones":
        for s in (-1, 1):
            out.append(Ellipse(c + n * s * rc * 0.95, rc * 0.55, rc * 0.4, angle=hd, fc=(*gc, al),
                               ec=dark, lw=lw, zorder=12.6))
        band = [c + n * rc * 0.95 + (-d * rc * 0.5) * np.sin(np.pi * t) - n * rc * 1.9 * t for t in np.linspace(0, 1, 12)]
        out.append(LineCollection([band], colors=[dark], linewidths=lw * 2.0, capstyle="round", zorder=12.5))
    elif kind == "mustache":
        tip = c + d * rc * 0.95
        for s in (-1, 1):
            pts = [tip, tip + n * s * rc * 0.45 - d * rc * 0.05, tip + n * s * rc * 0.7 - d * rc * 0.25]
            out.append(LineCollection([pts], colors=[dark], linewidths=lw * 2.6, capstyle="round", zorder=12.5))
    elif kind == "mohawk":
        pts = []
        for k in range(7):
            t = 0.75 - 1.6 * k / 6
            pts.append(c + d * rc * t + n * rc * (0.18 if k % 2 else -0.18))
        out.append(LineCollection([pts], colors=[(*gc, al)], linewidths=lw * 3.0, capstyle="round",
                                  joinstyle="round", zorder=12.5))
    return out


def crown(c, rc, d, n, al, lwz):
    pts = []
    for k in range(10):
        ang = 2 * np.pi * k / 10
        rr = rc * (0.95 if k % 2 == 0 else 0.6)
        pts.append(c + rr * (np.cos(ang) * d + np.sin(ang) * n))
    return [Polygon(pts, closed=True, fc=(1.0, 0.80, 0.20, al), ec=(0.35, 0.22, 0.02, al),
                    lw=max(0.6, 0.006 * lwz), zorder=12.8)]


def starburst(cx, cy, r_px, spikes=12, rot=0.0, jitter=None, w_px=1080, h_px=1920):
    """Звезда «БАМ!» в координатах оверлея (0..1 по обеим осям, учитывая пропорции кадра)."""
    pts = []
    for k in range(spikes * 2):
        ang = np.pi * k / spikes + np.radians(rot)
        rr = r_px * (1.0 if k % 2 == 0 else 0.62)
        if jitter is not None:
            rr *= jitter[k % len(jitter)]
        pts.append((cx + rr * np.cos(ang) / w_px, cy + rr * np.sin(ang) / h_px))
    return pts
