"""Внешность пауков (узоры, аксессуары, корона) и комикс-графика (звёзды, линии действия).

Все функции возвращают списки matplotlib-артистов; координаты мировые (банка радиуса 1),
кроме starburst — он в экранных координатах оверлея (0..1).
"""
from __future__ import annotations

import zlib

import numpy as np
import matplotlib
from matplotlib.collections import LineCollection, PolyCollection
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


# ------------------------------------------------------------------ костюмы тематических сезонов
def _poly(pts, fc, ec, lw, z, al):
    return Polygon(np.array(pts), closed=True, fc=(*fc[:3], al * (fc[3] if len(fc) > 3 else 1)),
                   ec=(*ec[:3], al), lw=lw, zorder=z)


def costume(kind, sid, c, rc, abd, size, d, n, head, al, lwz, phase=0.0, outline=None):
    """Хэллоуинский костюм поверх паука (вместо аксессуара). c, rc — головогрудь; abd, size — брюшко.
    lwz — пунктов на единицу координат; outline — толщина контуров (по умолчанию как у аксессуаров)."""
    if kind in PIXEL_SPRITES:                  # 8 бит: пиксельный спрайт, повёрнутый вместе с пауком
        return pixel_costume(kind, c, rc, abd, size, d, n, al, phase)
    dark = (0.08, 0.05, 0.04)
    lw = outline or max(0.6, 0.006 * lwz)
    hd = np.degrees(head)
    out = []
    if kind == "pumpkin":                      # голова-тыква с вырезанным лицом
        R = rc * 1.2
        orange = (1.0, 0.50, 0.08)
        out.append(Circle(c, R, fc=(*orange, al), ec=(*dark, al), lw=lw * 1.2, zorder=12.3))
        for h_ in (1.15, 0.55):
            out.append(Ellipse(c, R * 2, R * h_, angle=hd, fc="none", ec=(0.62, 0.25, 0.02, 0.8 * al),
                               lw=lw, zorder=12.32))
        st = c - d * R * 0.92
        out.append(_poly([st + n * R * 0.16, st - n * R * 0.16, st - d * R * 0.45 - n * R * 0.08,
                          st - d * R * 0.45 + n * R * 0.1], (0.22, 0.48, 0.12), dark, lw * 0.8, 12.31, al))
        glow = (1.0, 0.88, 0.25)
        for s in (-1, 1):
            e = c + d * R * 0.22 + n * s * R * 0.38
            out.append(_poly([e + d * R * 0.3, e - d * R * 0.08 + n * R * 0.18, e - d * R * 0.08 - n * R * 0.18],
                             glow, dark, lw * 0.7, 12.4, al))
        m0 = c + d * R * 0.62
        mouth = [m0 - n * R * 0.55 - d * R * 0.08, m0 - n * R * 0.25, m0 - n * R * 0.12 - d * R * 0.1,
                 m0 + n * R * 0.12, m0 + n * R * 0.25 - d * R * 0.1, m0 + n * R * 0.55 - d * R * 0.08,
                 m0 + n * R * 0.3 + d * R * 0.2, m0 + d * R * 0.12, m0 - n * R * 0.3 + d * R * 0.2]
        out.append(_poly(mouth, glow, dark, lw * 0.7, 12.4, al))
    elif kind == "witch":                      # остроконечная шляпа (вид сверху) с пряжкой
        cc = c - d * rc * 0.15
        out.append(Circle(cc, rc * 1.6, fc=(0.10, 0.05, 0.14, al), ec=(*dark, al), lw=lw, zorder=12.3))
        out.append(Circle(cc - d * rc * 0.1, rc * 0.98, fc=(0.61, 0.36, 1.0, al), ec=(*dark, al), lw=lw,
                          zorder=12.35))
        out.append(Circle(cc - d * rc * 0.18, rc * 0.82, fc=(0.16, 0.08, 0.22, al), ec="none", zorder=12.4))
        base = cc - d * rc * 0.18
        bend = 0.5 * np.sin(phase * 0.5)
        out.append(_poly([base + n * rc * 0.5, base - n * rc * 0.5,
                          base - d * rc * 1.9 + n * rc * (0.55 + bend)], (0.20, 0.10, 0.28), dark, lw, 12.45, al))
        b = cc + d * rc * 0.78
        out.append(_poly([b + n * rc * 0.16 + d * rc * 0.12, b - n * rc * 0.16 + d * rc * 0.12,
                          b - n * rc * 0.16 - d * rc * 0.12, b + n * rc * 0.16 - d * rc * 0.12],
                         (1.0, 0.80, 0.25), dark, lw * 0.7, 12.5, al))
    elif kind == "vampire":                    # плащ с красной подкладкой и стоячим воротником
        sh = c - d * rc * 0.25
        hem = []
        for k in range(7):
            t = -1 + 2 * k / 6
            depth = 1.05 + (0.18 if k % 2 else 0.0) - 0.12 * t * t
            hem.append(abd - d * size * depth + n * size * 1.12 * t)
        cape = [sh + n * rc * 0.85, abd + n * size * 1.15 + d * size * 0.25] + hem[::-1] \
            + [abd - n * size * 1.15 + d * size * 0.25, sh - n * rc * 0.85]
        cen = np.mean(np.array(cape), axis=0)
        lining = [cen + (p - cen) * 1.09 for p in cape]
        out.append(_poly(lining, (0.80, 0.08, 0.12), dark, lw * 0.6, 10.7, al))
        out.append(_poly(cape, (0.07, 0.05, 0.10, 0.96), dark, lw, 10.8, al))
        for s in (-1, 1):
            out.append(_poly([c + n * s * rc * 0.62 - d * rc * 0.3, c + n * s * rc * 1.45 + d * rc * 0.25,
                              c + n * s * rc * 0.72 + d * rc * 0.4], (0.80, 0.08, 0.12), dark, lw, 12.4, al))
    elif kind == "devil":                      # рожки и хвост со стрелкой
        red = (0.92, 0.12, 0.10)
        for s in (-1, 1):
            out.append(_poly([c + n * s * rc * 0.18 + d * rc * 0.15, c + n * s * rc * 0.78 - d * rc * 0.05,
                              c + n * s * rc * 1.25 + d * rc * 0.7, c + n * s * rc * 1.05 + d * rc * 1.35,
                              c + n * s * rc * 0.82 + d * rc * 0.62], red, dark, lw, 12.5, al))
        ts = np.linspace(0, 1, 14)
        sway = np.sin(phase * 0.6)
        pts = [abd - d * size * (0.95 + 1.7 * t) + n * size * 0.55 * np.sin(2.6 * np.pi * t + sway) * t
               for t in ts]
        out.append(LineCollection([pts], colors=[(*red, al)], linewidths=lw * 2.2, capstyle="round", zorder=9.7))
        tip, prev = pts[-1], pts[-2]
        u = (tip - prev) / (np.linalg.norm(tip - prev) + 1e-9)
        v = np.array([-u[1], u[0]])
        out.append(_poly([tip + u * size * 0.45, tip + v * size * 0.3, tip - v * size * 0.3], red, dark, lw, 9.75, al))
    elif kind == "skeleton":                   # рёбра на брюшке и череп на голове
        bone = (0.96, 0.94, 0.86)
        segs = [[abd + d * size * 0.75, abd - d * size * 0.8]]
        for off, w in ((0.45, 0.72), (0.15, 0.88), (-0.15, 0.86), (-0.45, 0.68)):
            for s in (-1, 1):
                segs.append([abd + d * size * off, abd + d * size * (off - 0.08) + n * s * size * w * 0.55,
                             abd + d * size * (off - 0.22) + n * s * size * w * 0.9])
        out.append(LineCollection(segs, colors=[(*bone, 0.92 * al)], linewidths=max(0.6, 0.16 * size * lwz),
                                  capstyle="round", joinstyle="round", zorder=10.6))
        out.append(Circle(c + d * rc * 0.12, rc * 0.82, fc=(*bone, al), ec=(*dark, al), lw=lw, zorder=12.3))
        for s in (-1, 1):
            out.append(Circle(c + d * rc * 0.35 + n * s * rc * 0.32, rc * 0.22, fc=(*dark, al), ec="none",
                              zorder=12.35))
        out.append(_poly([c + d * rc * 0.62, c + d * rc * 0.5 + n * rc * 0.09, c + d * rc * 0.5 - n * rc * 0.09],
                         dark, dark, lw * 0.5, 12.35, al))
    elif kind == "mummy":                      # бинты поперёк брюшка и головы, глаза выглядывают
        cream = (0.94, 0.90, 0.80)
        segs = []
        for k, off in enumerate((0.62, 0.3, 0.0, -0.3, -0.62)):
            w = np.sqrt(max(0.0, 1 - off * off)) * 1.02
            tilt = 0.14 if k % 2 else -0.14
            segs.append([abd + d * size * (off + tilt) - n * size * w, abd + d * size * (off - tilt) + n * size * w])
        lws = max(0.6, 0.24 * size * lwz)
        out.append(LineCollection(segs, colors=[(*cream, 0.95 * al)], linewidths=lws, capstyle="butt", zorder=10.6))
        tail = [abd - d * size * 0.9 + n * size * 0.3, abd - d * size * 1.3 + n * size * 0.55,
                abd - d * size * 1.55 + n * size * 0.4]
        out.append(LineCollection([tail], colors=[(*cream, 0.9 * al)], linewidths=lws * 0.8, capstyle="round",
                                  zorder=9.8))
        hsegs = [[c - d * rc * 0.2 - n * rc * 0.62, c - d * rc * 0.0 + n * rc * 0.62],
                 [c + d * rc * 0.62 - n * rc * 0.42, c + d * rc * 0.72 + n * rc * 0.42]]
        out.append(LineCollection(hsegs, colors=[(*cream, al)], linewidths=lws * 0.85, capstyle="butt",
                                  zorder=12.3))
        for s in (-1, 1):
            e = c + d * rc * 0.36 + n * s * rc * 0.32
            out.append(Circle(e, rc * 0.17, fc=(1.0, 0.95, 0.4, al), ec=(*dark, al), lw=lw * 0.6, zorder=12.4))
    elif kind == "ghost":                      # простыня с прорезями для глаз
        R = rc * 1.35
        pts = [c + R * (np.cos(a) * d + np.sin(a) * n) for a in np.linspace(-np.pi / 2, np.pi / 2, 11)]
        back = c - d * size * 1.25
        hem =[back - n * size * 1.05 * t - d * (0.16 * size * (1 if k % 2 else -1) * np.cos(phase * 0.8))
               for k, t in enumerate(np.linspace(-1, 1, 7))]
        sheet = pts + hem
        out.append(_poly(sheet, (0.97, 0.97, 1.0, 0.9), (0.55, 0.55, 0.62), lw, 12.3, al))
        for s in (-1, 1):
            out.append(Ellipse(c + d * rc * 0.45 + n * s * rc * 0.4, rc * 0.36, rc * 0.24, angle=hd,
                               fc=(*dark, al), ec="none", zorder=12.4))
        out.append(Circle(c + d * rc * 0.95, rc * 0.14, fc=(*dark, al), ec="none", zorder=12.4))
    elif kind == "bat":                        # перепончатые крылья и ушки
        wing = (0.20, 0.09, 0.28)
        flap = 1.0 + 0.12 * np.sin(phase * 1.3)
        for s in (-1, 1):
            def P(a, b):
                return c + n * s * rc * a * flap + d * rc * b
            out.append(_poly([P(0.55, 0.2), P(1.8, 0.95), P(3.1, 0.45), P(2.7, -0.45), P(2.3, -0.05),
                              P(1.9, -0.7), P(1.4, -0.15), P(1.0, -0.7), P(0.6, -0.3)], wing, dark, lw, 9.6, al))
            out.append(_poly([c + d * rc * 0.45 + n * s * rc * 0.15, c + d * rc * 0.35 + n * s * rc * 0.62,
                              c + d * rc * 1.1 + n * s * rc * 0.5], wing, dark, lw, 12.5, al))
    elif kind == "cat":                        # кошачьи ушки, нос и усы
        black = (0.10, 0.09, 0.12)
        pink = (1.0, 0.55, 0.70)
        for s in (-1, 1):
            b1, b2 = c + d * rc * 0.2 + n * s * rc * 0.25, c + d * rc * 0.05 + n * s * rc * 0.9
            apex = c + d * rc * 1.0 + n * s * rc * 0.75
            out.append(_poly([b1, b2, apex], black, (1.0, 0.48, 0.10), lw, 12.5, al))
            mid = (b1 + b2 + apex) / 3
            out.append(_poly([mid + (p - mid) * 0.5 for p in (b1, b2, apex)], pink, pink, lw * 0.3, 12.52, al))
        tip = c + d * rc * 0.85
        out.append(_poly([tip + d * rc * 0.12, tip + n * rc * 0.12, tip - n * rc * 0.12], pink, dark, lw * 0.5,
                         12.55, al))
        wh = []
        for s in (-1, 1):
            for k in (-1, 0, 1):
                a0 = tip + n * s * rc * 0.18
                wh.append([a0, a0 + n * s * rc * 1.15 + d * rc * 0.22 * k])
        out.append(LineCollection(wh, colors=[(0.95, 0.95, 0.95, 0.85 * al)], linewidths=lw * 0.8, zorder=12.55))
    return out


# ------------------------------------------------------------------ 8 бит: спрайты
PIX = {"K": (0.05, 0.05, 0.08), "W": (1.0, 1.0, 1.0), "G": (1.0, 0.80, 0.20), "L": (0.82, 0.85, 0.90),
       "S": (0.52, 0.55, 0.62), "R": (0.92, 0.16, 0.20), "Y": (1.0, 0.90, 0.20), "C": (0.16, 0.89, 1.0),
       "O": (1.0, 0.55, 0.10), "B": (0.25, 0.45, 1.0), "H": (0.48, 0.30, 0.14), "M": (1.0, 0.24, 0.94),
       "N": (0.14, 0.14, 0.20), "E": (0.30, 0.85, 0.35)}


def sprite(rows, center, d, n, cell, z, al=1.0, pal=PIX):
    """Пиксельный спрайт в мировых координатах: первая строка — вперёд (d), столбцы — поперёк (n)."""
    R, C = len(rows), max(len(r) for r in rows)
    polys, cols = [], []
    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            if ch == ".":
                continue
            cc = center + d * ((R - 1) / 2 - i) * cell + n * (j - (C - 1) / 2) * cell
            h = cell * 0.5
            polys.append([cc + d * h + n * h, cc + d * h - n * h, cc - d * h - n * h, cc - d * h + n * h])
            cols.append((*pal[ch], al))
    if not polys:
        return []
    return [PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=z)]


PIXEL_SPRITES = {
    # kind: (строки, где: "head"/"body", смещение вдоль d в долях rc/size, клетка в долях rc/size, zorder)
    "shades": (["KKKKKKKKKKK", ".KWKK.KWKK.", "..KK...KK.."], "head", 0.42, 0.23, 12.5),
    "knight": ([".SSSSS.", "SSLLLSS", "SKKKKKS", "SSLLLSS", "SSSSSSS", ".SSSSS.", "..RRR..", "..RRR.."],
               "head", -0.2, 0.34, 12.5),
    "robot": (["...R...", "...S...", "SSSSSSS", "SCCSCCS", "SSSSSSS", "SKSKSKS", "SSSSSSS"], "head", 0.0, 0.34, 12.5),
    "ninja": ([".KKKKK.", "KWWKWWK", "KKKKKKK", "RRRRRRR", ".KKKKK.", "..R.R..", ".R...R."],
              "head", -0.15, 0.32, 12.5),
    "jetpack": ([".SS.SS.", "SLLSLLS", "SLLSLLS", "SSSSSSS", ".OO.OO.", ".YO.YO.", "..Y..Y."], "body", 0.1, 0.28, 10.6),
    "sword": ([".H.", ".H.", "GGG", ".L.", ".L.", ".L.", ".L.", ".L.", ".W."], "body", 0.25, 0.27, 10.6),
    "joystick": (["..RR..", ".RRRR.", ".RRRR.", "..RR..", "..KK..", "KKKKKK", "KYKKCK", "KKKKKK"],
                 "body", 0.1, 0.28, 10.6),
    "propeller": ([".RRB.", "RRRBB", "RRKBB", "EEEYY", ".EEY."], "head", 0.0, 0.36, 12.5),
}
_FLAME_B = [".SS.SS.", "SLLSLLS", "SLLSLLS", "SSSSSSS", ".OY.OY.", ".Y...Y.", "......."]


def pixel_costume(kind, c, rc, abd, size, d, n, al, phase=0.0):
    rows, where, off, cell, z = PIXEL_SPRITES[kind]
    if kind == "jetpack" and np.sin(phase * 2.0) > 0:          # пламя мерцает
        rows = _FLAME_B
    if where == "head":
        center, cell = c + d * rc * off, rc * cell
    else:
        center, cell = abd + d * size * off, size * cell
    out = sprite(rows, center, d, n, cell, z, al)
    if kind == "propeller":                                      # лопасти крутятся: то вдоль, то поперёк
        blade = ["YYYYKYYYY"] if np.sin(phase * 3.0) > 0 else ["Y", "Y", "Y", "Y", "K", "Y", "Y", "Y", "Y"]
        out += sprite(blade, center, d, n, cell * 0.8, z + 0.05, al)
    return out


COIN = [".GGGG.", "GGYYGG", "GYGGWG", "GYGGWG", "GGYYGG", ".GGGG."]
HEART = [".RR.RR.", "RRRRRWR", "RRRRRRR", ".RRRRR.", "..RRR..", "...R..."]


def screen_sprite(rows, cx, cy, cell_px, w_px=1080, h_px=1920, al=1.0, z=60):
    """Спрайт в экранных координатах оверлея (0..1), клетка — cell_px пикселей."""
    return _screen_sprite(rows, cx, cy, cell_px, w_px, h_px, al, z)


def _screen_sprite(rows, cx, cy, cell_px, w_px, h_px, al, z):
    R, C = len(rows), max(len(r) for r in rows)
    sx, sy = cell_px / w_px, cell_px / h_px
    polys, cols = [], []
    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            if ch == ".":
                continue
            x = cx + (j - (C - 1) / 2) * sx
            y = cy + ((R - 1) / 2 - i) * sy
            polys.append([(x - sx / 2, y - sy / 2), (x + sx / 2, y - sy / 2), (x + sx / 2, y + sy / 2),
                          (x - sx / 2, y + sy / 2)])
            cols.append((*PIX[ch], al))
    return [PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=z)] if polys else []


def coin_icon(cx, cy, r_px, w_px=1080, h_px=1920, al=1.0, z=60):
    return _screen_sprite(COIN, cx, cy, max(r_px, 1e-6) / 3, w_px, h_px, al, z)


def jack_o_lantern(cx, cy, r_px, w_px=1080, h_px=1920, al=1.0, z=60):
    """Тыква-фонарь в экранных координатах оверлея (для сетки и украшений)."""
    sx, sy = r_px / w_px, r_px / h_px
    dark = (0.10, 0.04, 0.0)
    out = [Ellipse((cx, cy), 2.3 * sx, 1.9 * sy, fc=(1.0, 0.50, 0.08, al), ec=(*dark, al), lw=2, zorder=z)]
    for w in (1.2, 0.5):
        out.append(Ellipse((cx, cy), 2.3 * sx * w / 1.2 * 0.75, 1.9 * sy, fc="none",
                           ec=(0.62, 0.25, 0.02, 0.8 * al), lw=1.5, zorder=z + 0.1))
    out.append(Polygon([(cx - 0.12 * sx, cy + 0.9 * sy), (cx + 0.12 * sx, cy + 0.9 * sy),
                        (cx + 0.2 * sx, cy + 1.35 * sy), (cx - 0.02 * sx, cy + 1.3 * sy)], closed=True,
                       fc=(0.22, 0.48, 0.12, al), ec=(*dark, al), lw=1.2, zorder=z + 0.05))
    glow = (1.0, 0.88, 0.25, al)
    for s in (-1, 1):
        out.append(Polygon([(cx + s * 0.45 * sx, cy + 0.45 * sy), (cx + s * 0.2 * sx, cy + 0.05 * sy),
                            (cx + s * 0.7 * sx, cy + 0.05 * sy)], closed=True, fc=glow, ec="none", zorder=z + 0.2))
    mouth = [(-0.7, -0.25), (-0.4, -0.35), (-0.25, -0.2), (-0.1, -0.38), (0.1, -0.2), (0.25, -0.38),
             (0.45, -0.22), (0.7, -0.25), (0.45, -0.65), (0.0, -0.75), (-0.45, -0.65)]
    out.append(Polygon([(cx + x * sx, cy + y * sy) for x, y in mouth], closed=True, fc=glow, ec="none",
                       zorder=z + 0.2))
    return out


ICONS = {"pumpkin": jack_o_lantern, "coin": coin_icon}        # значки тем: функция (cx, cy, r_px, w_px, h_px, al, z)


def icon(name, cx, cy, r_px, w_px=1080, h_px=1920, al=1.0, z=60):
    fn = ICONS.get(name)
    return fn(cx, cy, r_px, w_px, h_px, al=al, z=z) if fn else []


def bat_shape(cx, cy, span_px, flap, w_px=1080, h_px=1920, color=(0.10, 0.05, 0.14), al=1.0, z=41):
    """Силуэт летучей мыши в экранных координатах; flap ∈ [-1, 1] — взмах крыльев."""
    sx, sy = span_px / w_px / 2, span_px / h_px / 2
    up = 0.35 * flap
    pts = [(0, 0.12), (0.1, 0.25), (0.14, 0.1), (0.45, 0.15 + up), (1.0, 0.35 + 1.4 * up),
           (0.8, 0.0 + up), (0.62, 0.06 + 0.6 * up), (0.48, -0.12 + 0.5 * up), (0.32, -0.02 + 0.3 * up),
           (0.16, -0.2), (0, -0.12)]
    full = pts + [(-x, y) for x, y in reversed(pts)]
    return [Polygon([(cx + x * sx, cy + y * sy * 1.6) for x, y in full], closed=True,
                    fc=(*color, al), ec=(0.55, 0.35, 0.75, 0.6 * al), lw=1.0, zorder=z)]


def cobweb(corner, size_px, w_px=1080, h_px=1920, al=0.4, z=41):
    """Паутина в углу кадра. corner — (0|1, 0|1): x и y угла в координатах оверлея."""
    cx, cy = corner
    sx, sy = size_px / w_px, size_px / h_px
    dx, dy = (1 if cx == 0 else -1), (1 if cy == 0 else -1)
    angs = np.linspace(0, np.pi / 2, 6)
    spokes, rings = [], []
    for a in angs:
        spokes.append([(cx, cy), (cx + dx * sx * np.cos(a), cy + dy * sy * np.sin(a))])
    for k, r in enumerate((0.2, 0.38, 0.56, 0.74, 0.92)):
        pts = []
        for j in range(len(angs) - 1):
            a0, a1 = angs[j], angs[j + 1]
            for t in np.linspace(0, 1, 6):
                a = a0 + (a1 - a0) * t
                rr = r * (1 - 0.12 * np.sin(np.pi * t))            # провисание между спицами
                pts.append((cx + dx * sx * rr * np.cos(a), cy + dy * sy * rr * np.sin(a)))
        rings.append(pts)
    col = (0.95, 0.95, 1.0, al)
    return [LineCollection(spokes, colors=[col], linewidths=1.6, zorder=z),
            LineCollection(rings, colors=[col], linewidths=1.2, zorder=z)]
