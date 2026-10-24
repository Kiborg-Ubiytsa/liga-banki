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
    elif kind in MOVIE_ROLES:
        out += movie_costume(kind, c, rc, abd, size, d, n, hd, al, lw, phase)
    elif kind in ANIME_LOOKS:
        out += anime_costume(kind, c, rc, abd, size, d, n, hd, al, lw, phase)
    return out


# ------------------------------------------------------------------ Кинопробы: роли
MOVIE_ROLES = ("cowboy", "pirate", "detective", "hero", "astronaut", "spy", "viking", "director", "romeo")


def _heart(center, s, d, n):
    """Сердечко «острием назад» (к брюшку), размер s — полуширина."""
    t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return [center + n * xi * s / 16 + d * yi * s / 16 for xi, yi in zip(x, y)]


def _star(center, r_out, r_in, d, n):
    """Пятиконечная звезда вершиной вперёд (d)."""
    pts = []
    for k in range(10):
        a = np.pi * k / 5
        r = r_out if k % 2 == 0 else r_in
        pts.append(center + r * (np.cos(a) * d + np.sin(a) * n))
    return pts


def _ring(center, R, k=24):
    return [center + R * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, k, endpoint=False)]


def movie_costume(kind, c, rc, abd, size, d, n, hd, al, lw, phase=0.0):
    """Роль для «Кинопроб» (вид сверху): шляпы, плащи, реквизит. Контуры тёмные — читаются на любом полу."""
    dark = (0.07, 0.05, 0.04)
    out = []

    def P(pts, fc, z, ec=dark, lw_=None):
        if isinstance(ec, str):                                  # без контура
            out.append(Polygon(np.array(pts), closed=True, fc=(*fc[:3], al * (fc[3] if len(fc) > 3 else 1)),
                               ec="none", zorder=z))
        else:
            out.append(_poly(pts, fc, ec, lw if lw_ is None else lw_, z, al))

    def E(cen, w, h, fc, z, ec=dark, lw_=None, ang=hd):
        out.append(Ellipse(cen, w, h, angle=ang, fc=(*fc[:3], al * (fc[3] if len(fc) > 3 else 1)),
                           ec=(*ec, al) if ec != "none" else "none", lw=lw if lw_ is None else lw_, zorder=z))

    if kind == "cowboy":                       # широкополая шляпа с загнутыми полями, платок и звезда шерифа
        brown, light = (0.55, 0.34, 0.15), (0.74, 0.50, 0.25)
        P(_star(abd - d * size * 0.15, size * 0.55, size * 0.24, d, n), (1.0, 0.80, 0.25), 10.7, lw_=lw * 0.6)
        out.append(Circle(abd - d * size * 0.15, size * 0.1, fc=(0.85, 0.6, 0.1, al), ec="none", zorder=10.72))
        nk = abd + d * size * 0.95
        P([nk + n * size * 0.62, nk - n * size * 0.62, nk - d * size * 0.55], (0.86, 0.16, 0.16), 10.9,
          lw_=lw * 0.6)
        cen = c - d * rc * 0.05
        E(cen, rc * 3.7, rc * 3.4, brown, 12.3)
        for s_ in (-1, 1):                     # загнутые края полей — светлые «валики» по бокам
            out.append(Arc(cen, rc * 3.35, rc * 3.05, angle=hd, theta1=90 * s_ - 60, theta2=90 * s_ + 60,
                           ec=(*light, al), lw=lw * 4.5, zorder=12.32))
        E(cen, rc * 1.9, rc * 1.5, (0.24, 0.14, 0.06), 12.35, ec="none")
        E(cen, rc * 1.7, rc * 1.3, light, 12.4, lw_=lw * 0.8)
        for s_ in (-1, 1):
            E(cen + d * rc * 0.45 + n * s_ * rc * 0.32, rc * 0.42, rc * 0.2, (0.52, 0.32, 0.13), 12.42, ec="none")
        out.append(LineCollection([[cen + d * rc * 0.2, cen - d * rc * 0.62]], colors=[(*brown, al)],
                                  linewidths=lw * 2.2, capstyle="round", zorder=12.45))
    elif kind == "pirate":                     # бандана в горошек с узлом, повязка на глаз, серьга и кушак
        segs = [[abd + d * size * 0.75 + n * size * 0.7, abd - d * size * 0.75 - n * size * 0.7]]
        out.append(LineCollection(segs, colors=[(0.98, 0.82, 0.25, al)], linewidths=max(0.6, lw * 4.5),
                                  capstyle="butt", zorder=10.6))
        red = (0.88, 0.12, 0.14)
        knot = c - d * rc * 1.0
        for s_ in (-1, 1):                     # хвосты узла развеваются
            sway = 0.25 * np.sin(phase * 1.2 + s_)
            P([knot + n * s_ * rc * 0.12, knot - d * rc * 1.1 + n * s_ * rc * (0.55 + sway),
               knot - d * rc * 0.9 + n * s_ * rc * (0.15 + sway)], red, 12.28, lw_=lw * 0.6)
        cap = [c + rc * 1.12 * (np.cos(t) * d + np.sin(t) * n) for t in np.linspace(np.pi * 0.42, np.pi * 1.58, 16)]
        cap = [c + d * rc * 0.38 + n * rc * 1.0] + cap + [c + d * rc * 0.38 - n * rc * 1.0]
        P(cap, red, 12.3, lw_=lw * 0.8)
        for (u, v) in ((-0.2, 0.55), (-0.6, -0.1), (-0.15, -0.55), (0.15, 0.05), (-0.7, 0.45), (-0.65, -0.6)):
            out.append(Circle(c + d * rc * u + n * rc * v, rc * 0.1, fc=(1, 1, 1, 0.92 * al), ec="none", zorder=12.33))
        out.append(Circle(knot, rc * 0.22, fc=(*red, al), ec=(*dark, al), lw=lw * 0.6, zorder=12.31))
        e = c + d * rc * 0.45 + n * rc * 0.36                 # повязка на правый глаз и ремешок
        out.append(LineCollection([[c + d * rc * 0.62 - n * rc * 1.0, c + d * rc * 0.2 + n * rc * 1.05]],
                                  colors=[(*dark, al)], linewidths=lw * 1.6, zorder=12.5))
        out.append(Ellipse(e, rc * 0.5, rc * 0.42, angle=hd, fc=(*dark, al), ec="none", zorder=12.55))
        out.append(Circle(c + d * rc * 0.05 - n * rc * 1.05, rc * 0.16, fc="none", ec=(1.0, 0.82, 0.25, al),
                          lw=lw * 1.6, zorder=12.5))
    elif kind == "detective":                  # шляпа-федора и лупа
        cen = c - d * rc * 0.1
        out.append(Circle(cen, rc * 1.55, fc=(0.43, 0.38, 0.31, al), ec=(*dark, al), lw=lw, zorder=12.3))
        out.append(Circle(cen, rc * 0.98, fc=(0.10, 0.08, 0.07, al), ec="none", zorder=12.32))
        E(cen, rc * 1.75, rc * 1.55, (0.55, 0.49, 0.40), 12.35)
        out.append(LineCollection([[cen + d * rc * 0.55, cen - d * rc * 0.6]], colors=[(0.30, 0.26, 0.21, al)],
                                  linewidths=lw * 1.4, capstyle="round", zorder=12.4))
        for s in (-1, 1):
            E(cen + d * rc * 0.5 + n * s * rc * 0.3, rc * 0.32, rc * 0.16, (0.33, 0.29, 0.23), 12.42, ec="none")
        lens = c + d * rc * 1.9 + n * rc * 1.15
        out.append(LineCollection([[lens - (d * 0.75 + n * 0.45) * rc * 0.62,
                                    lens - (d * 0.75 + n * 0.45) * rc * 1.45]],
                                  colors=[(0.36, 0.20, 0.08, al)], linewidths=lw * 3.2, capstyle="round",
                                  zorder=12.5))
        out.append(Circle(lens, rc * 0.72, fc=(0.70, 0.92, 1.0, 0.45 * al), ec=(0.85, 0.70, 0.30, al),
                          lw=lw * 2.6, zorder=12.55))
        out.append(Circle(lens + (d - n) * rc * 0.18, rc * 0.14, fc=(1, 1, 1, 0.8 * al), ec="none", zorder=12.6))
    elif kind == "hero":                       # развевающийся плащ и маска на глазах
        red, gold = (0.90, 0.10, 0.14), (1.0, 0.80, 0.25)
        sh = c - d * rc * 0.35
        hem = []
        for k in range(9):
            t = -1 + 2 * k / 8
            wave = 0.16 * np.sin(phase * 1.6 + k * 1.3)
            hem.append(abd - d * size * (1.35 + wave - 0.15 * t * t) + n * size * 1.25 * t)
        cape = [sh + n * rc * 0.95] + [abd + n * size * 1.2 + d * size * 0.35] + hem[::-1] \
            + [abd - n * size * 1.2 + d * size * 0.35, sh - n * rc * 0.95]
        P(cape, (*red, 0.97), 10.8)
        for s in (-1, 1):
            out.append(Circle(sh + n * s * rc * 0.82, rc * 0.2, fc=(*gold, al), ec=(*dark, al), lw=lw * 0.6,
                              zorder=10.9))
        band = c + d * rc * 0.38
        P([band + d * rc * 0.22 + n * rc * 0.95, band + d * rc * 0.22 - n * rc * 0.95,
           band - d * rc * 0.2 - n * rc * 0.85, band - d * rc * 0.2 + n * rc * 0.85], (0.08, 0.08, 0.12), 12.5,
          lw_=lw * 0.6)
        for s in (-1, 1):
            E(band + n * s * rc * 0.36, rc * 0.28, rc * 0.36, (1, 1, 1), 12.55, ec="none")
    elif kind == "astronaut":                  # стеклянный шлем и ранец жизнеобеспечения
        u = abd - d * size * 0.05
        box = [u + d * size * 0.55 + n * size * 0.7, u + d * size * 0.55 - n * size * 0.7,
               u - d * size * 0.7 - n * size * 0.7, u - d * size * 0.7 + n * size * 0.7]
        P(box, (0.93, 0.94, 0.96), 10.6)
        for k, col in enumerate(((0.95, 0.2, 0.2), (0.2, 0.9, 0.35), (0.25, 0.6, 1.0))):
            out.append(Circle(u - d * size * 0.35 + n * size * (k - 1) * 0.38, size * 0.12, fc=(*col, al),
                              ec=(*dark, al), lw=lw * 0.5, zorder=10.65))
        out.append(LineCollection([[u - d * size * 0.7 + n * size * 0.5, u - d * size * 1.25 + n * size * 0.75]],
                                  colors=[(0.75, 0.76, 0.8, al)], linewidths=lw * 1.5, zorder=10.62))
        out.append(Circle(u - d * size * 1.25 + n * size * 0.75, size * 0.09, fc=(0.95, 0.2, 0.2, al), ec="none",
                          zorder=10.63))
        out.append(Circle(c, rc * 1.42, fc=(0.93, 0.94, 0.96, al), ec=(*dark, al), lw=lw, zorder=12.3))
        out.append(Circle(c + d * rc * 0.08, rc * 1.12, fc=(0.55, 0.85, 1.0, 0.38 * al),
                          ec=(0.75, 0.80, 0.88, al), lw=lw * 0.8, zorder=12.6))
        out.append(Ellipse(c + d * rc * 0.55 - n * rc * 0.45, rc * 0.62, rc * 0.24, angle=hd + 40,
                           fc=(1, 1, 1, 0.75 * al), ec="none", zorder=12.65))
    elif kind == "spy":                        # смокинг с бабочкой и тёмные очки
        coat = _ring(abd + d * size * 0.05, size * 1.08, 20)
        P(coat, (0.07, 0.07, 0.09), 10.6, ec=(0.3, 0.3, 0.34), lw_=lw * 0.6)
        front = abd + d * size * 1.0
        P([front + n * size * 0.42, front - n * size * 0.42, abd - d * size * 0.15], (0.97, 0.97, 0.97), 10.65,
          lw_=lw * 0.4)
        bt = c - d * rc * 1.0
        for s in (-1, 1):
            P([bt, bt + n * s * rc * 0.62 + d * rc * 0.28, bt + n * s * rc * 0.62 - d * rc * 0.28],
              (0.05, 0.05, 0.06), 10.9, ec=(0.4, 0.4, 0.45), lw_=lw * 0.5)
        g0 = c + d * rc * 0.42
        for s in (-1, 1):
            e = g0 + n * s * rc * 0.38
            P([e + d * rc * 0.2 + n * rc * 0.3, e + d * rc * 0.2 - n * rc * 0.3, e - d * rc * 0.2 - n * rc * 0.25,
               e - d * rc * 0.2 + n * rc * 0.25], (0.04, 0.04, 0.06), 12.5, ec=(0.55, 0.55, 0.6), lw_=lw * 0.6)
        out.append(LineCollection([[g0 + n * rc * 0.1, g0 - n * rc * 0.1]], colors=[(0.55, 0.55, 0.6, al)],
                                  linewidths=lw, zorder=12.5))
        out.append(Circle(g0 + n * rc * 0.32 + d * rc * 0.08, rc * 0.07, fc=(1, 1, 1, 0.8 * al), ec="none",
                          zorder=12.55))
    elif kind == "viking":                     # шлем с рогами и круглый щит на спине
        out.append(Circle(abd, size * 0.98, fc=(0.62, 0.38, 0.17, al), ec=(*dark, al), lw=lw, zorder=10.6))
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2
            v = np.cos(a) * d + np.sin(a) * n
            out.append(LineCollection([[abd + v * size * 0.25, abd + v * size * 0.9]],
                                      colors=[(0.42, 0.24, 0.09, al)], linewidths=lw * 1.2, zorder=10.62))
        out.append(Circle(abd, size * 0.98, fc="none", ec=(0.70, 0.72, 0.76, al), lw=lw * 2.4, zorder=10.63))
        out.append(Circle(abd, size * 0.28, fc=(0.80, 0.82, 0.86, al), ec=(*dark, al), lw=lw * 0.8, zorder=10.65))
        ivory = (0.96, 0.92, 0.80)
        for s in (-1, 1):
            b = c + n * s * rc * 0.85
            P([b + d * rc * 0.3, b - d * rc * 0.3, b + n * s * rc * 0.95 + d * rc * 0.4,
               b + n * s * rc * 1.1 + d * rc * 1.45, b + n * s * rc * 0.65 + d * rc * 0.62], ivory, 12.32)
        out.append(Circle(c, rc * 1.0, fc=(0.70, 0.72, 0.76, al), ec=(*dark, al), lw=lw, zorder=12.35))
        out.append(LineCollection([[c + d * rc * 1.0, c - d * rc * 1.0], [c + n * rc * 1.0, c - n * rc * 1.0]],
                                  colors=[(0.50, 0.52, 0.56, al)], linewidths=lw * 1.6, zorder=12.4))
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            out.append(Circle(c + rc * 0.78 * (np.cos(a) * d + np.sin(a) * n), rc * 0.07, fc=(0.9, 0.9, 0.92, al),
                              ec="none", zorder=12.45))
    elif kind == "director":                   # берет набок и рупор
        base = c + d * rc * 0.9 + n * rc * 0.45
        ax_ = d * 0.9 + n * 0.45
        ax_ = ax_ / np.linalg.norm(ax_)
        nx = np.array([-ax_[1], ax_[0]])
        cone = [base + nx * rc * 0.18, base - nx * rc * 0.18, base + ax_ * rc * 1.5 - nx * rc * 0.62,
                base + ax_ * rc * 1.5 + nx * rc * 0.62]
        P(cone, (0.97, 0.97, 0.97), 12.5)
        P([base + ax_ * rc * 0.55 + nx * rc * 0.33, base + ax_ * rc * 0.55 - nx * rc * 0.33,
           base + ax_ * rc * 0.95 - nx * rc * 0.46, base + ax_ * rc * 0.95 + nx * rc * 0.46],
          (0.90, 0.15, 0.18), 12.55, ec="none")
        E(base + ax_ * rc * 1.5, rc * 0.3, rc * 1.28, (0.25, 0.25, 0.28), 12.58,
          ang=np.degrees(np.arctan2(ax_[1], ax_[0])))
        cen = c - d * rc * 0.15 - n * rc * 0.25
        E(cen, rc * 2.15, rc * 1.95, (0.58, 0.08, 0.16), 12.3, ang=hd + 25)
        E(cen + d * rc * 0.25 - n * rc * 0.2, rc * 0.9, rc * 0.6, (0.72, 0.16, 0.24), 12.32, ec="none", ang=hd + 25)
        out.append(LineCollection([[cen, cen - d * rc * 0.32 + n * rc * 0.12]], colors=[(*dark, al)],
                                  linewidths=lw * 2.2, capstyle="round", zorder=12.35))
    elif kind == "romeo":                      # роза в зубах и сердечки над головой
        pink = (1.0, 0.42, 0.62)
        stem0 = c + d * rc * 0.85
        stem1 = stem0 + d * rc * 1.0 + n * rc * 0.75
        out.append(LineCollection([[stem0 - n * rc * 0.35, stem1]], colors=[(0.18, 0.55, 0.20, al)],
                                  linewidths=lw * 2.2, capstyle="round", zorder=12.5))
        leaf = stem0 + (stem1 - stem0) * 0.45
        E(leaf + n * rc * 0.25, rc * 0.5, rc * 0.24, (0.25, 0.70, 0.28), 12.52, lw_=lw * 0.5, ang=hd - 35)
        out.append(Circle(stem1, rc * 0.6, fc=(0.86, 0.06, 0.18, al), ec=(*dark, al), lw=lw * 0.8, zorder=12.55))
        for k, r_ in enumerate((0.34, 0.22, 0.1)):
            out.append(Arc(stem1 + (d + n) * rc * 0.03 * k, rc * r_ * 2, rc * r_ * 2, theta1=hd + 40 * k,
                           theta2=hd + 40 * k + 250, ec=(0.55, 0.0, 0.08, al), lw=lw * 0.9, zorder=12.6))
        bob = 0.18 * np.sin(phase * 1.4)
        for k, (sx, f, s) in enumerate(((-1.0, 1.3, 0.55), (-1.6, 1.95, 0.4))):
            hc = c + n * rc * sx + d * rc * (f + bob * (1 if k else -1))
            P(_heart(hc, rc * s, d, n), pink, 12.6, lw_=lw * 0.6)
        out.append(Circle(c - d * rc * 0.98, rc * 0.18, fc=(0.86, 0.06, 0.18, al), ec="none", zorder=10.9))
        for s in (-1, 1):
            P([c - d * rc * 0.98, c - d * rc * 0.98 + n * s * rc * 0.6 + d * rc * 0.25,
               c - d * rc * 0.98 + n * s * rc * 0.6 - d * rc * 0.25], (0.86, 0.06, 0.18), 10.88, lw_=lw * 0.5)
    return out


# ------------------------------------------------------------------ Аниме: образы бойцов
# Обобщённые аниме-тропы (без узнаваемых персонажей и франшиз): повязка бойца, острая причёска героя,
# неко-ушки, катана за спиной, маска лисы, матроска, очки с бликом, длинный шарф, огромный бант.
ANIME_LOOKS = ("headband", "spiky", "neko", "katana", "kitsune", "sailor", "megane", "scarf", "bigbow")


def _flutter(base, back, side, size, phase, k, length=1.6, width=0.22, waves=1.4):
    """Развевающаяся лента от точки base назад (back — единичный вектор назад, side — поперёк)."""
    ts = np.linspace(0, 1, 12)
    spine = [base + back * size * length * t + side * size * (0.35 * t + 0.28 * np.sin(phase * 1.7 + k + waves * 6 * t) * t)
             for t in ts]
    left, right = [], []
    for i, p in enumerate(spine):
        q = spine[min(i + 1, len(spine) - 1)] - spine[max(i - 1, 0)]
        q = q / (np.linalg.norm(q) + 1e-9)
        nv = np.array([-q[1], q[0]])
        w = size * width * (1 - 0.45 * ts[i])
        left.append(p + nv * w)
        right.append(p - nv * w)
    return left + right[::-1]


def anime_costume(kind, c, rc, abd, size, d, n, hd, al, lw, phase=0.0):
    """Образ «Аниме-сезона» (вид сверху). Крупный силуэт + 1–2 детали: читается в мелком масштабе."""
    dark = (0.07, 0.05, 0.06)
    out = []

    def P(pts, fc, z, ec=dark, lw_=None):
        if isinstance(ec, str):                                  # без контура
            out.append(Polygon(np.array(pts), closed=True, fc=(*fc[:3], al), ec="none", zorder=z))
        else:
            out.append(_poly(pts, fc, ec, lw if lw_ is None else lw_, z, al))

    def E(cen, w, h, fc, z, ec=dark, lw_=None, ang=hd):
        out.append(Ellipse(cen, w, h, angle=ang, fc=(*fc[:3], al * (fc[3] if len(fc) > 3 else 1)),
                           ec=(*ec, al) if ec != "none" else "none", lw=lw if lw_ is None else lw_, zorder=z))

    def ring(cen, R, a0, a1, k=18):
        return [cen + R * (np.cos(a) * d + np.sin(a) * n) for a in np.linspace(a0, a1, k)]

    if kind == "headband":                      # белая повязка на лбу, синие полосы, длинные хвосты по ветру
        white, blue = (0.97, 0.97, 0.95), (0.20, 0.45, 0.95)
        for k, sgn in enumerate((-1, 1)):
            P(_flutter(c - d * rc * 0.95 + n * sgn * rc * 0.15, -d, n * sgn, size, phase, k, 1.9, 0.2),
              white, 10.95, lw_=lw * 0.7)
        band = ring(c, rc * 1.08, -np.pi * 0.5, np.pi * 0.5, 14) + ring(c, rc * 0.78, np.pi * 0.5, -np.pi * 0.5, 14)
        P(band, white, 12.5)
        out.append(Arc(c, rc * 1.86, rc * 1.86, angle=hd, theta1=-75, theta2=75, ec=(*blue, al), lw=lw * 2.2,
                       zorder=12.55))
        out.append(Circle(c - d * rc * 0.95, rc * 0.24, fc=(*white, al), ec=(*dark, al), lw=lw * 0.7, zorder=12.6))
    elif kind == "spiky":                       # огромная острая причёска героя: шипы назад и в стороны, лицо открыто
        hair, hl = (0.16, 0.20, 0.42), (0.42, 0.55, 0.95)
        sway = 0.06 * np.sin(phase * 1.1)
        hc = c - d * rc * 0.35
        pts = []
        for k in range(15):                     # чётные — впадины, нечётные — шипы; лоб и глаза не закрыты
            a = np.radians(70 + 220 * k / 14) + sway * (k % 2)
            r = rc * (0.8 if k % 2 == 0 else 2.0 + 0.35 * abs(np.sin(a)))
            pts.append(hc + r * (np.cos(a) * d + np.sin(a) * n))
        P(pts, hair, 12.3)
        for k in (3, 7, 11):
            a = np.radians(70 + 220 * k / 14) + sway
            tip = hc + rc * 1.75 * (np.cos(a) * d + np.sin(a) * n)
            out.append(LineCollection([[hc, tip]], colors=[(*hl, 0.9 * al)], linewidths=lw * 1.4,
                                      capstyle="round", zorder=12.35))
        for s_ in (-1, 1):                      # две пряди-«антенны» у висков
            b = c + d * rc * 0.05 + n * s_ * rc * 0.62
            P([b - d * rc * 0.2, b + n * s_ * rc * 0.25, b + d * rc * 0.75 + n * s_ * rc * 0.35], hair, 12.32,
              lw_=lw * 0.6)
    elif kind == "neko":                        # белые неко-ушки с розовым и красный ошейник с колокольчиком
        white, pink = (0.98, 0.97, 0.98), (1.0, 0.55, 0.72)
        twitch = 0.08 * max(0.0, np.sin(phase * 2.3)) ** 6
        for s_ in (-1, 1):
            b1, b2 = c + d * rc * 0.15 + n * s_ * rc * 0.2, c - d * rc * 0.05 + n * s_ * rc * 0.98
            apex = c + d * rc * (1.25 + twitch) + n * s_ * rc * 0.95
            P([b1, b2, apex], white, 12.5)
            mid = (b1 + b2 + apex) / 3
            P([mid + (q - mid) * 0.55 for q in (b1, b2, apex)], pink, 12.52, ec="none")
        col = c - d * rc * 0.95
        out.append(LineCollection([[col + n * rc * 0.85, col - n * rc * 0.85]], colors=[(0.88, 0.12, 0.2, al)],
                                  linewidths=lw * 3.2, capstyle="round", zorder=10.9))
        out.append(Circle(col - d * rc * 0.18, rc * 0.3, fc=(1.0, 0.82, 0.22, al), ec=(*dark, al), lw=lw * 0.8,
                          zorder=10.95))
        out.append(LineCollection([[col - d * rc * 0.18, col - d * rc * 0.44]], colors=[(*dark, al)],
                                  linewidths=lw, zorder=10.96))
    elif kind == "katana":                      # катана за спиной по диагонали: рукоять над плечом, цуба, клинок
        ax_ = d * 0.62 + n * 0.78
        ax_ = ax_ / np.linalg.norm(ax_)
        nx = np.array([-ax_[1], ax_[0]])
        guard = c - d * rc * 0.35 + n * rc * 0.55
        tip = guard - ax_ * size * 2.7
        bw = size * 0.13
        P([guard + nx * bw, guard - nx * bw, tip - nx * bw * 0.2 - ax_ * size * 0.05, tip + nx * bw * 0.6],
          (0.86, 0.88, 0.92), 10.7)
        out.append(LineCollection([[guard - ax_ * size * 0.2 + nx * bw * 0.35, tip + nx * bw * 0.3]],
                                  colors=[(1, 1, 1, 0.9 * al)], linewidths=lw * 0.9, zorder=10.72))
        E(guard, rc * 0.8, rc * 0.55, (0.82, 0.62, 0.20), 10.8, ang=np.degrees(np.arctan2(ax_[1], ax_[0])) + 90)
        hilt = [guard + ax_ * rc * 0.12 + nx * bw * 1.1, guard + ax_ * rc * 0.12 - nx * bw * 1.1,
                guard + ax_ * rc * 1.55 - nx * bw * 1.0, guard + ax_ * rc * 1.55 + nx * bw * 1.0]
        P(hilt, (0.10, 0.08, 0.10), 12.6)
        for k in range(4):                      # оплётка рукояти ромбами
            m = guard + ax_ * rc * (0.35 + 0.33 * k)
            P([m + ax_ * rc * 0.13, m + nx * bw * 0.8, m - ax_ * rc * 0.13, m - nx * bw * 0.8], (0.85, 0.12, 0.18),
              12.62, ec="none")
    elif kind == "kitsune":                     # белая маска лисы: острые ушки, красные узоры, кисточка сзади
        white, red = (0.98, 0.97, 0.94), (0.90, 0.12, 0.16)
        snout = c + d * rc * 1.65
        P([snout] + ring(c, rc * 1.05, np.pi * 0.35, np.pi * 1.65, 18), white, 12.4)
        for s_ in (-1, 1):
            b1, b2 = c + d * rc * 0.35 + n * s_ * rc * 0.35, c - d * rc * 0.15 + n * s_ * rc * 0.98
            apex = c + d * rc * 0.55 + n * s_ * rc * 1.45
            P([b1, b2, apex], white, 12.45)
            mid = (b1 + b2 + apex) / 3
            P([mid + (q - mid) * 0.5 for q in (b1, b2, apex)], red, 12.47, ec="none")
            e = c + d * rc * 0.62 + n * s_ * rc * 0.32
            P([e + d * rc * 0.12 - n * s_ * rc * 0.18, e - d * rc * 0.08 + n * s_ * rc * 0.22,
               e - d * rc * 0.02 - n * s_ * rc * 0.05], red, 12.5, lw_=lw * 0.4)
        out.append(Circle(snout - d * rc * 0.12, rc * 0.12, fc=(*dark, al), ec="none", zorder=12.52))
        out.append(LineCollection([[c + d * rc * 1.0, c + d * rc * 0.25]], colors=[(*red, al)], linewidths=lw * 1.6,
                                  zorder=12.5))
        sw = 0.3 * np.sin(phase * 1.3)          # кисточка покачивается
        P(_flutter(c - d * rc * 0.95, -d, n, size, phase, 0.5, 1.1, 0.16, 1.0), red, 10.95, lw_=lw * 0.6)
        out.append(Circle(c - d * rc * 0.95 + n * rc * sw * 0.2, rc * 0.2, fc=(1.0, 0.82, 0.22, al),
                          ec=(*dark, al), lw=lw * 0.6, zorder=10.97))
    elif kind == "sailor":                      # матросский воротник на спине (синий с белыми полосами) и красный бант
        navy, white, red = (0.12, 0.18, 0.45), (0.97, 0.97, 0.97), (0.92, 0.12, 0.2)
        top = abd + d * size * 0.95
        col = [top + n * size * 0.9, top - n * size * 0.9, abd - d * size * 0.35 - n * size * 0.95,
               abd - d * size * 0.35 + n * size * 0.95]
        P(col, navy, 10.6)
        cen = np.mean(np.array(col), axis=0)
        P([cen + (q - cen) * 0.8 for q in col], navy, 10.62, ec=white, lw_=lw * 1.6)
        P([cen + (q - cen) * 0.66 for q in col], navy, 10.64, ec=white, lw_=lw * 1.2)
        knot = abd + d * size * 1.05
        for s_ in (-1, 1):
            P([knot, knot + n * s_ * size * 0.62 + d * size * 0.32, knot + n * s_ * size * 0.62 - d * size * 0.28],
              red, 10.95, lw_=lw * 0.7)
            P([knot, knot - d * size * 0.75 + n * s_ * size * (0.28 + 0.06 * np.sin(phase * 1.5 + s_)),
               knot - d * size * 0.62 + n * s_ * size * 0.05], red, 10.9, lw_=lw * 0.6)
        out.append(Circle(knot, size * 0.16, fc=(*red, al), ec=(*dark, al), lw=lw * 0.6, zorder=10.97))
    elif kind == "megane":                      # огромные круглые очки; линзы вспыхивают «аниме-бликом»
        flash = max(0.0, np.sin(phase * 0.9)) ** 8
        g0 = c + d * rc * 0.5
        for s_ in (-1, 1):
            e = g0 + n * s_ * rc * 0.5
            out.append(Circle(e, rc * 0.52, fc=(0.85, 0.95, 1.0, (0.55 + 0.45 * flash) * al), ec=(*dark, al),
                              lw=lw * 2.6, zorder=12.5))
            for k, (u, v, L) in enumerate(((0.15, -0.3, 0.42), (-0.12, -0.05, 0.28))):
                a0 = e + d * rc * u + n * rc * v
                out.append(LineCollection([[a0, a0 + (d * 0.55 + n * 0.85) * rc * L]],
                                          colors=[(1, 1, 1, (0.65 + 0.35 * flash) * al)],
                                          linewidths=lw * (1.8 - 0.6 * k), capstyle="round", zorder=12.55))
        out.append(LineCollection([[g0 + n * rc * 0.06, g0 - n * rc * 0.06]], colors=[(*dark, al)],
                                  linewidths=lw * 2.0, zorder=12.5))
        for s_ in (-1, 1):
            out.append(LineCollection([[g0 + n * s_ * rc * 0.95, c - d * rc * 0.2 + n * s_ * rc * 0.98]],
                                      colors=[(*dark, al)], linewidths=lw * 1.6, zorder=12.45))
    elif kind == "scarf":                       # толстый красный шарф на шее и два очень длинных хвоста по ветру
        red, dk = (0.88, 0.10, 0.14), (0.62, 0.05, 0.08)
        neck = c - d * rc * 0.95
        for k, sgn in enumerate((-1, 1)):
            P(_flutter(neck + n * sgn * rc * 0.3, -d, n * sgn, size, phase + k, k * 2, 2.6, 0.32, 1.2), red, 9.65,
              lw_=lw * 0.7)
        E(neck, rc * 0.9, rc * 2.1, red, 10.95)
        for k in (-1, 0, 1):
            out.append(LineCollection([[neck + n * rc * 0.32 * k + d * rc * 0.3, neck + n * rc * 0.32 * k - d * rc * 0.3]],
                                      colors=[(*dk, al)], linewidths=lw * 1.2, zorder=10.97))
    elif kind == "bigbow":                      # огромный розовый бант на затылке и искорки рядом
        pink, dp = (1.0, 0.45, 0.70), (0.85, 0.22, 0.50)
        m = c - d * rc * 0.85
        bob = 1 + 0.06 * np.sin(phase * 1.8)
        for s_ in (-1, 1):
            loop = [m + n * s_ * rc * 0.15, m + n * s_ * rc * 1.3 * bob + d * rc * 0.85,
                    m + n * s_ * rc * 1.75 * bob + d * rc * 0.2, m + n * s_ * rc * 1.6 * bob - d * rc * 0.55,
                    m + n * s_ * rc * 0.15]
            P(loop, pink, 12.5)
            P([m + n * s_ * rc * 0.4 + d * rc * 0.05, m + n * s_ * rc * 1.15 * bob + d * rc * 0.4,
               m + n * s_ * rc * 1.1 * bob - d * rc * 0.2], dp, 12.52, ec="none")
            P([m, m - d * rc * 1.3 + n * s_ * rc * 0.7, m - d * rc * 1.1 + n * s_ * rc * 0.25], pink, 12.45,
              lw_=lw * 0.7)
        out.append(Circle(m, rc * 0.32, fc=(*dp, al), ec=(*dark, al), lw=lw, zorder=12.55))
        tw = 0.5 + 0.5 * np.sin(phase * 2.2)
        for k, (u, v) in enumerate(((0.9, 1.6), (-0.2, -1.9))):
            sp = c + d * rc * u + n * rc * v
            r = rc * (0.32 if k == 0 else 0.24) * (0.6 + 0.4 * (tw if k == 0 else 1 - tw))
            P([sp + d * r, sp + n * r * 0.3, sp - d * r, sp - n * r * 0.3], (1.0, 0.95, 0.6), 12.6, ec="none")
            P([sp + n * r, sp + d * r * 0.3, sp - n * r, sp - d * r * 0.3], (1.0, 0.95, 0.6), 12.6, ec="none")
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


def clapper(cx, cy, r_px, w_px=1080, h_px=1920, al=1.0, z=60):
    """Кинохлопушка (значок «Кинопроб») в экранных координатах: корпус и приоткрытая планка в полоску."""
    sx, sy = r_px / w_px, r_px / h_px
    ink, white = (0.06, 0.06, 0.07), (0.97, 0.97, 0.95)

    def T(pts, ang=0.0, piv=(0.0, 0.0)):
        ca, sa = np.cos(ang), np.sin(ang)
        out = []
        for x, y in pts:
            x0, y0 = x - piv[0], y - piv[1]
            out.append((cx + (piv[0] + x0 * ca - y0 * sa) * sx, cy + (piv[1] + x0 * sa + y0 * ca) * sy))
        return out

    arts = [Polygon(T([(-1, -0.95), (1, -0.95), (1, 0.32), (-1, 0.32)]), closed=True, fc=(*ink, al),
                    ec=(*white, al), lw=1.6, zorder=z)]
    for k in range(5):                                    # полоски на верхней части корпуса
        x0 = -1 + k * 0.4
        arts.append(Polygon(T([(x0 + 0.05, 0.08), (x0 + 0.25, 0.08), (x0 + 0.38, 0.3), (x0 + 0.18, 0.3)]),
                            closed=True, fc=(*white, al), ec="none", zorder=z + 0.1))
    for y in (-0.25, -0.6):                               # строки «СЦЕНА / ДУБЛЬ»
        arts.append(Polygon(T([(-0.8, y - 0.04), (0.8, y - 0.04), (0.8, y + 0.04), (-0.8, y + 0.04)]),
                            closed=True, fc=(*white, 0.85 * al), ec="none", zorder=z + 0.1))
    ang, piv = np.radians(16), (-1, 0.36)
    arts.append(Polygon(T([(-1, 0.36), (1, 0.36), (1, 0.66), (-1, 0.66)], ang, piv), closed=True, fc=(*ink, al),
                        ec=(*white, al), lw=1.6, zorder=z + 0.2))
    for k in range(5):
        x0 = -1 + k * 0.4
        arts.append(Polygon(T([(x0 + 0.18, 0.38), (x0 + 0.38, 0.38), (x0 + 0.25, 0.64), (x0 + 0.05, 0.64)], ang, piv),
                            closed=True, fc=(*white, al), ec="none", zorder=z + 0.3))
    arts.append(Ellipse((cx - sx, cy + 0.36 * sy), 0.18 * sx, 0.18 * sy, fc=(0.75, 0.75, 0.78, al), ec="none",
                        zorder=z + 0.4))
    return arts


def sakura(cx, cy, r_px, w_px=1080, h_px=1920, al=1.0, z=60):
    """Цветок сакуры (значок «Аниме-сезона»): пять лепестков с вырезом и жёлтая серединка."""
    sx, sy = r_px / w_px, r_px / h_px
    arts = []
    for k in range(5):
        a = np.pi / 2 + 2 * np.pi * k / 5
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        left = [u * (0.12 + 0.88 * t) + v * np.sin(np.pi * t) ** 0.8 * 0.42 for t in np.linspace(0, 1, 9)]
        right = [u * (0.12 + 0.88 * t) - v * np.sin(np.pi * t) ** 0.8 * 0.42 for t in np.linspace(1, 0, 9)]
        notch = [u * 1.02 + v * 0.16, u * 0.86, u * 1.02 - v * 0.16]          # вырез на кончике лепестка
        petal = left[:8] + notch + right[1:]
        arts.append(Polygon([(cx + x * sx, cy + y * sy) for x, y in petal], closed=True,
                            fc=(1.0, 0.72, 0.84, al), ec=(0.75, 0.25, 0.48, al), lw=1.6, zorder=z))
    arts.append(Ellipse((cx, cy), 0.36 * sx, 0.36 * sy, fc=(1.0, 0.85, 0.3, al), ec=(0.75, 0.25, 0.48, al), lw=1.2,
                        zorder=z + 0.1))
    for k in range(5):
        a = np.pi / 2 + 2 * np.pi * (k + 0.5) / 5
        arts.append(Ellipse((cx + 0.3 * np.cos(a) * sx, cy + 0.3 * np.sin(a) * sy), 0.08 * sx, 0.08 * sy,
                            fc=(0.85, 0.25, 0.45, al), ec="none", zorder=z + 0.2))
    return arts


def petal_shape(cx, cy, s_px, ang, w_px=1080, h_px=1920, al=1.0, z=41.5, col=(1.0, 0.74, 0.86)):
    """Лепесток сакуры в экранных координатах (падающие лепестки поверх кадра и на постерах)."""
    t = np.linspace(0, 1, 10)
    side = np.c_[t, np.sin(np.pi * t) ** 0.9 * 0.38]
    pts = np.r_[side, [(1.0, 0.1), (0.9, 0.0), (1.0, -0.1)], side[::-1] * [1, -1]] - [0.5, 0]
    ca, sa = np.cos(ang), np.sin(ang)
    xy = [(cx + (x * ca - y * sa) * s_px / w_px, cy + (x * sa + y * ca) * s_px / h_px) for x, y in pts]
    return [Polygon(xy, closed=True, fc=(*col, al), ec=(0.85, 0.42, 0.6, 0.8 * al), lw=1.0, zorder=z)]


ICONS = {"pumpkin": jack_o_lantern, "coin": coin_icon,
         "clapper": clapper, "sakura": sakura}   # значки тем: функция (cx, cy, r_px, w_px, h_px, al, z)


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
