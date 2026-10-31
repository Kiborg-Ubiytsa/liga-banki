"""Айдентика «Лиги Банки»: логотипы, аватары, шапки и обложки для всех площадок.

    python scripts/make_brand.py            # → brand/*.png

Пауки рисуются тем же кодом, что и в роликах (узоры, аксессуары), шрифт — Inter Display,
цвета — из src/brand.py. Размеры:
  YouTube: шапка 2560×1440 (безопасная зона 1546×423 по центру), аватар 800×800, водяной знак 150×150
  VK: обложка 1920×768 (поля 10–15% по краям, сверху меню), живая обложка 1080×1920, аватар ≥400×400
  Rutube / Дзен / Telegram: аватар 800×800, широкая обложка 1920×1080 и шапка 2560×1440
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Ellipse, Wedge
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import spider_sim as sim, look, themes                         # noqa: E402
from src.brand import GOLD, RED, BLUE, ORANGE, CREAM                    # noqa: E402

OUT = ROOT / "brand"
FONT = font_manager.FontProperties(fname=str(ROOT / "fonts" / "InterDisplay-Black.otf"))
FONT_B = font_manager.FontProperties(fname=str(ROOT / "fonts" / "InterDisplay-ExtraBold.otf"))
INK = "#0b0b0f"
DPI = 100
ROSTER = {s["id"]: s for s in yaml.safe_load((ROOT / "config" / "roster.yaml").read_text(encoding="utf-8"))["spiders"]}


# ------------------------------------------------------------------ холст
def canvas(w, h, transparent=False):
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    if transparent:
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
    return fig, ax


def save(fig, name, transparent=False):
    path = Path(name) if Path(name).is_absolute() else OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, transparent=transparent)
    plt.close(fig)
    print("  ", name)


PT = 72 / DPI          # пиксели → пункты


def text(ax, x, y, s, px, color, stroke=0.14, shadow=True, rot=0, ha="center", font=None, z=50):
    """Комикс-надпись: заливка, толстая чёрная обводка, красная тень со сдвигом."""
    fs = px * PT
    fp = (font or FONT).copy()
    fp.set_size(fs)
    if shadow:
        sh = px * 0.07
        t = ax.text(x + sh, y - sh, s, fontproperties=fp, color=RED, ha=ha, va="center", rotation=rot,
                    zorder=z - 1)
        t.set_path_effects([pe.withStroke(linewidth=fs * stroke * 2, foreground=INK)])
    t = ax.text(x, y, s, fontproperties=fp, color=color, ha=ha, va="center", rotation=rot, zorder=z)
    t.set_path_effects([pe.withStroke(linewidth=fs * stroke * 2, foreground=INK)])
    return t


# ------------------------------------------------------------------ фоны
def backdrop(ax, w, h, cx, cy, c_in="#2a170c", c_out="#060406"):
    x = np.linspace(0, w, 400)
    y = np.linspace(0, h, int(400 * h / w))
    X, Y = np.meshgrid(x, y)
    r = np.clip(np.hypot(X - cx, Y - cy) / (0.75 * max(w, h)), 0, 1) ** 1.2
    a, b = np.array(matplotlib.colors.to_rgb(c_in)), np.array(matplotlib.colors.to_rgb(c_out))
    ax.imshow(a * (1 - r[..., None]) + b * r[..., None], extent=(0, w, 0, h), origin="lower", zorder=0)


def rays(ax, cx, cy, R, n=24, colors=(GOLD, RED), alpha=0.16, z=1, rot=0):
    for k in range(n):
        th = 360 * k / n + rot
        ax.add_patch(Wedge((cx, cy), R, th, th + 360 / n * 0.5, fc=colors[k % len(colors)],
                           ec="none", alpha=alpha, zorder=z))


def halftone(ax, w, h, cx, cy, color=GOLD, step=26, rmax=9, alpha=0.5, inner=0.35, z=2):
    pts, rs = [], []
    R = 0.75 * max(w, h)
    for yy in np.arange(step / 2, h, step):
        off = step / 2 if int(yy / step) % 2 else 0
        for xx in np.arange(off, w, step):
            d = np.hypot(xx - cx, yy - cy) / R
            r = rmax * np.clip((d - inner) / (1 - inner), 0, 1)
            if r > 0.6:
                pts.append((xx, yy))
                rs.append(r)
    if pts:
        pts = np.array(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=(2 * np.array(rs) * PT) ** 2, c=color, alpha=alpha,
                   linewidths=0, zorder=z)


def burst(ax, cx, cy, r, word, fill=CREAM, tcol=RED, rot=-10, spikes=12, z=30, px=None):
    rng = np.random.default_rng(int(cx + cy))
    jit = rng.uniform(0.85, 1.15, 8)
    pts = []
    for k in range(spikes * 2):
        ang = np.pi * k / spikes + np.radians(rot)
        rr = r * (1.0 if k % 2 == 0 else 0.62) * jit[k % 8]
        pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, fc=fill, ec=INK, lw=r * 0.06 * PT * 1.0 + 2, zorder=z))
    if word:
        text(ax, cx, cy, word, px or r * 0.42, tcol, stroke=0.12, shadow=False, rot=rot * 0.6, z=z + 1)


# ------------------------------------------------------------------ паук (тот же, что в роликах)
def spider(ax, pos, head, size, sid, phase=0.6, crown=False, z=10, costume=None):
    """costume — костюм тематического сезона вместо аксессуара."""
    sl = ROSTER[sid]
    lwz = PT
    pos = np.asarray(pos, float)
    abd, ceph, s16 = sim.spider_geometry(pos, head, size, phase, True)
    base = np.array(matplotlib.colors.to_rgb(sl["color"]))
    d = np.array([np.cos(head), np.sin(head)])
    nrm = np.array([-d[1], d[0]])
    ax.add_patch(Circle(pos + np.array([size * 0.25, -size * 0.45]), size * 1.9, fc="black", alpha=0.3,
                        ec="none", zorder=z - 1))
    ax.add_collection(LineCollection(s16, colors=[(*np.clip(base * 0.6 + 0.08, 0, 1), 1)],
                                     linewidths=max(1.2, 0.17 * size * lwz), capstyle="round", zorder=z))
    ax.add_patch(Circle(abd, size, fc=base, ec=INK, lw=max(1.0, 0.06 * size * lwz), zorder=z + 1))
    for a in look.pattern(sl["pattern"], abd, size, d, nrm, base, 1.0, lwz):
        a.set_zorder(z + 1.5)
        ax.add_artist(a)
    ax.add_patch(Circle(abd + np.array([-0.3, 0.35]) * size, size * 0.38, fc=(1, 1, 1, 0.22), ec="none",
                        zorder=z + 2))
    rc = size * 0.65
    ax.add_patch(Circle(ceph, rc, fc=base * 0.82, ec=INK, lw=max(1.0, 0.06 * size * lwz), zorder=z + 2))
    for s in (-1, 1):
        e = ceph + d * size * 0.45 + nrm * s * size * 0.22
        ax.add_patch(Circle(e, size * 0.11, fc="white", ec="none", zorder=z + 3))
        ax.add_patch(Circle(e + d * size * 0.03, size * 0.05, fc="black", ec="none", zorder=z + 3.1))
    if costume:
        for a in look.costume(costume, sid, ceph, rc, abd, size, d, nrm, head, 1.0, lwz, phase,
                              outline=max(1.0, 0.05 * size * lwz)):
            a.set_zorder(z + a.get_zorder() - 9)          # слои костюма — относительно тела паука
            ax.add_artist(a)
    else:
        for a in look.gear(sl["gear"], sid, ceph, rc, d, nrm, head, 1.0, size * 18):
            a.set_zorder(z + 4)
            ax.add_artist(a)
    if crown:
        for a in look.crown(ceph - d * rc * 0.1, rc * 0.8, d, nrm, 1.0, size * 18):
            a.set_zorder(z + 5)
            ax.add_artist(a)


# ------------------------------------------------------------------ знак: банка с пауком
def jar(ax, cx, cy, h, sid="neuronka", z=20, label=True, crown=False, lid=RED, costume=None):
    """Стеклянная банка с крышкой (обычно красной) и пауком внутри. h — высота банки с крышкой."""
    w = h * 0.74
    body_h = h * 0.8
    x0, y0 = cx - w / 2, cy - h / 2
    lw = h * 0.016 * PT * 1.6
    # тень
    ax.add_patch(Ellipse((cx + h * 0.05, y0 - h * 0.015), w * 1.05, h * 0.09, fc="black", alpha=0.45,
                         ec="none", zorder=z - 2))
    # стекло
    ax.add_patch(FancyBboxPatch((x0, y0), w, body_h, boxstyle=f"round,pad=0,rounding_size={w * 0.2}",
                                fc=(0.80, 0.93, 0.98, 0.62), ec=INK, lw=lw * 1.3, zorder=z))
    ax.add_patch(FancyBboxPatch((x0 + w * 0.05, y0 + h * 0.03), w * 0.9, body_h * 0.6,
                                boxstyle=f"round,pad=0,rounding_size={w * 0.16}",
                                fc=(0.88, 0.80, 0.62, 0.55), ec="none", zorder=z + 0.5))      # песок/дно
    # паук внутри
    spider(ax, (cx, y0 + body_h * 0.5), np.pi / 2 + 0.25, h * 0.088, sid, crown=crown, z=z + 1, costume=costume)
    # блики стекла
    ax.add_patch(FancyBboxPatch((x0 + w * 0.1, y0 + body_h * 0.18), w * 0.08, body_h * 0.62,
                                boxstyle=f"round,pad=0,rounding_size={w * 0.04}", fc=(1, 1, 1, 0.75),
                                ec="none", zorder=z + 8))
    ax.add_patch(Circle((x0 + w * 0.14, y0 + body_h * 0.88), w * 0.035, fc=(1, 1, 1, 0.85), ec="none",
                        zorder=z + 8))
    # горлышко и крышка
    ax.add_patch(Rectangle((x0 + w * 0.12, y0 + body_h - h * 0.01), w * 0.76, h * 0.06,
                           fc=(0.75, 0.9, 0.96, 0.6), ec=INK, lw=lw, zorder=z + 9))
    lid_y = y0 + body_h + h * 0.045
    ax.add_patch(FancyBboxPatch((x0 - w * 0.02, lid_y), w * 1.04, h * 0.15,
                                boxstyle=f"round,pad=0,rounding_size={h * 0.03}", fc=lid, ec=INK,
                                lw=lw * 1.3, zorder=z + 10))
    groove = tuple(np.array(matplotlib.colors.to_rgb(lid)) * 0.6)
    for k in range(7):
        xx = x0 + w * (0.08 + 0.14 * k)
        ax.add_line(plt.Line2D([xx, xx], [lid_y + h * 0.02, lid_y + h * 0.13], color=groove,
                               lw=lw * 0.8, zorder=z + 11, solid_capstyle="round"))
    ax.add_patch(Rectangle((x0 + w * 0.04, lid_y + h * 0.105), w * 0.92, h * 0.02, fc=(1, 1, 1, 0.35),
                           ec="none", zorder=z + 11))
    if label:                                           # золотая этикетка «12 → 1»
        ly = y0 + body_h * 0.06
        ax.add_patch(FancyBboxPatch((cx - w * 0.26, ly), w * 0.52, h * 0.1,
                                    boxstyle=f"round,pad=0,rounding_size={h * 0.02}", fc=GOLD, ec=INK,
                                    lw=lw, zorder=z + 9))
        text(ax, cx, ly + h * 0.05, "12 → 1", h * 0.062, INK, stroke=0.0, shadow=False, z=z + 10)


def wordmark(ax, x, y, px, rot=3, stacked=False, ha="center"):
    if stacked:
        text(ax, x, y + px * 0.52, "ЛИГА", px, GOLD, rot=rot, ha=ha)
        text(ax, x, y - px * 0.52, "БАНКИ", px, GOLD, rot=rot, ha=ha)
    else:
        text(ax, x, y, "ЛИГА БАНКИ", px, GOLD, rot=rot, ha=ha)


def pill(ax, cx, cy, s, px, fill=RED, tcol="white", z=40):
    wpx = len(s) * px * 0.56 + px * 1.4
    ax.add_patch(FancyBboxPatch((cx - wpx / 2, cy - px * 0.75), wpx, px * 1.5,
                                boxstyle=f"round,pad=0,rounding_size={px * 0.75}", fc=fill, ec=INK,
                                lw=px * 0.08 * PT * 3, zorder=z))
    text(ax, cx, cy, s, px, tcol, stroke=0.0, shadow=False, font=FONT_B, z=z + 1)


TAGLINE = "12 ПАУКОВ · 1 БАНКА · ОСТАНЕТСЯ ОДИН"
SCHEDULE = "НОВЫЙ БОЙ КАЖДЫЙ ДЕНЬ · 09:00 и 13:00 МСК"
CAST = ["coach", "neuronka", "dushnila", "kriptan", "itshnik", "deploy", "cashback", "tarolog", "hype", "pvz"]


def scatter_spiders(ax, spots, base_size):
    for k, (x, y, ang, sc) in enumerate(spots):
        spider(ax, (x, y), np.radians(ang), base_size * sc, CAST[k % len(CAST)], phase=k * 0.9,
               crown=(k == 0), z=12 + k)


# ------------------------------------------------------------------ ассеты
def logo_full():
    W, H = 3000, 1000
    fig, ax = canvas(W, H, transparent=True)
    jar(ax, 450, 500, 760, "neuronka")
    wordmark(ax, 1850, 560, 270, rot=3)
    text(ax, 1850, 300, TAGLINE, 62, CREAM, stroke=0.18, shadow=False, font=FONT_B)
    save(fig, "logo_full.png", transparent=True)


def logo_icon(name="logo_icon.png", W=1024, transparent=True, bg=False):
    fig, ax = canvas(W, W, transparent=transparent)
    c = W / 2
    if bg:                                             # аватар: золотой взрыв + полутон
        ax.add_patch(Circle((c, c), W, fc=GOLD, zorder=0))
        rays(ax, c, c, W, 28, (ORANGE, GOLD), alpha=0.55, z=1)
        halftone(ax, W, W, c, c, color=RED, step=W / 34, rmax=W / 95, alpha=0.35, inner=0.25, z=2)
        burst(ax, c, c * 1.0, W * 0.44, None, fill=RED, z=3, rot=8)
    jar(ax, c, c * 0.98, W * (0.66 if bg else 0.86), "neuronka", z=10)
    save(fig, name, transparent=transparent)


def watermark():
    fig, ax = canvas(150, 150, transparent=True)
    ax.add_patch(Circle((75, 75), 72, fc=GOLD, ec=INK, lw=3, zorder=0))
    jar(ax, 75, 73, 112, "neuronka", z=5, label=False)
    save(fig, "youtube_watermark_150.png", transparent=True)


def wide_banner(W, H, safe_w, safe_h, name, spider_px, decor_band=None):
    """Шапка: всё важное — в центральной безопасной зоне safe_w×safe_h, пауки и звёзды — по краям."""
    fig, ax = canvas(W, H)
    cx, cy = W / 2, H / 2
    backdrop(ax, W, H, cx, cy)
    rays(ax, cx, cy, max(W, H), 32, (GOLD, RED), alpha=0.10)
    halftone(ax, W, H, cx, cy, color=GOLD, step=H / 55, rmax=H / 170, alpha=0.35, inner=0.3)
    # пауки и звёзды по краям (видны на ТВ и десктопе)
    sx0, sx1 = cx - safe_w / 2, cx + safe_w / 2
    band = decor_band or (cy - safe_h / 2, cy + safe_h / 2)
    m = (band[0] + band[1]) / 2
    spots = [(sx0 - spider_px * 3.2, m + spider_px * 0.8, -20, 1.2),
             (sx1 + spider_px * 3.0, m - spider_px * 0.6, 200, 1.1),
             (sx0 - spider_px * 7.5, m - spider_px * 1.2, 30, 0.9),
             (sx1 + spider_px * 7.2, m + spider_px * 1.1, 160, 0.95),
             (spider_px * 2.5, H - spider_px * 2.5, -60, 1.0),
             (W - spider_px * 2.5, spider_px * 2.5, 120, 1.0),
             (W * 0.32, H - spider_px * 3, -100, 0.8),
             (W * 0.7, spider_px * 3, 80, 0.85)]
    scatter_spiders(ax, spots, spider_px)
    burst(ax, sx0 - spider_px * 5.5, m + spider_px * 2.4, spider_px * 2.0, "БАМ!", rot=-12)
    burst(ax, sx1 + spider_px * 5.2, m - spider_px * 2.4, spider_px * 2.0, "ХРУМ!", fill=RED, tcol=GOLD, rot=10)
    # центр: банка + слово + слоган + расписание
    h = safe_h
    jar(ax, cx - safe_w * 0.36, cy, h * 0.9, "neuronka", z=20)
    tx = cx + safe_w * 0.14
    wm = min(h * 0.3, safe_w * 0.1)                  # надпись не налезает на банку
    wordmark(ax, tx, cy + h * 0.17, wm, rot=3)
    text(ax, tx, cy - h * 0.1, TAGLINE, min(h * 0.075, wm * 0.25), CREAM, stroke=0.18, shadow=False, font=FONT_B)
    pill(ax, tx, cy - h * 0.3, SCHEDULE, min(h * 0.055, wm * 0.19))
    save(fig, name)


def vk_cover():
    W, H = 1920, 768
    fig, ax = canvas(W, H)
    cx, cy = W / 2, H / 2 - 30
    backdrop(ax, W, H, cx, cy)
    rays(ax, cx, cy, W, 32, (GOLD, RED), alpha=0.10)
    halftone(ax, W, H, cx, cy, color=GOLD, step=22, rmax=5, alpha=0.35, inner=0.3)
    scatter_spiders(ax, [(130, 520, -30, 1.1), (180, 210, 40, 0.9), (1790, 250, 200, 1.1),
                         (1760, 560, 150, 0.9)], 34)
    burst(ax, 330, 600, 70, "БАМ!", rot=-12)
    burst(ax, 1590, 170, 70, "ХРУМ!", fill=RED, tcol=GOLD, rot=10)
    jar(ax, 520, cy, 430, "neuronka")
    wordmark(ax, 1110, cy + 85, 140, rot=3)
    text(ax, 1110, cy - 50, TAGLINE, 36, CREAM, stroke=0.18, shadow=False, font=FONT_B)
    pill(ax, 1110, cy - 145, SCHEDULE, 27)
    save(fig, "vk_cover_1920x768.png")


def vertical_cover(name="vk_live_cover_1080x1920.png"):
    W, H = 1080, 1920
    fig, ax = canvas(W, H)
    cx, cy = W / 2, H / 2
    backdrop(ax, W, H, cx, cy + 100)
    rays(ax, cx, cy + 100, H, 28, (GOLD, RED), alpha=0.13)
    halftone(ax, W, H, cx, cy, color=GOLD, step=30, rmax=7, alpha=0.35, inner=0.3)
    wordmark(ax, cx, 1560, 150, rot=3, stacked=True)
    jar(ax, cx, 900, 620, "neuronka")
    text(ax, cx, 470, "12 ПАУКОВ · 1 БАНКА", 54, CREAM, stroke=0.18, shadow=False, font=FONT_B)
    text(ax, cx, 395, "ОСТАНЕТСЯ ОДИН", 70, RED, stroke=0.16, shadow=False)
    pill(ax, cx, 300, "09:00 и 13:00 МСК", 34)
    scatter_spiders(ax, [(150, 1180, -40, 1.0), (930, 640, 140, 1.0), (170, 620, 60, 0.8),
                         (900, 1200, 220, 0.85)], 36)
    burst(ax, 860, 1240 + 120, 85, "ЧАВК!", rot=12)
    save(fig, name)


def theme_decor(ax, W, H, decor, z=3):
    """Декор постеров тематического сезона: decor — список из "cobwebs", "bats", "pixels", "filmstrip",
    "spotlights", "petals" (значки — отдельно)."""
    if "spotlights" in decor:                                # лучи прожекторов из нижних углов
        for x0, ang in ((0.0, 62), (W, 118)):
            for spread, al in ((14, 0.07), (8, 0.09)):
                a1, a2 = np.radians(ang - spread), np.radians(ang + spread)
                L = 1.6 * H
                ax.add_patch(Polygon([(x0, 0), (x0 + L * np.cos(a1), L * np.sin(a1)),
                                      (x0 + L * np.cos(a2), L * np.sin(a2))], closed=True,
                                     fc=(1.0, 0.93, 0.75), alpha=al, ec="none", zorder=z - 0.5))
    if "filmstrip" in decor:                                 # киноплёнка по левому и правому краю
        sw, hole, pitch = 0.055 * W, 0.022 * W, 0.05 * W
        for x0 in (0.0, W - sw):
            ax.add_patch(Rectangle((x0, 0), sw, H, fc=(0.02, 0.02, 0.025), alpha=0.85, ec="none", zorder=z))
            y = pitch * 0.3
            while y < H:
                ax.add_patch(FancyBboxPatch((x0 + sw * 0.28, y), sw * 0.44, hole, boxstyle="round,pad=0,rounding_size=4",
                                            fc=(0.96, 0.93, 0.85), alpha=0.8, ec="none", zorder=z + 0.1))
                y += pitch
    if "pixels" in decor:                                    # россыпь цветных «пикселей» по краям
        rng = np.random.default_rng(8)
        cols = [(0.16, 0.89, 1.0), (1.0, 0.24, 0.94), (0.49, 1.0, 0.23), (1.0, 0.82, 0.24)]
        for _ in range(140):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            if abs(x - W / 2) < W * 0.3 and abs(y - H / 2) < H * 0.32:
                continue
            s = rng.choice([12, 18, 24])
            ax.add_patch(Rectangle((x - x % 12, y - y % 12), s, s, fc=cols[rng.integers(0, 4)],
                                   alpha=rng.uniform(0.35, 0.9), ec="none", zorder=z))
    if "petals" in decor:                                    # лепестки сакуры по краям постера
        rng = np.random.default_rng(17)
        for _ in range(46):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            if abs(x - W / 2) < W * 0.3 and abs(y - H / 2) < H * 0.3:
                continue
            for a in look.petal_shape(x, y, rng.uniform(26, 52), rng.uniform(0, 6.28), 1, 1,
                                      al=rng.uniform(0.6, 0.95), z=z):
                ax.add_artist(a)
    if "cobwebs" in decor:
        for corner, s in (((0, H), 300), ((W, H), 260), ((0, 0), 220), ((W, 0), 240)):
            for a in look.cobweb(corner, s, 1, 1, al=0.35, z=z):
                ax.add_artist(a)
    if "bats" in decor:
        rng = np.random.default_rng(31)
        for k in range(6):
            x, y = rng.uniform(0.12, 0.88) * W, rng.uniform(0.55, 0.9) * H
            for a in look.bat_shape(x, y, rng.uniform(50, 90), rng.uniform(-1, 1), 1, 1, al=0.85, z=z + 0.5):
                ax.add_artist(a)


def _costumes(theme, ids=None):
    """Костюмы темы — по составу сезона (как в роликах): распределение зависит от того, кто играет."""
    pool = [ROSTER[i] for i in (ids or []) if i in ROSTER] or list(ROSTER.values())
    return themes.costume_map(theme, pool)


def announce(season=1, champ=None, name="announce_1080.png", theme=None, ids=None):
    """Квадратная картинка «Сезон N — старт!» для Telegram, VK, Дзен. champ — id действующего чемпиона.
    theme — тема сезона: свои цвета, декор, костюмы и подписи."""
    P = themes.get(theme)["post"]["poster"]
    if P:
        return announce_themed(season, champ, name, theme, P, ids)
    W = 1080
    fig, ax = canvas(W, W)
    c = W / 2
    backdrop(ax, W, W, c, c)
    rays(ax, c, c, W, 28, (GOLD, RED), alpha=0.14)
    halftone(ax, W, W, c, c, color=GOLD, step=28, rmax=7, alpha=0.35, inner=0.3)
    wordmark(ax, c, 930, 120, rot=3)
    jar(ax, c, 540, 520, champ or "neuronka", crown=bool(champ))
    text(ax, c, 200, f"СЕЗОН {season} — СТАРТ!", 72, RED, stroke=0.16, shadow=False)
    sub = (f"защитит ли корону {ROSTER[champ]['name']}?" if champ else "болей за паука в комментах")
    text(ax, c, 115, sub, 36 if len(sub) <= 30 else 30, CREAM, stroke=0.18, shadow=False, font=FONT_B)
    scatter_spiders(ax, [(140, 650, -30, 1.0), (940, 420, 150, 1.0)], 34)
    burst(ax, 900, 720, 80, "БАМ!", rot=-10)
    save(fig, name)


def announce_themed(season, champ, name, theme, P, ids=None):
    W = 1080
    fig, ax = canvas(W, W)
    c = W / 2
    backdrop(ax, W, W, c, c, *P["bg"])
    ax.add_patch(Circle((c, 560), 330, fc=(1.0, 0.75, 0.35), alpha=0.10, ec="none", zorder=1))
    ax.add_patch(Circle((c, 560), 270, fc=(1.0, 0.82, 0.5), alpha=0.16, ec="none", zorder=1))
    rays(ax, c, c, W, 28, P["rays"], alpha=0.12)
    halftone(ax, W, W, c, c, color=P["dots"], step=28, rmax=7, alpha=0.3, inner=0.3)
    theme_decor(ax, W, W, P["decor"])
    cost = _costumes(theme, ids)
    sid = champ or "neuronka"
    wordmark(ax, c, 945, 112, rot=3)
    text(ax, c, 850, P["title"], 46, P["dots"], stroke=0.16, shadow=False, font=FONT_B, rot=2)
    jar(ax, c, 520, 470, sid, crown=bool(champ), lid=P["lid"], costume=cost.get(sid))
    text(ax, c, 200, f"СЕЗОН {season} — СТАРТ!", 72, RED, stroke=0.16, shadow=False)
    sub = (f"защитит ли корону {ROSTER[champ]['name']}?" if champ else P["sub"])
    text(ax, c, 115, sub, 36 if len(sub) <= 30 else 30, P["sub_color"], stroke=0.18, shadow=False, font=FONT_B)
    for k, (x, y, ang, sc) in enumerate([(150, 640, -30, 1.0), (930, 410, 150, 1.0)]):
        s2 = CAST[(k + 1) % len(CAST)]
        spider(ax, (x, y), np.radians(ang), 36 * sc, s2, phase=k * 0.9, z=12 + k, costume=cost.get(s2))
    if "icon" in P["decor"]:
        for (x, y, r) in ((185, 330, 52), (900, 300, 40), (840, 690, 30)):
            for a in look.icon(themes.get(theme)["icon"], x, y, r, 1, 1, z=25):
                ax.add_artist(a)
    burst(ax, 900, 760, 80, P["burst"], fill=CREAM, rot=-10)
    save(fig, name)
    pixelate(name, P.get("pixelate"))


def no_spoilers_card(ids, stage_label, name="no_spoilers_1080.png"):
    """Пост об обновлении «без спойлеров»: 12 равных пауков по кругу и «НА КОГО СТАВИШЬ?» в центре.
    ids — участники ближайшего боя, stage_label — подпись под заголовком («ОТБОР #4 · БАНКА ВАРЕНЬЯ»)."""
    W = 1080
    fig, ax = canvas(W, W)
    cx, cy = W / 2, 470
    backdrop(ax, W, W, cx, cy)
    rays(ax, cx, cy, W, 28, (GOLD, RED), alpha=0.12)
    halftone(ax, W, W, cx, cy, color=GOLD, step=28, rmax=6, alpha=0.3, inner=0.35)
    wordmark(ax, cx, 1028, 52, rot=2)
    pill(ax, cx, 962, "ОБНОВЛЕНИЕ", 24, fill=RED)
    text(ax, cx, 885, "БЕЗ СПОЙЛЕРОВ", 82, CREAM, stroke=0.15)
    burst(ax, cx, cy, 190, None, fill=CREAM, rot=-8, spikes=14, z=30)
    text(ax, cx, cy + 34, "НА КОГО", 54, RED, stroke=0.12, shadow=False, rot=-4, z=32)
    text(ax, cx, cy - 32, "СТАВИШЬ?", 54, RED, stroke=0.12, shadow=False, rot=-4, z=32)
    rx, ry = 395, 268
    for k, sid in enumerate(ids[:12]):
        th = np.pi / 2 - 2 * np.pi * k / 12
        x, y = cx + rx * np.cos(th), cy + ry * np.sin(th)
        spider(ax, (x, y + 8), th + np.pi, 21, sid, phase=k * 0.8, z=12 + k)
        nm = ROSTER[sid]["name"]
        text(ax, x, y - 44, nm, 21 if len(nm) <= 9 else 18, "white", stroke=0.2, shadow=False, font=FONT_B, z=40)
    text(ax, cx, 112, stage_label, 30, GOLD, stroke=0.16, shadow=False, font=FONT_B)
    text(ax, cx, 52, "кто победит — узнаешь только на последнем вылете", 27, CREAM, stroke=0.18,
         shadow=False, font=FONT_B)
    save(fig, name)


def season_cast(season, pools, loc_names, champ=None, name="season_cast.png", theme=None, labels=None, footer=None):
    """Постер «Участники сезона N»: 4 банки по 12 пауков (1080×1350). pools — списки id по отборам.
    В тематическом сезоне — цвета темы и пауки в костюмах (подпись костюма под именем)."""
    W, H = 1080, 1350
    P = themes.get(theme)["post"]["poster"]
    cost = _costumes(theme, [sid for ids in pools for sid in ids])
    fig, ax = canvas(W, H)
    backdrop(ax, W, H, W / 2, H / 2, *(P["bg"] if P else ("#2a170c", "#060406")))
    halftone(ax, W, H, W / 2, H / 2, color=P["dots"] if P else GOLD, step=26, rmax=5, alpha=0.3, inner=0.35)
    if P and "cobwebs" in P["decor"]:
        for corner, s in (((0, H), 240), ((W, H), 240)):
            for a in look.cobweb(corner, s, 1, 1, al=0.35, z=3):
                ax.add_artist(a)
    wordmark(ax, W / 2, H - 70, 64, rot=2)
    head = f"{P['title']} · УЧАСТНИКИ СЕЗОНА {season}" if P else f"УЧАСТНИКИ СЕЗОНА {season}"
    text(ax, W / 2, H - 135, head, 32 if not P else 28, P["sub_color"] if P else CREAM, stroke=0.18, shadow=False,
         font=FONT_B)
    top, bottom = H - 170, 95
    bh = (top - bottom) / 4
    cw = (W - 40) / 6
    for k, ids in enumerate(pools[:4]):
        y1 = top - k * bh
        ax.add_patch(FancyBboxPatch((22, y1 - bh + 8), W - 44, bh - 14, boxstyle="round,pad=0,rounding_size=20",
                                    fc=(0.08, 0.06, 0.06, 0.82), ec=(1, 1, 1, 0.22), lw=2, zorder=4))
        lab = labels[k] if labels else f"ОТБОР #{k + 1} · {loc_names[k].upper()}"
        pill(ax, W / 2, y1 - 6, lab, 18, fill=P["pill"] if P else RED, z=40)
        for j, sid in enumerate(ids[:12]):
            col, row = j % 6, j // 6
            x = 20 + cw * (col + 0.5)
            y = y1 - 62 - row * (bh - 40) / 2
            spider(ax, (x, y + 4 + (4 if P else 0)), np.pi / 2 + 0.3, 13, sid, phase=j * 0.7, crown=(sid == champ),
                   z=10, costume=cost.get(sid))
            nm = ROSTER[sid]["name"]
            text(ax, x, y - 34 if P else y - 36, nm, 17 if len(nm) <= 10 else 15, GOLD if sid == champ else CREAM,
                 stroke=0.14, shadow=False, font=FONT_B, z=30)
            if P and cost.get(sid):
                text(ax, x, y - 52, themes.costume_name(cost[sid], ROSTER[sid]["g"] == "f"), 12, P["sub_color"],
                     stroke=0.12, shadow=False, font=FONT_B, z=30)
    foot = footer or "за кого болеешь? пиши имя в комментах"
    text(ax, W / 2, 50, foot, 30 * min(1.0, 40 / max(len(foot), 1)), RED, stroke=0.16, shadow=False)
    save(fig, name)
    pixelate(name, (P or {}).get("pixelate"))


def season_results(res, loc_names, name="season_results.png", theme=None):
    """Постер «Итоги сезона N» (1080×1350): чемпион в короне в банке, финалисты, обжора, любимцы зрителей.
    res — снимок из season_posts.save_results; loc_names — названия 4 банок отборов."""
    W, H = 1080, 1350
    P = themes.get(theme)["post"]["poster"]
    cost = _costumes(theme, res.get("pool"))
    fig, ax = canvas(W, H)
    c = W / 2
    bg = P["bg"] if P else ("#2a170c", "#060406")
    backdrop(ax, W, H, c, 860, *bg)
    rays(ax, c, 860, H, 28, P["rays"] if P else (GOLD, RED), alpha=0.13)
    halftone(ax, W, H, c, 860, color=P["dots"] if P else GOLD, step=28, rmax=6, alpha=0.3, inner=0.3)
    if P:
        theme_decor(ax, W, H, [d for d in P["decor"] if d != "icon"])
    wordmark(ax, c, H - 66, 66, rot=2)
    text(ax, c, H - 150, f"ИТОГИ СЕЗОНА {res['season']}", 64, CREAM, stroke=0.16)
    if P:
        pill(ax, c, H - 218, P["title"], 22, fill=P["pill"])
    champ = res["champion"]
    fem = ROSTER[champ].get("g") == "f"
    ax.add_patch(Circle((c, 850), 250, fc=GOLD, alpha=0.10, ec="none", zorder=4))
    jar(ax, c, 845, 420, champ, crown=True, lid=P["lid"] if P else RED, costume=cost.get(champ), label=False)
    burst(ax, 850, 1000, 80, None, fill=GOLD, rot=-12, z=40)
    text(ax, 850, 1000, "№1", 54, INK, stroke=0.0, shadow=False, rot=-6, z=41)
    nm = ROSTER[champ]["name"].upper()
    text(ax, c, 572, nm, 104 if len(nm) <= 9 else 84 if len(nm) <= 12 else 66, GOLD, stroke=0.14)
    titles = res.get("titles", 1)
    sub = ("ЧЕМПИОНКА" if fem else "ЧЕМПИОН") + f" СЕЗОНА {res['season']}"
    if titles > 1:
        sub += f" · {titles}-Й ТИТУЛ"
    text(ax, c, 494, sub, 36, CREAM, stroke=0.16, shadow=False, font=FONT_B)
    g, k = res.get("growth"), res.get("champ_kills") or 0
    if g:
        gs = f"{g:.1f}".replace(".", ",")
        stat = (f"в финале {'слопала' if fem else 'слопал'} {k} · рост ×{gs}" if k else f"рост ×{gs} за финал")
        text(ax, c, 446, stat, 28, "white", stroke=0.16, shadow=False, font=FONT_B)

    def card(x0, w, title, rows):
        ax.add_patch(FancyBboxPatch((x0, 96), w, 302, boxstyle="round,pad=0,rounding_size=20",
                                    fc=(0.08, 0.06, 0.06, 0.85), ec=(1, 1, 1, 0.25), lw=2, zorder=30))
        text(ax, x0 + w / 2, 370, title, 20, P["sub_color"] if P else GOLD, stroke=0.14, shadow=False,
             font=FONT_B, z=31)
        step = 232 / max(len(rows), 1)
        for i, (main, small) in enumerate(rows):
            y = 340 - step * (i + 0.5)
            text(ax, x0 + w / 2, y + (8 if small else 0), main, 25 if len(main) <= 11 else 21, "white",
                 stroke=0.14, shadow=False, font=FONT_B, z=31)
            if small:
                text(ax, x0 + w / 2, y - 18, small, 15, CREAM, stroke=0.12, shadow=False, font=FONT_B, z=31)

    qual = [(ROSTER[sid]["name"], loc_names[i] if i < len(loc_names) else "")
            for i, sid in enumerate(res.get("qualified", [])[:4])]
    eat = res.get("top_eaters") or []
    fans = res.get("fans") or []
    cards = [("ПОБЕДИТЕЛИ ОТБОРОВ", qual)]
    if eat:
        sid, kk = eat[0]
        rows = [(ROSTER[sid]["name"], f"слопал{'а' if ROSTER[sid].get('g') == 'f' else ''} {kk} за сезон")]
        rows += [(ROSTER[s2]["name"], f"{k2} за сезон") for s2, k2 in eat[1:3]]
        cards.append(("ГЛАВНЫЕ ОБЖОРЫ", rows))
    if fans:
        cards.append(("ЛЮБИМЦЫ ЗРИТЕЛЕЙ", [(ROSTER[s2]["name"], "") for s2, _ in fans[:3]]))
    gap = 16
    w = (W - 44 - gap * (len(cards) - 1)) / len(cards)
    for i, (title, rows) in enumerate(cards):
        card(22 + i * (w + gap), w, title, rows)
    text(ax, c, 52, "финал целиком — на YouTube «Лига Банки»", 28, RED, stroke=0.16, shadow=False)
    save(fig, name)
    k = (P or {}).get("pixelate")
    pixelate(name, max(2, k // 2) if k else None)      # мягче, чем у анонса: мелкие подписи должны читаться


def pixelate(name, k):
    """Постер «в пикселях» (тема 8 бит): уменьшение с усреднением и увеличение без сглаживания."""
    if not k:
        return
    from PIL import Image
    path = Path(name) if Path(name).is_absolute() else OUT / name
    im = Image.open(path)
    w, h = im.size
    im.resize((w // k, h // k), Image.BOX).resize((w // k * k, h // k * k), Image.NEAREST).resize((w, h)).save(path)


def cast_sheet():
    """Постер «Участники лиги»: 12 персонажей с именами и коронными фразами (1080×1350, для постов)."""
    W, H = 1080, 1350
    fig, ax = canvas(W, H)
    backdrop(ax, W, H, W / 2, H / 2)
    halftone(ax, W, H, W / 2, H / 2, color=GOLD, step=26, rmax=5, alpha=0.3, inner=0.35)
    wordmark(ax, W / 2, H - 95, 76, rot=2)
    text(ax, W / 2, H - 175, "УЧАСТНИКИ ЛИГИ · ЧАСТЬ 1", 30, CREAM, stroke=0.18, shadow=False, font=FONT_B)
    ids = ["neuronka", "dushnila", "coach", "kriptan", "deadline", "cashback",
           "itshnik", "tarolog", "deploy", "captcha", "pvz", "boomer"]
    for k, sid in enumerate(ids):
        col, row = k % 3, k // 3
        x = 190 + col * 350
        y = H - 330 - row * 265
        ax.add_patch(FancyBboxPatch((x - 155, y - 120), 310, 235, boxstyle="round,pad=0,rounding_size=22",
                                    fc=(0.08, 0.06, 0.06, 0.85), ec=GOLD if k == 0 else (1, 1, 1, 0.25),
                                    lw=2.5, zorder=5))
        spider(ax, (x, y + 22), np.pi / 2 + 0.3, 30, sid, phase=k, z=10)
        text(ax, x, y - 62, ROSTER[sid]["name"], 30, GOLD, stroke=0.14, shadow=False, z=30)
        text(ax, x, y - 97, ROSTER[sid]["tag"], 16, CREAM, stroke=0.0, shadow=False, font=FONT_B, z=30)
    text(ax, W / 2, 60, "за кого болеешь? пиши имя в комментах", 30, RED, stroke=0.16, shadow=False)
    save(fig, "cast_sheet_1080x1350.png")


def jingles():
    """Фирменный джингл в трёх тембрах — для превью и согласования звука."""
    from scipy.io import wavfile
    from src.audio import jingle, SR
    for timbre in ("pluck", "brass", "marimba"):
        x = jingle(220.0, timbre)
        x = x / np.abs(x).max() * 0.9
        wavfile.write(OUT / f"jingle_{timbre}.wav", SR, (x * 32767).astype(np.int16))
        print("  ", f"jingle_{timbre}.wav")


def main():
    print("бренд-кит → brand/")
    logo_full()
    logo_icon()
    logo_icon("avatar_800.png", 800, transparent=False, bg=True)
    watermark()
    wide_banner(2560, 1440, 1546, 423, "youtube_banner_2560x1440.png", 40)
    wide_banner(1920, 1080, 1300, 520, "wide_1920x1080.png", 38)
    vk_cover()
    vertical_cover()
    announce()
    cast_sheet()
    jingles()


if __name__ == "__main__":
    main()
