"""Сцена «ПАУКОЛИТИ!»: победитель на две секунды предстаёт спортсменкой — вырезка в духе файтингов.

По низу кадра въезжает косая плашка с паучихой-спортсменкой: вид сбоку, лицом к жертве, форма цвета
паука, за спиной четыре паучьи лапки, на повязке — паучьи глазки. Готовность → замах → удар → снаряд
(мяч, шайба, волна, лента) прилетает в жертву ровно к первой оторванной лапе → поза победы.
Мультяшно и без крови; форма спортивная, закрытая.

Фигура строится скелетом (углы суставов в градусах: 0 — вперёд, к жертве; 90 — вверх) в своих
единицах (рост ≈ 1, земля y = 0) и переводится в оверлей кадра (0..1) одним аффинным преобразованием.

Тайминг (кадры от начала сцены) общий с short_gen: SPAN — длина стоп-кадра, HIT — попадание
(с этого кадра отлетают лапы жертвы).
"""
from __future__ import annotations

import colorsys
import zlib

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.transforms import Affine2D

SPAN, HIT = 60, 16          # длина сцены и кадр попадания
LAUNCH = 11                 # кадр, когда снаряд срывается
OUT = (0.09, 0.05, 0.08)    # контур
ASP = 1920 / 1080           # высота кадра / ширина

# ------------------------------------------------------------------ скелет (рост ≈ 1)
L_THIGH, L_SHIN, L_FOOT = 0.245, 0.235, 0.075
L_TORSO, L_UARM, L_FARM = 0.29, 0.155, 0.145
RH = 0.068                  # радиус головы

KEYS = [(0, "ready"), (5, "ready"), (9, "wind"), (10, "wind"), (11.5, "strike"),
        (18, "follow"), (30, "follow"), (38, "win"), (SPAN, "win")]

# torso — наклон спины; head — доворот головы (+ вверх); s/e — плечо/предплечье, h/k — бедро/голень;
# f — ближняя (передняя) сторона, b — дальняя; pf/pb — носок вытянут (0..1); dy — прыжок;
# prop — угол снаряда в руке (ракетка, клюшка, палочка ленты); spread — паучьи лапки врастопырку.
SPORTS = {
    "boxing": dict(
        name="БОКСЁРША", proj="wave", src="hand", styles=("pony", "braid"),
        outfit=dict(top="c", bottom="c2", sleeve="none", legs="shorts", shoes="w", socks=None,
                    gloves=True, stripe="a"),
        accent="#e8333a",
        poses=dict(
            ready=dict(torso=80, head=-5, sf=-55, ef=95, sb=-60, eb=92, hf=-65, kf=-100, hb=-120, kb=-95),
            wind=dict(torso=66, head=-6, sf=-105, ef=-20, sb=-58, eb=90, hf=-38, kf=-108, hb=-136, kb=-80),
            strike=dict(torso=100, head=16, sf=62, ef=72, sb=-64, eb=88, hf=-78, kf=-88, hb=-120,
                        kb=-112, pb=0.7, dy=0.03),
            win=dict(torso=92, head=12, sf=80, ef=96, sb=-128, eb=-24, hf=-80, kf=-95, hb=-100, kb=-90,
                     spread=1),
        )),
    "tennis": dict(
        name="ТЕННИСИСТКА", proj="tennis", src="racket", styles=("pony", "braid", "bob"),
        outfit=dict(top="w", bottom="c", sleeve="none", legs="bare", skirt=True, shoes="w", socks="w",
                    stripe="c"),
        accent="#f4f4f0",
        poses=dict(
            ready=dict(torso=76, head=-4, sf=-58, ef=-4, prop=22, sb=-68, eb=2, hf=-60, kf=-104, hb=-120, kb=-82),
            wind=dict(torso=100, head=22, sf=165, ef=95, prop=-100, sb=80, eb=88, hf=-55, kf=-114, hb=-124,
                      kb=-86),
            strike=dict(torso=80, head=24, sf=62, ef=58, prop=62, sb=-40, eb=-62, hf=-76, kf=-96, hb=-142,
                        kb=-168, pf=0.8, pb=1, dy=0.08),
            follow=dict(torso=76, head=10, sf=-35, ef=-70, prop=-120, sb=-30, eb=40, hf=-80, kf=-95, hb=-120,
                        kb=-120, pb=0.8, dy=0.0),
            win=dict(torso=90, head=15, sf=80, ef=100, prop=100, sb=-55, eb=62, hf=-84, kf=-91, hb=-100,
                     kb=-94, spread=1),
        )),
    "volley": dict(
        name="ВОЛЕЙБОЛИСТКА", proj="volley", src="hand", styles=("pony", "braid", "bob"),
        outfit=dict(top="c", bottom="c2", sleeve="short", legs="shorts", shoes="w", socks="w",
                    kneepads=True, stripe="a"),
        accent="#ffd23f",
        poses=dict(
            ready=dict(torso=60, head=6, sf=-150, ef=-156, sb=-145, eb=-150, hf=-45, kf=-110, hb=-125, kb=-80),
            wind=dict(torso=98, head=20, sf=125, ef=160, sb=76, eb=86, hf=-56, kf=-126, hb=-104, kb=-150,
                      pf=0.8, pb=0.8, dy=0.13),
            strike=dict(torso=72, head=6, sf=52, ef=44, sb=-70, eb=-40, hf=-70, kf=-100, hb=-115, kb=-140,
                        pf=0.8, pb=0.8, dy=0.11),
            follow=dict(torso=74, head=4, sf=-40, ef=-60, sb=-80, eb=-60, hf=-62, kf=-104, hb=-118, kb=-96,
                        dy=0.0),
            win=dict(torso=92, head=18, sf=70, ef=85, sb=110, eb=96, hf=-80, kf=-92, hb=-100, kb=-90, spread=1),
        )),
    "gym": dict(
        name="ГИМНАСТКА", proj="ribbon", src="stick", styles=("bun",),
        outfit=dict(top="c", bottom="c", sleeve="long", legs="leggings", shoes="skin", socks=None,
                    stripe="a", sparkle=True),
        accent="#ff5fa2",
        poses=dict(
            ready=dict(torso=94, head=6, sf=25, ef=40, prop=60, sb=160, eb=150, hf=-75, kf=-70, pf=1,
                       hb=-92, kb=-92, pb=0.3),
            wind=dict(torso=102, head=20, sf=120, ef=130, prop=145, sb=100, eb=110, hf=0, kf=-95, pf=1,
                      hb=-90, kb=-90, pb=0.8),
            strike=dict(torso=92, head=10, sf=32, ef=26, prop=22, sb=165, eb=170, hf=8, kf=12, pf=1,
                        hb=-172, kb=-176, pb=1, dy=0.14),
            win=dict(torso=72, head=24, sf=36, ef=46, prop=70, sb=168, eb=176, hf=-90, kf=-90, pf=0.2,
                     hb=-186, kb=-192, pb=1, spread=1),
        )),
    "karate": dict(
        name="КАРАТИСТКА", proj="crescent", src="foot", styles=("pony", "braid", "bob"),
        outfit=dict(top="w", bottom="w", sleeve="gi", legs="gi", shoes="skin", socks=None, belt="k"),
        accent="#ffffff",
        poses=dict(
            ready=dict(torso=86, head=-3, sf=-30, ef=35, sb=-115, eb=-10, hf=-55, kf=-98, hb=-128, kb=-92),
            wind=dict(torso=100, head=0, sf=-60, ef=80, sb=-110, eb=20, hf=25, kf=-115, pf=0.3, hb=-95, kb=-88),
            strike=dict(torso=126, head=-26, sf=-70, ef=-12, sb=-150, eb=-160, hf=32, kf=32, hb=-98, kb=-92),
            win=dict(torso=88, head=0, sf=8, ef=8, sb=-115, eb=-10, hf=-55, kf=-98, hb=-128, kb=-92, spread=1),
        )),
    "hockey": dict(
        name="ХОККЕИСТКА", proj="puck", src="blade", styles=("pony", "braid"),
        outfit=dict(top="c", bottom="c2", sleeve="long", legs="pants", shoes="k", socks="c", skates=True,
                    stripe="w"),
        accent="#f4f4f0",
        poses=dict(
            ready=dict(torso=54, head=26, sf=-75, ef=-40, prop=-55, sb=-60, eb=-70, hf=-50, kf=-110, hb=-130,
                       kb=-95),
            wind=dict(torso=74, head=14, sf=150, ef=125, prop=120, sb=120, eb=115, hf=-55, kf=-105, hb=-125,
                      kb=-90),
            strike=dict(torso=52, head=30, sf=-60, ef=-45, prop=-38, sb=-50, eb=-60, hf=-42, kf=-110, hb=-140,
                        kb=-100),
            follow=dict(torso=70, head=18, sf=40, ef=52, prop=58, sb=10, eb=40, hf=-50, kf=-106, hb=-135,
                        kb=-96),
            win=dict(torso=88, head=15, sf=85, ef=95, prop=95, sb=60, eb=120, hf=-80, kf=-95, hb=-100, kb=-90,
                     spread=1),
        )),
    "football": dict(
        name="ФУТБОЛИСТКА", proj="football", src="foot", styles=("pony", "braid", "bob"),
        outfit=dict(top="c", bottom="w", sleeve="short", legs="shorts", shoes="k", socks="c", stripe="w"),
        accent="#f4f4f0",
        poses=dict(
            ready=dict(torso=82, head=-5, sf=-60, ef=-80, sb=-120, eb=-100, hf=-80, kf=-95, hb=-105, kb=-95),
            wind=dict(torso=70, head=-10, sf=10, ef=-10, sb=-150, eb=-140, hf=-130, kf=-175, pf=1, hb=-92, kb=-88),
            strike=dict(torso=108, head=-15, sf=-40, ef=-60, sb=170, eb=160, hf=25, kf=30, pf=1, hb=-95, kb=-88),
            win=dict(torso=85, head=15, sf=5, ef=8, sb=175, eb=178, hf=-70, kf=-100, hb=-115, kb=-85, spread=1),
        )),
}
SPORT_IDS = list(SPORTS)

SKINS = ["#f7dcc8", "#f0c7a6", "#e2ab84", "#c88d64", "#a06a45", "#7a4e33"]
HAIRS = ["#1c181d", "#3a2318", "#5e3420", "#9a4a24", "#d9b56a", "#efe4cf", "#e0558f", "#2fb3ad"]
IRIS = ["#3b6fd1", "#2f8f5a", "#7a4a2a", "#8b45c7", "#1f9bb5"]


# ------------------------------------------------------------------ геометрия
def _u(a):
    r = np.radians(a)
    return np.array([np.cos(r), np.sin(r)])


def _rot(pts, ang, at=(0.0, 0.0)):
    r = np.radians(ang)
    c, s = np.cos(r), np.sin(r)
    return np.asarray(pts, float) @ np.array([[c, s], [-s, c]]) + np.asarray(at, float)


def chaikin(p, it=2):
    p = np.asarray(p, float)
    for _ in range(it):
        q = np.roll(p, -1, 0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def chaikin_open(p, it=2):
    p = np.asarray(p, float)
    for _ in range(it):
        a, b = p[:-1], p[1:]
        p = np.r_[p[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2), p[-1:]]
    return p


def capsule(p, q, r1, r2, n=7):
    """Сужающаяся «сосиска» от p (радиус r1) до q (радиус r2)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    ln = float(np.hypot(*d)) + 1e-9
    ang = np.arctan2(d[1], d[0])
    phi = np.arccos(np.clip((r1 - r2) / ln, -0.95, 0.95))
    aq = np.linspace(ang - phi, ang + phi, n)
    ap = np.linspace(ang + phi, ang + 2 * np.pi - phi, n)
    return np.r_[q + r2 * np.c_[np.cos(aq), np.sin(aq)], p + r1 * np.c_[np.cos(ap), np.sin(ap)]]


def circ(c, r, n=22, ry=None):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(c, float) + np.c_[r * np.cos(a), (ry or r) * np.sin(a)]


def bez(p0, p1, p2, t):
    t = np.asarray(t, float)[..., None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


# корпус в своей системе: v — вперёд, u — вверх по спине (от таза)
TORSO = chaikin([(-0.06, -0.04), (-0.084, 0.025), (-0.07, 0.085), (-0.046, 0.14), (-0.052, 0.2),
                 (-0.05, 0.27), (-0.02, 0.305), (0.025, 0.305), (0.042, 0.272), (0.066, 0.232),
                 (0.071, 0.198), (0.05, 0.162), (0.033, 0.13), (0.04, 0.07), (0.062, 0.01),
                 (0.05, -0.04), (0.0, -0.06)])
SHORTS = chaikin([(-0.06, -0.04), (-0.084, 0.025), (-0.072, 0.09), (0.036, 0.1), (0.04, 0.07),
                  (0.062, 0.01), (0.05, -0.04), (0.0, -0.06)], 1)
GI = chaikin([(-0.07, -0.07), (-0.08, 0.03), (-0.062, 0.12), (-0.066, 0.22), (-0.055, 0.285),
              (-0.02, 0.31), (0.03, 0.31), (0.05, 0.27), (0.07, 0.22), (0.068, 0.16), (0.056, 0.1),
              (0.07, 0.0), (0.075, -0.07)], 1)
SKIRT = chaikin([(-0.064, 0.075), (0.048, 0.075), (0.085, -0.035), (0.095, -0.09), (-0.11, -0.09),
                 (-0.1, -0.035)], 1)

# профиль лица (в радиусах головы, лицом вправо)
FACE = chaikin([(0.55, 0.62), (0.88, 0.42), (0.97, 0.14), (0.97, 0.0), (1.02, -0.1), (1.14, -0.28),
                (1.0, -0.37), (0.99, -0.45), (1.02, -0.52), (0.95, -0.58), (0.98, -0.66), (0.88, -0.76),
                (0.9, -0.88), (0.74, -1.0), (0.3, -0.98), (-0.2, -0.62), (-0.1, 0.2)], 1)
HAIR_CAP = chaikin([(0.62, 0.66), (0.92, 0.62), (0.98, 0.42), (0.86, 0.5), (0.7, 0.58)]
                   + [tuple(1.13 * np.r_[np.cos(np.radians(a)), np.sin(np.radians(a))])
                      for a in np.linspace(48, 200, 12)]
                   + [(-0.98, -0.55), (-0.62, -0.52), (-0.32, -0.1), (0.05, 0.36), (0.38, 0.55)], 1)
HAIR_BOB = chaikin([(0.62, 0.66), (0.95, 0.6), (1.0, 0.36), (0.86, 0.48), (0.7, 0.58)]
                   + [tuple(1.15 * np.r_[np.cos(np.radians(a)), np.sin(np.radians(a))])
                      for a in np.linspace(48, 215, 12)]
                   + [(-0.9, -1.05), (-0.28, -1.08), (0.0, -0.75), (0.04, -0.15), (0.2, 0.35),
                      (0.42, 0.56)], 1)


# ------------------------------------------------------------------ облик паучихи
def _rgb(c):
    return np.array(mcolors.to_rgb(c))


def vivid(c):
    """Сочный цвет формы из цвета паука: насыщенно и светло, но тот же оттенок."""
    h, s, v = colorsys.rgb_to_hsv(*_rgb(c))
    return np.array(colorsys.hsv_to_rgb(h, float(np.clip(s * 1.35, 0.78, 0.95)), float(np.clip(v * 1.7, 0.8, 0.97))))


def look_for(sid, color, sport=None):
    """Облик по id паука: вид спорта, кожа, причёска — всегда одни и те же для одного паука."""
    h = zlib.crc32(str(sid).encode())
    sport = sport if sport in SPORTS else SPORT_IDS[h % len(SPORT_IDS)]
    sp = SPORTS[sport]
    c = vivid(color)
    acc = _rgb(sp["accent"])
    ha, sa, _ = colorsys.rgb_to_hsv(*acc)
    hc = colorsys.rgb_to_hsv(*c)[0]
    if sa > 0.3 and min(abs(ha - hc), 1 - abs(ha - hc)) < 0.08:
        acc = _rgb("#ffcf3a")                  # акцент того же цвета, что паук, — берём золото
    h2, s2, v2 = colorsys.rgb_to_hsv(*c)
    c2 = np.array(colorsys.hsv_to_rgb(h2, s2, v2 * 0.6))                # шорты, повязка — тон темнее
    return dict(sport=sport, sid=str(sid), c=c, c2=c2, a=acc,
                body=_rgb(color), skin=_rgb(SKINS[(h >> 5) % len(SKINS)]),
                hair=_rgb(HAIRS[(h >> 9) % len(HAIRS)]), iris=_rgb(IRIS[(h >> 13) % len(IRIS)]),
                style=sp["styles"][(h >> 17) % len(sp["styles"])])


def _col(lk, token):
    if token is None:
        return None
    if isinstance(token, str) and token in ("c", "c2", "a", "skin"):
        return lk[token]
    return _rgb({"w": "#f6f4ee", "k": "#1d1b22"}.get(token, token))


# ------------------------------------------------------------------ позы
def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def pose_at(sport, age):
    P = SPORTS[sport]["poses"]
    keys = [(t, P.get(k) or (P["strike"] if k == "follow" else P["ready"])) for t, k in KEYS]
    age = min(max(age, 0.0), SPAN)
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t0 <= age <= t1:
            x = (age - t0) / max(t1 - t0, 1e-6)
            x = 1 - (1 - x) ** 3 if b is P["strike"] and a is not b else _smooth(x)
            break
    names = set(a) | set(b)
    out = {k: (1 - x) * a.get(k, 0.0) + x * b.get(k, 0.0) for k in names}
    hold = 1.0 if a is b else 0.0
    out["torso"] = out["torso"] + hold * 1.6 * np.sin(age * 0.33)      # дыхание в паузах
    return out


def _wrap(x):
    x = (x + 180.0) % 360.0 - 180.0
    return 180.0 if x == -180.0 else x


def natural(P):
    """Колени и локти гнутся только в свою сторону: если сустав вывернут, берём второе решение той же
    двухзвенной цепочки (ступня или кисть остаются на месте, колено уходит вперёд, локоть — куда надо)."""
    P = dict(P)
    for s in "fb":
        for a, b, lo, hi, L1, L2, sign in (("h" + s, "k" + s, 0.0, 150.0, L_THIGH, L_SHIN, 1),
                                           ("s" + s, "e" + s, 0.0, 155.0, L_UARM, L_FARM, -1)):
            flex = sign * _wrap(P[a] - P[b])          # колено: бедро − голень; локоть: предплечье − плечо
            if flex < lo:
                end = _u(P[a]) * L1 + _u(P[b]) * L2
                th = np.degrees(np.arctan2(end[1], end[0]))
                P[a], P[b] = 2 * th - P[a], 2 * th - P[b]
                flex = -flex
            if flex > hi:                             # пересогнут — разгибаем, не трогая плечо/бедро
                P[b] = P[a] - sign * hi
    return P


def solve(P):
    """Суставы позы в своих единицах; ступни на земле (y = 0), если не прыжок."""
    P = natural(P)
    T = P["torso"]
    hip = np.zeros(2)
    J = dict(T=T, hip=hip)
    J["neck"] = hip + _u(T) * L_TORSO
    J["sh"] = _rot([(0.0, 0.262)], T - 90, hip)[0]
    J["hrot"] = T - 90 + P.get("head", 0.0)
    J["head"] = J["neck"] + _u(T + 0.6 * P.get("head", 0.0)) * 0.098
    for s in "fb":
        J["el" + s] = J["sh"] + _u(P["s" + s]) * L_UARM
        J["hd" + s] = J["el" + s] + _u(P["e" + s]) * L_FARM
        J["kn" + s] = hip + _u(P["h" + s]) * L_THIGH
        J["an" + s] = J["kn" + s] + _u(P["k" + s]) * L_SHIN
        J["fa" + s] = P["k" + s] + 90 - 75 * P.get("p" + s, 0.0)
        J["to" + s] = J["an" + s] + _u(J["fa" + s]) * L_FOOT
    ground = min(J["anf"][1], J["anb"][1], J["tof"][1], J["tob"][1]) - 0.018
    lift = np.array([0.0, -ground + P.get("dy", 0.0)])
    for k, v in list(J.items()):
        if isinstance(v, np.ndarray):
            J[k] = v + lift
    J["prop"] = P.get("prop", 0.0)
    J["spread"] = P.get("spread", 0.0)
    J["ang"] = {k: P[k] for k in ("hf", "kf", "hb", "kb", "sf", "ef", "sb", "eb")}
    return J


def tip_of(lk, J):
    """Откуда срывается снаряд."""
    src = SPORTS[lk["sport"]]["src"]
    if src == "racket":
        return J["hdf"] + _u(J["prop"]) * 0.19
    if src == "stick":
        return J["hdf"] + _u(J["prop"]) * 0.13
    if src == "blade":
        end = J["hdf"] + _u(J["prop"]) * 0.42
        return end + _u(J["prop"] + 65) * 0.05
    if src == "foot":
        return J["tof"]
    return J["hdf"] + (J["hdf"] - J["elf"]) * 0.25


# ------------------------------------------------------------------ рисование
class _Layers:
    """Слои фигуры: у каждого общий контур (сначала обводка всех кусков, потом заливка)."""

    def __init__(self):
        self.items = []          # (kind, polys, colors, extra)

    def fill(self, polys, cols, outline=True, alpha=1.0):
        self.items.append(("poly", polys, cols, (outline, alpha)))

    def lines(self, segs, cols, width, alpha=1.0):
        self.items.append(("line", segs, cols, (width, alpha)))


def _arm(Ly, lk, J, s, shade):
    of = SPORTS[lk["sport"]]["outfit"]
    sk = lk["skin"] * shade
    top = _col(lk, of["top"]) * shade
    sh, el, hd = J["sh"], J["el" + s], J["hd" + s]
    polys, cols = [], []
    sl = of["sleeve"]
    if sl == "gi":
        polys += [capsule(sh, el, 0.037, 0.033), capsule(el, el + 0.78 * (hd - el), 0.033, 0.031),
                  capsule(el + 0.7 * (hd - el), hd, 0.02, 0.017)]
        cols += [top, top, sk]
    else:
        polys += [capsule(sh, el, 0.028, 0.022), capsule(el, hd, 0.022, 0.017)]
        cols += [top if sl == "long" else sk, top if sl == "long" else sk]
        if sl == "short":
            polys.append(capsule(sh, sh + 0.5 * (el - sh), 0.034, 0.03))
            cols.append(top)
    if of.get("gloves"):
        d = (hd - el) / (np.linalg.norm(hd - el) + 1e-9)
        polys += [capsule(hd - d * 0.03, hd, 0.026, 0.026), circ(hd + d * 0.03, 0.05)]
        cols += [_rgb("#f6f4ee") * shade, lk["a"] * shade]
    elif sl == "long" and SPORTS[lk["sport"]]["proj"] == "puck":
        polys.append(circ(hd, 0.03))
        cols.append(_col(lk, "k") * shade)              # краги
    else:
        polys.append(circ(hd, 0.022))
        cols.append(sk)
    Ly.fill(polys, cols)
    if of.get("gloves"):
        d = (hd - el) / (np.linalg.norm(hd - el) + 1e-9)
        c = hd + d * 0.03
        Ly.fill([circ(c + np.array([-0.012, 0.016]), 0.014)], [np.ones(3)], outline=False, alpha=0.45)


def _leg(Ly, lk, J, s, shade):
    of = SPORTS[lk["sport"]]["outfit"]
    sk = lk["skin"] * shade
    bot = _col(lk, of["bottom"]) * shade
    hp, kn, an, to = J["hip"], J["kn" + s], J["an" + s], J["to" + s]
    lg = of["legs"]
    polys, cols = [], []
    if lg == "gi":
        polys += [capsule(hp, kn, 0.058, 0.046), capsule(kn, kn + 0.86 * (an - kn), 0.046, 0.042)]
        cols += [bot, bot]
    elif lg == "pants":
        polys += [capsule(hp, kn, 0.06, 0.045), capsule(kn, an, 0.04, 0.027)]
        cols += [bot, _col(lk, of["socks"]) * shade]
    else:
        inner = bot if lg == "leggings" else sk
        calf = kn + 0.3 * (an - kn)
        polys += [capsule(hp, kn, 0.056, 0.033), capsule(kn, calf, 0.033, 0.036), capsule(calf, an, 0.036, 0.02)]
        cols += [inner, inner, inner]
        if lg == "shorts":
            polys.append(capsule(hp, hp + 0.44 * (kn - hp), 0.062, 0.05))
            cols.append(bot)
    sc = of.get("socks")
    if sc and lg != "pants":
        polys.append(capsule(kn + 0.56 * (an - kn), an, 0.026, 0.023))
        cols.append(_col(lk, sc) * shade)
    shoe = of["shoes"]
    polys.append(capsule(an, to, 0.026 if shoe != "skin" else 0.021, 0.016))
    cols.append(sk if shoe == "skin" else _col(lk, shoe) * shade)
    if of.get("kneepads"):
        polys.append(circ(kn, 0.039))
        cols.append(_rgb("#f6f4ee") * shade)
    Ly.fill(polys, cols)
    if of.get("stripe") and lg in ("shorts", "pants", "leggings"):
        d = kn - hp
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        a, b = hp + n * 0.03, hp + (0.42 if lg == "shorts" else 0.95) * d + n * 0.022
        Ly.fill([capsule(a, b, 0.008, 0.007)], [_col(lk, of["stripe"]) * shade], outline=False)
    if of.get("skates"):
        f = to - an
        dn = np.array([f[1], -f[0]]) / (np.linalg.norm(f) + 1e-9)
        a, b = an - 0.02 * f / L_FOOT + dn * 0.035, to + 0.25 * f + dn * 0.035
        Ly.fill([capsule(an + dn * 0.01, an + dn * 0.03, 0.012, 0.01),
                 capsule(to + dn * 0.005, to + dn * 0.03, 0.01, 0.009)], [np.full(3, 0.75) * shade] * 2)
        Ly.fill([capsule(a, b, 0.009, 0.007)], [np.full(3, 0.88) * shade])


def _torso(Ly, lk, J):
    of = SPORTS[lk["sport"]]["outfit"]
    T = J["T"]
    top, bot = _col(lk, of["top"]), _col(lk, of["bottom"])
    W = lambda p: _rot(p, T - 90, J["hip"])
    neck = [capsule(J["neck"] - _u(T) * 0.02, J["head"] - _u(J["hrot"] + 90) * 0.04, 0.024, 0.021)]
    Ly.fill(neck, [lk["skin"]])
    if of["sleeve"] == "gi":
        Ly.fill([W(GI)], [top])
        lap = W([(0.045, 0.27), (0.012, 0.16), (0.03, 0.06)])
        Ly.lines([lap], [OUT], 0.008)
        belt = W([(-0.085, 0.04), (0.075, 0.04), (0.073, 0.075), (-0.08, 0.075)])
        tails = [W(chaikin([(-0.08, 0.06), (-0.13, 0.03), (-0.17, -0.02 + 0.015 * np.sin(J["T"]))], 1)),
                 W(chaikin([(-0.08, 0.05), (-0.12, 0.0), (-0.14, -0.07)], 1))]
        Ly.fill([belt], [_col(lk, of["belt"])])
        Ly.lines(tails, [_col(lk, of["belt"])] * 2, 0.022)
        return
    Ly.fill([W(TORSO)], [top])
    Ly.fill([W(SHORTS)], [bot], outline=False)
    if of.get("stripe"):
        Ly.lines([W([(-0.004, 0.29), (-0.012, 0.1)])], [_col(lk, of["stripe"])], 0.012)
    if of.get("skirt"):
        Ly.fill([W(SKIRT)], [bot])
        Ly.lines([W([(x, 0.07), (x * 1.5 - 0.01, -0.085)]) for x in (-0.03, 0.0, 0.03)],
                 [bot * 0.7] * 3, 0.006)
    if of.get("sparkle"):
        pts = W([(0.02, 0.24), (-0.025, 0.2), (0.03, 0.16), (-0.01, 0.12), (0.025, 0.07), (-0.03, 0.04)])
        Ly.fill([circ(p, 0.009, 4) for p in pts], [_rgb("#fff3b0")] * len(pts), outline=False)


def _hair_back(Ly, lk, J, J_prev):
    """Хвост, коса, пучок — всё, что за головой (хвост отстаёт от движения)."""
    st = lk["style"]
    H = lambda p: _rot(np.asarray(p, float) * RH, J["hrot"], J["head"])
    if st == "bun":
        Ly.fill([circ(H([(-0.58, 0.92)])[0], RH * 0.45)], [lk["hair"]])
        return
    if st == "bob":
        return
    start = H([(-0.62, 0.72)] if st == "pony" else [(-0.9, -0.3)])[0]
    v = J["head"] - J_prev["head"]
    d = np.array([-0.75, 0.25 if st == "pony" else -0.45]) - v * 9
    d /= np.linalg.norm(d) + 1e-9
    n_seg, seg = (7, 0.034) if st == "pony" else (9, 0.03)
    pts = [start]
    for k in range(n_seg):
        d = d + np.array([0.0, -0.2])
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + d * seg)
    pts = np.array(pts)
    if st == "pony":
        w = np.linspace(0.03, 0.006, len(pts))
        polys = [capsule(pts[k], pts[k + 1], w[k], w[k + 1]) for k in range(len(pts) - 1)]
        Ly.fill(polys, [lk["hair"]] * len(polys))
        Ly.fill([circ(start, 0.016)], [lk["a"] if lk["sport"] != "karate" else lk["c"]])
    else:
        polys = [circ(p, 0.022 - 0.008 * k / len(pts), 10, ry=0.017) for k, p in enumerate(pts)]
        Ly.fill(polys, [lk["hair"]] * len(polys))
        Ly.fill([circ(pts[-1], 0.012)], [lk["c"]])


def _spider_legs(Ly, lk, J, age):
    """Четыре паучьи лапки за спиной — шевелятся, в победе растопыриваются."""
    T = J["T"]
    base = _rot([(-0.045, 0.235)], T - 90, J["hip"])[0]
    polys, cols = [], []
    for k, rel in enumerate((30, 68, 110, 150)):
        a1 = T + rel + 8 * np.sin(age * 0.55 + k * 1.7) + J["spread"] * (k - 1.5) * 12
        a2 = a1 + 72 + 10 * np.sin(age * 0.55 + k)
        p1 = base + _u(a1) * 0.15
        p2 = p1 + _u(a2) * 0.19
        polys += [capsule(base, p1, 0.012, 0.009), capsule(p1, p2, 0.009, 0.0025)]
        sh = 0.85 if k % 2 else 1.0
        cols += [lk["body"] * sh, lk["body"] * sh]
    Ly.fill(polys, cols)


def _head(Ly, lk, J):
    H = lambda p: _rot(np.asarray(p, float) * RH, J["hrot"], J["head"])
    sk = lk["skin"]
    Ly.fill([circ(J["head"], RH), H(FACE)], [sk, sk])
    hair = HAIR_BOB if lk["style"] == "bob" else HAIR_CAP
    if lk["style"] != "bob":
        Ly.fill([H(circ((-0.08, -0.22), 0.13, 12, ry=0.19))], [sk * 0.92])           # ухо
    Ly.fill([H(hair)], [lk["hair"]])
    Ly.lines([H(chaikin([(-0.6, 0.85), (-0.1, 1.05), (0.4, 0.92)], 1))], [np.clip(lk["hair"] + 0.28, 0, 1)],
             0.007, alpha=0.8)                                                          # блик на волосах
    # повязка с паучьими глазками
    F_, C_, B_ = np.array([0.96, 0.44]), np.array([0.05, 1.32]), np.array([-1.04, 0.5])
    t = np.linspace(0, 1, 14)
    mid = bez(F_, C_, B_, t)
    tg = np.gradient(mid, axis=0)
    nr = np.c_[-tg[:, 1], tg[:, 0]] / (np.linalg.norm(tg, axis=1)[:, None] + 1e-9)
    band = np.r_[mid + nr * 0.11, (mid - nr * 0.11)[::-1]]
    Ly.fill([H(band)], [lk["c2"]])
    eyes = [(0.09, 0.075), (0.2, 0.085), (0.31, 0.075), (0.42, 0.06)]
    Ly.fill([H(circ(bez(F_, C_, B_, s), r, 10)) for s, r in eyes], [_rgb("#2a0a16")] * 4, outline=False)
    Ly.fill([H(circ(bez(F_, C_, B_, s) + np.array([0.025, 0.03]), r * 0.35, 6)) for s, r in eyes],
            [np.ones(3)] * 4, outline=False, alpha=0.9)
    # лицо: глаз с ресницами, бровь, румянец, губы
    Ly.fill([H(circ((0.52, -0.42), 0.15, 12))], [_rgb("#ff7a8a")], outline=False, alpha=0.32)
    Ly.fill([H(circ((0.63, -0.12), 0.11, 14, ry=0.15))], [OUT], outline=False)
    Ly.fill([H(circ((0.65, -0.13), 0.075, 12, ry=0.11))], [lk["iris"]], outline=False)
    Ly.fill([H(circ((0.67, -0.05), 0.04, 8))], [np.ones(3)], outline=False)
    Ly.lines([H(chaikin([(0.46, 0.03), (0.64, 0.07), (0.8, 0.04), (0.9, 0.13)], 1)),
              H([(0.5, 0.05), (0.42, 0.13)]), H([(0.58, 0.07), (0.53, 0.16)])], [OUT] * 3, 0.0085)
    Ly.lines([H(chaikin([(0.45, 0.3), (0.65, 0.36), (0.85, 0.3)], 1))], [lk["hair"] * 0.8], 0.006)
    Ly.fill([H([(0.93, -0.45), (1.01, -0.47), (0.99, -0.56), (0.93, -0.57)])], [_rgb("#cf4a5e")],
            outline=False)


def _prop(Ly, lk, J, age):
    pr = SPORTS[lk["sport"]]["src"]
    hd, a = J["hdf"], J["prop"]
    d = _u(a)
    n = _u(a + 90)
    if pr == "racket":
        c = hd + d * 0.185
        t = np.linspace(0, 2 * np.pi, 26, endpoint=False)[:, None]
        ring = c + np.cos(t) * d * 0.085 + np.sin(t) * n * 0.06
        inner = c + (ring - c) * 0.8
        Ly.fill([capsule(hd - d * 0.02, hd + d * 0.11, 0.012, 0.01), ring], [_col(lk, "k"), lk["c"]])
        Ly.fill([inner], [_rgb("#f2efe2")], outline=False, alpha=0.9)
        segs = []
        for k in np.linspace(-0.75, 0.75, 5):
            h = np.sqrt(1 - k * k)
            segs.append([c + n * 0.048 * k - d * 0.068 * h, c + n * 0.048 * k + d * 0.068 * h])
            segs.append([c + d * 0.068 * k - n * 0.048 * h, c + d * 0.068 * k + n * 0.048 * h])
        Ly.lines(segs, [lk["c2"]] * len(segs), 0.0035, alpha=0.8)
    elif pr == "stick":
        tip = hd + d * 0.13
        Ly.fill([capsule(hd - d * 0.02, tip, 0.008, 0.006)], [_rgb("#efe6d2")])
    elif pr == "blade":
        end = hd + d * 0.42
        Ly.fill([capsule(hd - d * 0.06, end, 0.012, 0.011), capsule(end, end + _u(a + 65) * 0.09, 0.015, 0.013)],
                [_rgb("#c98b4a"), _col(lk, "k")])
        Ly.fill([capsule(hd - d * 0.06, hd - d * 0.0, 0.0125, 0.0125)], [_col(lk, "k")], outline=False)


def _ribbon(Ly, lk, age):
    """Лента гимнастки: хвост из прошлых положений палочки плюс волна."""
    pts = []
    for k in range(26):
        J = solve(pose_at(lk["sport"], age - k * 0.45))
        tip = J["hdf"] + _u(J["prop"]) * 0.13
        pts.append(tip + np.array([0.0, 0.022 * np.sin(age * 0.9 - k * 0.55)]) - np.array([0.007 * k, 0.003 * k]))
    pts = chaikin_open(np.array(pts), 2)
    segs = [[pts[k], pts[k + 1]] for k in range(len(pts) - 1)]
    w = np.linspace(0.02, 0.005, len(segs))
    Ly.items.append(("ribbon", segs, lk["a"], (w, 1.0)))


def figure(lk, age):
    """Все слои паучихи в кадре age."""
    sport = lk["sport"]
    J = solve(pose_at(sport, age))
    Jp = solve(pose_at(sport, age - 1.5))
    Ly = _Layers()
    _spider_legs(Ly, lk, J, age)
    _hair_back(Ly, lk, J, Jp)
    _arm(Ly, lk, J, "b", 0.78)
    _leg(Ly, lk, J, "b", 0.78)
    _torso(Ly, lk, J)
    _leg(Ly, lk, J, "f", 1.0)
    _head(Ly, lk, J)
    if SPORTS[sport]["src"] == "stick":
        _ribbon(Ly, lk, age)
    _prop(Ly, lk, J, age)
    _arm(Ly, lk, J, "f", 1.0)
    return Ly, J


# ------------------------------------------------------------------ снаряды и удар
def _ball(Ly, lk, kind, p, r, spin):
    if kind == "tennis":
        Ly.fill([circ(p, r)], [_rgb("#d6ef3c")])
        a = np.linspace(-1.1, 1.1, 9) + spin
        Ly.lines([p + np.c_[np.cos(a), np.sin(a)] * r * 1.35 - _u(np.degrees(spin)) * r * 0.95],
                 [np.ones(3)], 0.007)
    elif kind == "volley":
        Ly.fill([circ(p, r)], [_rgb("#f6f4ee")])
        segs = []
        for k in range(3):
            a = np.linspace(-0.9, 0.9, 9) + spin + k * 2.09
            segs.append(p + np.c_[np.cos(a), np.sin(a)] * r * 1.25 - _u(np.degrees(spin + k * 2.09)) * r * 0.8)
        Ly.lines(segs, [lk["c"], _rgb("#ffd23f"), lk["c"]], 0.012)
    elif kind == "football":
        Ly.fill([circ(p, r)], [_rgb("#f6f4ee")])
        pent = [circ(p, r * 0.36, 5) @ np.eye(2)]
        for k in range(5):
            q = p + _u(np.degrees(spin) + 72 * k) * r * 0.86
            pent.append(circ(q, r * 0.22, 5))
        Ly.fill([_rot(x - p, np.degrees(spin), p) for x in pent], [_col(lk, "k")] * 6, outline=False)
    elif kind == "puck":
        Ly.fill([circ(p, r * 1.15, 18, ry=r * 0.5)], [_col(lk, "k")])
        Ly.fill([circ(p + np.array([0, r * 0.12]), r * 1.0, 18, ry=r * 0.36)], [np.full(3, 0.22)], outline=False)


def projectile(Ly, lk, age, target):
    if not LAUNCH <= age <= HIT + 0.5:
        return
    kind = SPORTS[lk["sport"]]["proj"]
    p0 = tip_of(lk, solve(pose_at(lk["sport"], LAUNCH)))
    p2 = np.asarray(target, float)
    dv = p2 - p0
    p1 = (p0 + p2) / 2 + np.array([-dv[1], dv[0]]) * 0.18
    q = (age - LAUNCH) / (HIT - LAUNCH)
    trail = [max(0.0, q - k * 0.07) for k in range(6)][::-1]
    path = bez(p0, p1, p2, np.array(trail))
    if kind in ("tennis", "volley", "football", "puck"):
        segs = [[path[k], path[k + 1]] for k in range(len(path) - 1)]
        Ly.items.append(("ribbon", segs, np.ones(3), (np.linspace(0.004, 0.03, len(segs)), 0.5)))
        _ball(Ly, lk, kind, path[-1], 0.07 if kind != "puck" else 0.06, age * 0.9)
    elif kind == "wave":
        d = path[-1] - path[-2]
        ang = np.degrees(np.arctan2(d[1], d[0]))
        for k, s in enumerate((0.55, 0.8, 1.0)):
            a = np.radians(np.linspace(-70, 70, 13))
            arc = np.c_[np.cos(a), np.sin(a)]
            moon = np.r_[arc * 0.12 * s, (arc * 0.085 * s + np.array([-0.035 * s, 0]))[::-1]]
            Ly.fill([_rot(moon, ang, path[-1] - _u(ang) * 0.07 * (2 - k))], [lk["a"]], outline=(k == 2),
                    alpha=0.35 + 0.3 * k)
        Ly.fill([circ(path[-1], 0.05)], [np.ones(3)], outline=False, alpha=0.9)
    elif kind == "crescent":
        d = path[-1] - path[-2]
        ang = np.degrees(np.arctan2(d[1], d[0]))
        a = np.radians(np.linspace(-80, 80, 15))
        arc = np.c_[np.cos(a), np.sin(a)]
        moon = np.r_[arc * 0.16, (arc * 0.11 + np.array([-0.06, 0]))[::-1]]
        for k in range(3):
            Ly.fill([_rot(moon * (0.7 + 0.15 * k), ang, path[-1 - k])], [lk["c"] if k else np.ones(3)],
                    outline=(k == 0), alpha=1.0 - 0.3 * k)
    elif kind == "ribbon":
        t = np.linspace(max(0, q - 0.55), q, 30)
        pp = bez(p0, p1, p2, t)
        tg = np.gradient(pp, axis=0)
        nr = np.c_[-tg[:, 1], tg[:, 0]] / (np.linalg.norm(tg, axis=1)[:, None] + 1e-9)
        pp = pp + nr * (0.06 * np.sin(t * 40) * (t - t[0] + 0.1))[:, None]
        segs = [[pp[k], pp[k + 1]] for k in range(len(pp) - 1)]
        Ly.items.append(("ribbon", segs, lk["a"], (np.linspace(0.004, 0.022, len(segs)), 1.0)))
        Ly.fill([circ(pp[-1], 0.035, 5)], [_rgb("#fff3b0")], outline=False)


def impact(Ly, lk, age, target):
    k = age - HIT
    if not 0 <= k < 9:
        return
    q = k / 9
    r = 0.12 + 0.35 * (1 - (1 - q) ** 2)
    n = 12
    a = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False) + 0.3
    rr = np.where(np.arange(2 * n) % 2 == 0, r, r * 0.45)
    star = np.asarray(target) + np.c_[np.cos(a) * rr, np.sin(a) * rr]
    Ly.fill([star], [lk["a"]], outline=True, alpha=1 - q)
    Ly.fill([circ(target, r * 0.4)], [np.ones(3)], outline=False, alpha=(1 - q) * 0.95)


# ------------------------------------------------------------------ вывод в кадр
def band_shift(age):
    """Въезд плашки слева и уезд вправо (в долях ширины кадра)."""
    if age < 5:
        x = min(max(age / 5, 0.0), 1.0)
        return -1.15 * (1 - x) ** 3
    if age > SPAN - 7:
        x = min(max((age - (SPAN - 7)) / 7, 0.0), 1.0)
        return 1.15 * x * x * (3 - 2 * x)
    return 0.0


def emit(Ly, tr, ppu, add, z0):
    """Слои → коллекции matplotlib (контур толщиной ow — в точках)."""
    ow = 0.011 * ppu
    z = z0
    for kind, items, cols, extra in Ly.items:
        if kind == "poly":
            outline, alpha = extra
            if outline:
                add(PolyCollection(items, closed=True, facecolors=[OUT], edgecolors=[OUT], linewidths=2 * ow,
                                   joinstyle="round", transform=tr, zorder=z, alpha=alpha))
            add(PolyCollection(items, closed=True, facecolors=[(*np.clip(c, 0, 1),) for c in cols],
                               edgecolors="none", transform=tr, zorder=z + 0.001, alpha=alpha))
        elif kind == "line":
            width, alpha = extra
            add(LineCollection(items, colors=[(*np.clip(c, 0, 1),) for c in cols], linewidths=width * ppu,
                               capstyle="round", joinstyle="round", transform=tr, zorder=z + 0.001, alpha=alpha))
        else:                                         # лента / шлейф: сужающаяся линия с обводкой
            w, alpha = extra
            add(LineCollection(items, colors=[OUT], linewidths=(w + 0.012) * ppu, capstyle="round",
                               transform=tr, zorder=z, alpha=alpha))
            add(LineCollection(items, colors=[(*np.clip(cols, 0, 1),)], linewidths=w * ppu, capstyle="round",
                               transform=tr, zorder=z + 0.001, alpha=alpha))
        z += 0.002


def draw(ov, add, lk, age, target_xy, x0=0.27, y0=0.085, H=0.28, fig_h_pt=1152.0):
    """Вся вырезка в кадре age: плашка, паучиха, снаряд, вспышка. target_xy — жертва в оверлее."""
    if not 0 <= age < SPAN:
        return
    sx = band_shift(age)
    rng = np.random.default_rng(zlib.crc32(lk["sid"].encode()) % 9973)
    # плашка
    yb = lambda x: 0.055 + 0.04 * x
    yt = lambda x: 0.425 - 0.085 * x
    xs = np.array([-0.05, 1.05]) + sx
    band = [(xs[0], yb(xs[0] - sx)), (xs[1], yb(xs[1] - sx)), (xs[1], yt(xs[1] - sx)), (xs[0], yt(xs[0] - sx))]
    dark = np.clip(lk["c"] * 0.22, 0, 1)
    add(PolyCollection([band], facecolors=[(*dark, 0.93)], edgecolors="none", transform=ov.transData,
                       zorder=36.0))
    glow = np.clip(lk["c"] * 0.55, 0, 1)
    add(PolyCollection([[(x0 - 0.33 + sx, 0.06), (x0 + 0.33 + sx, 0.06), (x0 + 0.2 + sx, 0.4),
                         (x0 - 0.2 + sx, 0.42)]],
                       facecolors=[(*glow, 0.35)], edgecolors="none", transform=ov.transData, zorder=36.01))
    lines = []
    for k in range(16):
        y = rng.uniform(0.07, 0.39)
        ln = rng.uniform(0.08, 0.3)
        x = (rng.uniform(0, 1.4) - age * rng.uniform(0.05, 0.09)) % 1.6 - 0.3 + sx
        if yb(x - sx) < y < yt(x - sx) and yb(x + ln - sx) < y < yt(x + ln - sx):
            lines.append([(x, y), (x + ln, y)])
    if lines:
        add(LineCollection(lines, colors=[(1, 1, 1, 0.18)], linewidths=2.2, transform=ov.transData, zorder=36.02))
    for off, col, lw in ((0.0, lk["c"], 7.0), (0.008, (1, 1, 1), 2.4)):
        for f in (yb, yt):
            s = 1 if f is yt else -1
            add(LineCollection([[(xs[0], f(xs[0] - sx) + s * off), (xs[1], f(xs[1] - sx) + s * off)]],
                               colors=[(*np.clip(col, 0, 1), 0.95)], linewidths=lw, transform=ov.transData,
                               zorder=36.03))
    # паучиха, снаряд, вспышка — в своих единицах
    tr = Affine2D().scale(H * ASP, H).translate(x0 + sx, y0) + ov.transData     # своя единица = рост
    ppu = H * fig_h_pt
    tgt = np.array([(target_xy[0] - x0 - sx) / (H * ASP), (target_xy[1] - y0) / H])
    Ly, J = figure(lk, age)
    projectile(Ly, lk, age, tgt)
    impact(Ly, lk, age, tgt)
    emit(Ly, tr, ppu, add, 37.0)
