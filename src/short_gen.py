#!/usr/bin/env python3
"""
Пауки в банке — генератор YouTube Shorts (1080x1920, 30 fps, со звуком).

Основа — исходный spiders_short.py (модель, режиссура, рендер, синтез звука сохранены).
Добавлено для конвейера:
  * эпизод задаётся извне: 12 постоянных персонажей с именами и падежами, бонусы
    болельщиков (видны в кадре), метка отбора/финала сезона;
  * режиссёр перебирает несколько сидов симуляции и берёт самый драматичный;
  * фирменные фаталити персонажей на ключевых убийствах;
  * вариативные титры и параметры подачи (хук, темп, BPM, тональность, призыв в конце).

Ручной запуск (пример эпизода):  python -m src.short_gen --demo
"""
from __future__ import annotations

import os
import shutil
import subprocess
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle, Arc, Wedge, RegularPolygon
import matplotlib.patheffects as pe
from scipy import signal
from scipy.io import wavfile

from . import spider_sim as sim

# ------------------------------------------------------------------ настройки
FPS = 30
W_PX, H_PX, DPI = 1080, 1920, 120
N = 12

VIEW_W = 1.12                       # полуширина кадра в мировых единицах при zoom=1
VIEW_H = VIEW_W * H_PX / W_PX
HOME = np.array([0.0, 0.12])        # центр камеры на общем плане (банка чуть ниже центра)

_FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FONT_BLACK = str(_FONT_DIR / "InterDisplay-Black.otf")
FONT_BOLD = str(_FONT_DIR / "InterDisplay-ExtraBold.otf")
for _f in (FONT_BLACK, FONT_BOLD):
    font_manager.fontManager.addfont(_f)

GOLD = "#ffc83d"
RED = "#ff2d2d"
PALETTE = ["#8b5a2b", "#6b4226", "#a0522d", "#5c4033", "#7b3f00", "#9c6b3c",
           "#4a3728", "#b5651d", "#3d2b1f", "#8a6642", "#704214", "#c08040"]

FINISHERS = {
    "cocoon": ("КОКОН!", "#f2f2f2"),
    "venom": ("ЯДОВИТЫЙ УКУС!", "#7dff4a"),
    "slam": ("СОКРУШЕНИЕ!", "#ff9a2e"),
    "guillotine": ("ГИЛЬОТИНА!", "#ff3b3b"),
    "drain": ("ВЫСОСАЛ ДОСУХА!", "#c77dff"),
}

SCALES = {   # корни 808 по тактам и множитель финального аккорда (относительно ля)
    "a_minor": ([55.0, 55.0, 43.65, 49.0], 1.0),
    "e_phrygian": ([41.2, 43.65, 41.2, 36.71], 82.41 / 110.0),
    "d_minor": ([36.71, 36.71, 46.25, 43.65], 146.83 / 110.0),
}

# Эпизод (заполняется configure / generate). Пример — см. demo_episode().
EP: dict = {}


def plural(n, one, few, many):
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def pick(rng, options):
    return options[int(rng.integers(0, len(options)))]


# ------------------------------------------------------------------ симуляция
def make_jar(seed):
    j = sim.Jar(N, seed)
    rng = np.random.default_rng(seed + 77)
    pts, tries = [], 0
    while len(pts) < N:
        tries += 1
        if tries > 5000:
            pts, tries = [], 0
        r = 0.82 * np.sqrt(rng.random())
        a = 2 * np.pi * rng.random()
        p = np.array([r * np.cos(a), r * np.sin(a)])
        if all(np.linalg.norm(p - q) > 0.33 for q in pts):
            pts.append(p)
    j.pos = np.array(pts)
    j.hunger[:] = rng.uniform(0, 0.12, N)
    j.size[:] = rng.uniform(0.034, 0.058, N)
    # бонус болельщиков: подкормленный паук крупнее (до +15%), это видно и влияет на силу
    bonus = np.array([s.get("fan_bonus", 0.0) for s in EP["slots"]])
    j.size[:] *= 1 + bonus
    return j


def simulate(seed, max_steps=6000):
    j = make_jar(seed)
    size0 = j.size.copy()
    keys = ("pos", "head", "size", "alive", "state", "hp", "phase", "hunger", "speed")
    snaps = {k: [] for k in keys}

    def snap():
        for k in keys:
            snaps[k].append(np.array(getattr(j, k), copy=True))

    snap()
    kills, step, final = [], 0, None
    while step < max_steps:
        a0, k0, p0 = j.alive.copy(), j.kills.copy(), j.pos.copy()
        j.step()
        step += 1
        snap()
        died = np.flatnonzero(a0 & ~j.alive)
        killers = np.flatnonzero(j.kills > k0)
        for v in died:
            if len(killers):
                kl = int(killers[np.argmin(np.linalg.norm(p0[killers] - p0[v], axis=1))])
            else:
                kl = -1
            kills.append(dict(step=step, killer=kl, victim=int(v), pos=p0[v].copy(),
                              alive_after=int(j.alive.sum())))
        if final is None and j.alive.sum() <= 1:
            final = step
        if final is not None and step >= final + 300:
            break
    if final is None or j.alive.sum() != 1 or len(kills) < 6 or kills[-1]["killer"] < 0:
        return None                                   # нет единственного победителя — сид не годится
    S = {k: np.array(v) for k, v in snaps.items()}
    return S, kills, size0


def interp(S, s):
    T = len(S["pos"])
    s = min(max(s, 0.0), T - 1.001)
    i = int(np.floor(s))
    f = s - i
    out = {
        "pos": S["pos"][i] * (1 - f) + S["pos"][i + 1] * f,
        "head": S["head"][i] + sim.wrap(S["head"][i + 1] - S["head"][i]) * f,
        "phase": S["phase"][i] * (1 - f) + S["phase"][i + 1] * f,
        "size": S["size"][i] * (1 - f) + S["size"][i + 1] * f,
    }
    for k in ("alive", "state", "hp", "hunger", "speed"):
        out[k] = S[k][i]
    return out


# ------------------------------------------------------------------ режиссёр
def build_timeline(S, kills, size0, cap_seed=0):
    P_ = EP["params"]
    pace = float(P_.get("pace", 1.0))
    champ = int(np.flatnonzero(S["alive"][-1])[0])
    boss = kills[-1]["victim"]
    slots = EP["slots"]
    names = {i: slots[i]["name"] for i in range(N)}
    acc = {i: slots[i]["acc"] for i in range(N)}
    CH, BO = names[champ].upper(), names[boss].upper()
    rank = int(np.flatnonzero(np.argsort(size0) == champ)[0])     # 0 = самый мелкий

    rng = np.random.default_rng(5)
    rc = np.random.default_rng(cap_seed + 991)                       # выбор вариантов титров
    D = dict(frames=[], ev=[], caps=[], feed=[], shocks=[], flashes=[], counter=[],
             fatal=[], shrink={}, names=names, champ=champ, boss=boss, rank=rank)
    fi = 0

    def ev(kind, at=None, **kw):
        D["ev"].append(((fi if at is None else at) / FPS, kind, kw))

    def cap(text, sub="", color="white", dur=1.6, big=False, at=None, sfx=True):
        f0 = fi if at is None else at
        D["caps"].append(dict(f=f0, text=text, sub=sub, color=color,
                              dur=int(dur * FPS), big=big))
        if sfx:
            ev("pop", at=f0)

    cam = HOME.copy()
    logz = np.log(1.3)
    st = dict(shake=0.0, punch=0.0, slow=0.0, letter=1.0)
    P = dict(p=np.zeros((0, 2)), v=np.zeros((0, 2)), life=np.zeros(0), life0=np.zeros(0),
             r=np.zeros(0), c=np.zeros((0, 3)))
    stains = dict(p=np.zeros((0, 2)), r=np.zeros(0), c=np.zeros((0, 3)))

    def spawn(pos, n, power, color, fluid=None):
        ang = rng.uniform(0, 2 * np.pi, n)
        spd = rng.uniform(0.25, 1.4, n) * power
        v = np.c_[np.cos(ang), np.sin(ang)] * spd[:, None]
        blood = np.array([[0.48, 0.03, 0.04], [0.70, 0.07, 0.09], [0.35, 0.02, 0.02]]
                         if fluid is None else fluid)
        cols = blood[rng.integers(0, 3, n)]
        own = rng.random(n) < 0.25
        cols[own] = matplotlib.colors.to_rgb(color)
        life0 = rng.uniform(0.25, 0.8, n)
        P["p"] = np.vstack([P["p"], np.repeat(pos[None], n, 0)])
        P["v"] = np.vstack([P["v"], v])
        P["life"] = np.r_[P["life"], life0]
        P["life0"] = np.r_[P["life0"], life0]
        P["r"] = np.r_[P["r"], rng.uniform(0.0022, 0.0065, n) * (1 + 0.25 * power)]
        P["c"] = np.vstack([P["c"], cols])

    def step_particles(dt):
        if len(P["life"]) == 0:
            return
        P["p"] = P["p"] + P["v"] * dt
        P["v"] = P["v"] * np.exp(-4.0 * dt)
        P["life"] = P["life"] - dt
        dead = P["life"] <= 0
        if dead.any():
            stains["p"] = np.vstack([stains["p"], P["p"][dead]])
            stains["r"] = np.r_[stains["r"], P["r"][dead] * 1.1]
            stains["c"] = np.vstack([stains["c"], P["c"][dead] * 0.8])
            for k in P:
                P[k] = P[k][~dead]
        r = np.linalg.norm(P["p"], axis=1)
        out = r > 0.985
        if out.any():
            P["p"][out] *= (0.985 / r[out])[:, None]
            P["v"][out] *= -0.3

    def record(s, vis, mode, extra=None):
        z = np.exp(logz) * (1 + st["punch"])
        sh = st["shake"] * (VIEW_W / z) * rng.uniform(-1, 1, 2)
        I = interp(S, s)
        A = I["alive"]
        rec = dict(s=s, cam=cam + sh, z=z, vis=vis, mode=mode,
                   slow=st["slow"], letter=st["letter"],
                   pp=P["p"].copy(), pr=P["r"].copy(), pc=P["c"].copy(),
                   pa=np.clip(P["life"] / np.maximum(P["life0"], 1e-6), 0, 1),
                   stp=stains["p"].copy(), str_=stains["r"].copy(), stc=stains["c"].copy(),
                   hunger=float(I["hunger"][A].mean()) if A.any() else 0.0,
                   alive=int(A.sum()),
                   activity=float(I["speed"][A].sum()) if A.any() else 0.0)
        if extra:
            rec.update(extra)
        D["frames"].append(rec)

    def move_cam(target, z_target, kc=0.12, kz=0.10):
        nonlocal cam, logz
        cam = cam + (np.asarray(target) - cam) * kc
        logz = logz + (np.log(z_target) - logz) * kz

    # ---------------- ИНТРО ----------------
    INTRO = int(5.4 * FPS)
    order = [int(i) for i in rng.permutation(N) if i != champ] + [champ]
    drop_t = {i: 0.35 + 0.1 * k for k, i in enumerate(order)}
    drop_t[champ] += 0.12
    dropped = 0
    cap("12 ПАУКОВ", EP.get("intro_sub", "1 банка"), at=1, dur=1.75, sfx=False)
    ev("slam", at=1)
    # болельщики и wildcard — в ленте внизу, чтобы было видно, откуда преимущество
    k_feed = 0
    for i in range(N):
        b = slots[i].get("fan_bonus", 0.0)
        if slots[i].get("wildcard"):
            D["feed"].append((int(0.5 * FPS) + 14 * k_feed, f"{names[i]} — wildcard от зрителей", False, -1))
            k_feed += 1
        elif b > 0.005:
            D["feed"].append((int(0.5 * FPS) + 14 * k_feed,
                              f"фанаты подкормили {acc[i]}: +{round(b * 100)}%", False, -1))
            k_feed += 1
    hook_txt = {"survive_one": "ВЫЖИВЕТ\nТОЛЬКО ОДИН", "hungry": "ИХ НЕ КОРМИЛИ\n3 ДНЯ",
                "bet": "ЗАПОМНИ\nОДНОГО"}[P_.get("hook", "survive_one")]
    if rank == 0:
        champ_sub = "самый мелкий. шансов — ноль"
    elif rank <= 2:
        champ_sub = pick(rc, ["один из самых мелких. шансов мало", "мелкий и тихий. пока что"])
    elif rank >= N - 1:
        champ_sub = "самый крупный. главный фаворит"
    elif rank >= N - 3:
        champ_sub = pick(rc, ["крупный. все ставят на него", "из тяжеловесов. посмотрим"])
    else:
        champ_sub = pick(rc, ["середнячок. просто запомни его", "ничем не примечателен. пока"])
    pos0 = S["pos"][0]
    for fi in range(INTRO):
        t = fi / FPS
        vis = np.zeros((N, 2))
        nd = 0
        for i in range(N):
            p = (t - drop_t[i]) / 0.22
            if p >= 0:
                nd += 1
                e = ease(p)
                vis[i] = (1 + 1.8 * (1 - e) ** 2, min(1.0, p * 1.5))
        if nd > dropped:
            for _ in range(nd - dropped):
                ev("thud")
            dropped = nd
            D["counter"].append((fi, nd))
        if fi == int(1.95 * FPS):
            cap(hook_txt, color=RED, dur=1.35, sfx=False)
            ev("slam_big")
            st["shake"] += 0.02
            st["punch"] += 0.06
        if fi == int(3.25 * FPS):
            ev("whoosh_in")
        if fi == int(3.4 * FPS):
            cap(f"ЭТО {CH}", champ_sub, color=GOLD, dur=1.6)
        if fi == int(5.0 * FPS):
            ev("whoosh_out")
        if 3.25 <= t < 5.0:
            move_cam(pos0[champ] + np.array([0, 0.05]), 3.0, 0.16, 0.14)
        elif t < 3.25:
            move_cam(HOME, 1.0, 0.05, 0.03)
        else:
            move_cam(HOME, 1.0, 0.18, 0.16)
        st["shake"] *= 0.85
        st["punch"] *= 0.85
        st["letter"] = 1.0
        record(0.0, vis, "intro", dict(idle=fi))

    # ---------------- СИМУЛЯЦИЯ ----------------
    fi = INTRO
    ev("drop")
    cap(pick(rc, ["ГОЛОД РАСТЁТ…", "ОБЕД ЧЕРЕЗ 3… 2…", "КТО СОРВЁТСЯ ПЕРВЫМ?"]),
        pick(rc, ["кто сорвётся первым?", "сытых тут нет", "банка закрыта"]), dur=1.5)
    key = []
    for i, k in enumerate(kills):
        key.append(i == 0 or k["killer"] == champ or k["alive_after"] <= 3)
    final_step = kills[-1]["step"]
    windows = []
    for k, kk in zip(kills, key):
        if kk:
            last = k["step"] == final_step
            windows.append((k["step"] - (34 if last else 14), k["step"] + (6 if last else 8),
                            last, k))
    triggered = [False] * len(kills)
    first_step = kills[0]["step"]
    champ_kills = boss_kills = 0
    chaos_done = False
    vs_start = vs_end = None
    vs_wait_step = None
    close_said = False
    freeze = 0
    outro_start = None
    s, speed = 0.0, 3.0
    in_window_prev = False
    T = len(S["pos"])

    def pair_dist(i_step):
        A = np.flatnonzero(S["alive"][i_step])
        if len(A) < 2:
            return 9.0, A
        p = S["pos"][i_step][A]
        d = np.linalg.norm(p[:, None] - p[None], axis=2)
        np.fill_diagonal(d, 9)
        return float(d.min()), A

    while True:
        i = min(int(s), T - 2)
        win = None
        for w in windows:
            if w[0] <= s <= w[1]:
                win = w
                break
        dmin, A = pair_dist(i)
        n_alive = len(A)

        # --- целевая скорость времени (шагов модели на кадр) ---
        if outro_start is not None:
            tgt = 0.25
        elif vs_start is not None and fi < vs_end:
            tgt = 0.08
        elif win is not None:
            tgt = 0.09 if win[2] else 0.2
        elif n_alive == 2:
            tgt = (2.4 if dmin > 0.8 else 1.2 if dmin > 0.45 else 0.55) * pace
        else:
            action = (S["state"][i][A] == sim.FIGHT).any() or dmin < 0.3
            if s < first_step:
                tgt = (1.0 if action else 3.2) * pace
            else:
                tgt = (0.55 if action else 1.9) * pace
        speed += (tgt - speed) * 0.25
        if freeze > 0:
            freeze -= 1
            spd = 0.0
        else:
            spd = speed

        if win is not None and not in_window_prev and not win[2]:
            ev("slowin")
        if win is not None and not in_window_prev and win[2]:
            ev("riser_final")
        in_window_prev = win is not None

        s_new = min(s + spd, T - 2.0)

        # --- срабатывание убийств ---
        for idx, k in enumerate(kills):
            if triggered[idx] or k["step"] > s_new:
                continue
            triggered[idx] = True
            big, last = key[idx], k["step"] == final_step
            kl, vc = k["killer"], k["victim"]
            vpos = S["pos"][k["step"]][vc]
            fin = slots[kl]["finisher"] if (big and kl >= 0) else None
            D["shocks"].append((fi, vpos.copy(), 2 if last else 1 if big else 0))
            fluid = None
            if fin == "venom":
                fluid = [[0.30, 0.85, 0.20], [0.55, 1.0, 0.30], [0.15, 0.55, 0.10]]
            elif fin == "drain":
                fluid = [[0.55, 0.25, 0.75], [0.48, 0.03, 0.04], [0.35, 0.10, 0.45]]
            spawn(vpos, 130 if last else 70 if big else 32, 2.2 if last else 1.5 if big else 1.0,
                  PALETTE[vc], fluid)
            D["flashes"].append((fi, "white" if big else RED,
                                 0.95 if last else 0.5 if big else 0.28))
            st["shake"] += 0.05 if last else 0.028 if big else 0.012
            st["punch"] += 0.2 if last else 0.1 if big else 0.04
            if fin:
                D["fatal"].append((fi, fin, vpos.copy(), kl, vc))
                ev("fatal", finisher=fin)
                if fin == "slam":
                    D["shocks"].append((fi + 4, vpos.copy(), 2))
                    st["shake"] += 0.03
                if fin == "drain":
                    D["shrink"][vc] = fi
            D["counter"].append((fi, k["alive_after"]))
            if kl >= 0:
                D["feed"].append((fi, f"{names[kl]} съел {acc[vc]}", kl == champ, kl))
            ev("hit", big=big, final=last)
            if kl == champ:
                champ_kills += 1
            if kl == boss:
                boss_kills += 1
            # --- титры ---
            if last:
                freeze = 26
                outro_start = fi
                D["freeze"] = (fi / FPS, (fi + freeze) / FPS)
            elif idx == 0:
                cap(pick(rc, ["ПЕРВАЯ КРОВЬ", "ПЕРВЫЙ УЖИН", "СЧЁТ ОТКРЫТ"]),
                    f"{names[kl]} съел {acc[vc]}" if kl >= 0 else "двое на одного", color=RED, dur=1.4)
            elif idx == 2 and k["step"] - first_step < 40:
                cap(pick(rc, ["НАЧАЛАСЬ РЕЗНЯ", "ШВЕДСКИЙ СТОЛ ОТКРЫТ", "ПОНЕСЛАСЬ"]), color=RED, dur=1.1)
            elif kl == boss and boss_kills == 2 and k["alive_after"] > 3:
                cap(f"{BO}: 2 ЖЕРТВЫ", pick(rc, ["и он только разогревается",
                                                 "аппетит приходит во время еды", "кто следующий?"]),
                    dur=1.3)
            elif kl == champ and champ_kills == 1 and k["alive_after"] > 3:
                cap(pick(rc, [f"{CH} ПРОСНУЛСЯ", f"{CH} НЕ ТАК ПРОСТ", f"{CH} ВКЛЮЧИЛСЯ"]),
                    f"и съел {acc[vc]}", color=GOLD, dur=1.6)
            elif k["alive_after"] == 3:
                cap("ОСТАЛОСЬ ТРОЕ",
                    f"{names[boss]}: {boss_kills} {plural(boss_kills, 'жертва', 'жертвы', 'жертв')}" if boss_kills else "все голодные",
                    color=RED, dur=1.6)
            elif k["alive_after"] == 2:
                cap("ФИНАЛ", color=RED, dur=1.0, big=True)
                vs_wait_step = k["step"] + 8
            if (not chaos_done and idx >= 3 and k["alive_after"] > 3
                    and k["step"] - first_step < 100
                    and (idx + 1 >= len(kills) or kills[idx + 1]["step"] - k["step"] > 50)):
                chaos_done = True
                nd = 12 - k["alive_after"]
                sec = max(1, round((k["step"] - first_step) * sim.DT))
                cap(f"{nd} {plural(nd, 'ТРУП', 'ТРУПА', 'ТРУПОВ')}",
                    f"за {sec} {plural(sec, 'секунду', 'секунды', 'секунд')}", color=RED, dur=1.5,
                    at=fi + 20)

        # --- VS-карточка ---
        if vs_wait_step is not None and vs_start is None and s_new >= vs_wait_step:
            vs_start, vs_end = fi, fi + int(2.3 * FPS)
            ev("vs")
        if vs_start is not None and fi == vs_end:
            cap(pick(rc, ["КТО ПЕРВЫЙ?", "КТО КОГО?", "ОДИН НА ОДИН"]), dur=1.3)
        if (vs_start is not None and fi > vs_end and not close_said and n_alive == 2
                and dmin < 0.42 and outro_start is None):
            close_said = True
            cap(pick(rc, ["СЕЙЧАС БУДЕТ…", "ДЕРЖИСЬ…", "ОДИН РЫВОК…"]), color=RED, dur=1.2)

        step_particles(spd * sim.DT)
        s = s_new

        # --- замедление / шторки ---
        slow_tgt = 1.0 if (win is not None or freeze > 0
                           or (vs_start is not None and vs_start <= fi < vs_end)) else 0.0
        st["slow"] += (slow_tgt - st["slow"]) * 0.2
        st["letter"] += (max(slow_tgt, 0.0) - st["letter"]) * 0.15

        # --- камера ---
        I = interp(S, s)
        if outro_start is not None:
            move_cam(I["pos"][champ] + np.array([0, 0.04]), 2.7, 0.08, 0.06)
        elif win is not None:
            k = win[3]
            mid = (I["pos"][k["killer"]] + I["pos"][k["victim"]]) / 2
            move_cam(mid + np.array([0, 0.03]), 3.2 if win[2] else 2.5, 0.14, 0.12)
        elif n_alive == 2:
            a, b = A
            mid = (I["pos"][a] + I["pos"][b]) / 2
            d = np.linalg.norm(I["pos"][a] - I["pos"][b])
            move_cam(mid, float(np.clip(1.15 / (d + 0.3), 1.0, 2.6)), 0.07, 0.05)
        else:
            move_cam(HOME, 1.0 + 0.02 * np.sin(fi / 40), 0.08, 0.08)
        if freeze > 0:
            st["punch"] += (0.12 - st["punch"]) * 0.3
        st["shake"] *= 0.84
        st["punch"] *= 0.86

        vs_a = 0.0
        if vs_start is not None:
            age = fi - vs_start
            vs_a = min(1, age / 8) * min(1, max(0, (vs_end - fi) / 8))
        extra = dict(vs=vs_a, vs_age=(fi - vs_start) if vs_start is not None else 0,
                     hb=(n_alive == 2 or win is not None), dmin=dmin,
                     outro=(fi - outro_start) if outro_start is not None else -1)
        record(s, np.ones((N, 2)), "sim", extra)
        fi += 1

        if outro_start is not None:
            o = fi - outro_start
            if o == int(0.9 * FPS):
                cap(CH, EP.get("champ_sub", "ЧЕМПИОН БАНКИ"), color=GOLD, dur=2.1, big=True, sfx=False)
                ev("reveal")
            if o == int(3.0 * FPS):
                g = S["size"][-1][champ] / size0[champ]
                gs = f"{g:.1f}".replace(".", ",")
                cap(f"СЪЕЛ {champ_kills}", f"и вырос в {gs} раза", color=GOLD, dur=1.6)
            if o == int(4.7 * FPS):
                cta = P_.get("outro_cta", "bet")
                if cta == "vote":
                    cap("КОГО ВЕРНУТЬ\nВ ФИНАЛ?", "пиши имя в комментах", dur=2.6)
                elif cta == "next" and EP.get("next_label"):
                    cap(EP["next_label"].upper(), "болей в комментах — фанаты кормят", dur=2.6)
                else:
                    cap("А ТЫ НА КОГО\nПОСТАВИЛ БЫ?", "пиши в комментах", dur=2.6)
            if o >= int(7.4 * FPS):
                break

    D["total"] = len(D["frames"])
    D["final_t"] = outro_start / FPS
    D["intro_t"] = INTRO / FPS
    D["champ_kills"] = champ_kills
    D["boss_kills"] = boss_kills
    D["growth"] = float(S["size"][-1][champ] / size0[champ])
    return D


# ------------------------------------------------------------------ выбор сида
def drama_score(S, kills, D) -> float:
    """Чем интереснее история, тем выше. Длина вне 38–60 с штрафуется."""
    total = D["total"] / FPS
    underdog = 1 - D["rank"] / (N - 1)
    duel = sum(1 for f in D["frames"] if f["mode"] == "sim" and f["alive"] == 2 and f["outro"] < 0) / FPS
    score = 2.0 * underdog + 0.6 * min(D["champ_kills"], 4) + (1.0 if D["boss_kills"] >= 2 else 0.0)
    score += 1.0 - abs(duel - 6.0) / 6.0 if duel > 1.0 else -1.0
    score += 0.4 * len(D["fatal"])
    if total < 38:
        score -= (38 - total) * 0.3
    if total > 60:
        score -= (total - 60) * 0.3
    return score


def direct(base_seed: int, candidates: int = 8, log=print):
    best = None
    for k in range(candidates * 3):
        if best is not None and k >= candidates:
            break
        seed = base_seed + 101 * k
        res = simulate(seed)
        if res is None:
            continue
        S, kills, size0 = res
        D = build_timeline(S, kills, size0, cap_seed=seed)
        sc = drama_score(S, kills, D)
        log(f"  сид {seed}: {D['total'] / FPS:.1f} с, чемпион ранг {D['rank']}, съел {D['champ_kills']}, "
            f"score {sc:.2f}")
        if best is None or sc > best[0]:
            best = (sc, seed, S, kills, size0, D)
    if best is None:
        raise RuntimeError("ни один сид не дал единственного победителя")
    return best


# ------------------------------------------------------------------ отрисовка
def radial(nx, ny, center, c_in, c_out, power=1.4, extent=(-1, 1, -1, 1), radius=1.0):
    x = np.linspace(extent[0], extent[1], nx)
    y = np.linspace(extent[2], extent[3], ny)
    X, Y = np.meshgrid(x, y)
    r = np.clip(np.hypot(X - center[0], Y - center[1]) / radius, 0, 1) ** power
    c_in = np.array(matplotlib.colors.to_rgb(c_in))
    c_out = np.array(matplotlib.colors.to_rgb(c_out))
    return c_in * (1 - r[..., None]) + c_out * r[..., None]


_BG_CACHE: dict = {}


def static_layers(cache_dir: Path | None):
    """Фон и пол банки не меняются между роликами — считаем один раз и кладём в cache/."""
    if "bg" in _BG_CACHE:
        return _BG_CACHE["bg"], _BG_CACHE["floor"]
    path = cache_dir / "jar_layers.npz" if cache_dir else None
    if path and path.exists():
        z = np.load(path)
        bg, floor = z["bg"], z["floor"]
    else:
        bg = radial(300, 400, (0, 0.1), "#2a1d14", "#050507", 1.1, (-3, 3, -4, 4), 2.6)
        rng = np.random.default_rng(3)
        floor = radial(500, 500, (-0.25, 0.3), "#e2d2b0", "#5e4d37", 1.6, (-1, 1, -1, 1), 1.45)
        floor *= (1 + 0.05 * rng.standard_normal((500, 500, 1)))
        floor = np.clip(floor, 0, 1)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, bg=bg.astype(np.float32), floor=floor.astype(np.float32))
    _BG_CACHE["bg"], _BG_CACHE["floor"] = bg, floor
    return bg, floor


class Renderer:
    def __init__(self, S, D, cache_dir=None):
        self.S, self.D = S, D
        self.fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
        self.fig.patch.set_facecolor("#060608")
        ax = self.ax = self.fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.set_aspect("auto")
        ov = self.ov = self.fig.add_axes([0, 0, 1, 1])
        ov.axis("off")
        ov.set_xlim(0, 1)
        ov.set_ylim(0, 1)
        ov.patch.set_alpha(0)

        bg, floor = static_layers(cache_dir)
        ax.imshow(bg, extent=(-3, 3, -4, 4), origin="lower", zorder=0, interpolation="bilinear")
        im = ax.imshow(floor, extent=(-1, 1, -1, 1), origin="lower", zorder=1,
                       interpolation="bilinear")
        clip = Circle((0, 0), 1.0, transform=ax.transData)
        im.set_clip_path(clip)
        self.rim_shadow = Circle((0, 0), 0.975, fc="none", ec=(0, 0, 0, 0.28), zorder=2)
        self.rim = Circle((0, 0), 1.0, fc="none", ec=(0.62, 0.80, 0.86, 0.55), zorder=20)
        self.rim_outer = Circle((0, 0), 1.035, fc="none", ec=(0.62, 0.80, 0.86, 0.14), zorder=20)
        self.rim_hl = Arc((0, 0), 1.96, 1.96, theta1=105, theta2=165,
                          ec=(1, 1, 1, 0.55), zorder=21)
        self.rim_hl2 = Arc((0, 0), 1.96, 1.96, theta1=-60, theta2=-35,
                           ec=(1, 1, 1, 0.25), zorder=21)
        for p in (self.rim_shadow, self.rim, self.rim_outer, self.rim_hl, self.rim_hl2):
            ax.add_patch(p)
        self.dyn = []
        self.fp_black = font_manager.FontProperties(fname=FONT_BLACK)
        self.fp_bold = font_manager.FontProperties(fname=FONT_BOLD)

    # --- утилиты ---
    def add(self, artist, axes=None):
        (axes or self.ax).add_artist(artist)
        self.dyn.append(artist)
        return artist

    def text(self, x, y, s, size, color, alpha=1.0, bold=False, axes=None, zorder=60,
             stroke=None, transform=None):
        fp = (self.fp_bold if bold else self.fp_black).copy()
        fp.set_size(size)
        axes = axes or self.ov
        t = axes.text(x, y, s, fontproperties=fp, color=color, alpha=alpha, ha="center",
                      va="center", zorder=zorder, linespacing=0.95, multialignment="center",
                      clip_on=False)
        sw = size * 0.18 if stroke is None else stroke
        t.set_path_effects([pe.withStroke(linewidth=sw, foreground=(0, 0, 0, 0.92 * alpha))])
        self.dyn.append(t)
        return t

    def draw_fatalities(self, fi, I, lwz, z):
        for (f0, kind, p, kl, vc) in self.D["fatal"]:
            age = fi - f0
            if not 0 <= age < 48:
                continue
            q = age / 48
            label, col = FINISHERS[kind]
            sz = I["size"][vc]
            if kind == "cocoon":                        # паутина закручивается вокруг жертвы
                turns = 3.5 * ease(age / 20)
                th = np.linspace(0, 2 * np.pi * turns, 120)
                rr = sz * (2.6 - 1.4 * th / (2 * np.pi * 3.5 + 1e-9))
                seg = np.c_[p[0] + rr * np.cos(th + age * 0.15), p[1] + rr * np.sin(th + age * 0.15)]
                lc = LineCollection([seg], colors=[(1, 1, 1, 0.85 * (1 - 0.6 * q))],
                                    linewidths=0.004 * lwz, zorder=14)
                self.add(lc)
            elif kind == "venom":                       # зелёная волна яда
                for k in range(3):
                    r = sz * (1.5 + 4 * ease((age - 4 * k) / 24))
                    if age >= 4 * k:
                        self.add(Circle(p, r, fc="none", ec="#7dff4a", alpha=0.6 * (1 - q),
                                        lw=0.008 * lwz * (1 - q), zorder=14))
            elif kind == "guillotine":                  # два крестовых разреза
                L = sz * 4.5 * ease(age / 6)
                for a in (np.pi / 4, -np.pi / 4):
                    d = np.array([np.cos(a), np.sin(a)]) * L
                    lc = LineCollection([[p - d, p + d]], colors=[(1, 0.2, 0.2, 0.9 * (1 - q))],
                                        linewidths=0.012 * lwz * (1 - 0.5 * q), zorder=14)
                    self.add(lc)
            elif kind == "drain":                       # пульсирующий фиолетовый ореол
                r = sz * (2.2 + 0.4 * np.sin(age * 0.8))
                self.add(Circle(p, r, fc="#c77dff", ec="none", alpha=0.25 * (1 - q), zorder=8))
            # подпись приёма над местом убийства, в экранных координатах и в средней зоне кадра,
            # чтобы не налезать на счётчик сверху и на титры
            a = min(1, age / 3) * min(1, (48 - age) / 8)
            fs = float(np.clip(22 * z ** 0.6, 20, 40)) * (1 + 0.4 * np.exp(-age / 3))
            (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
            sx = (p[0] - x0) / (x1 - x0)
            sy = (p[1] + sz * 4.2 - y0) / (y1 - y0) + 0.02
            sx, sy = float(np.clip(sx, 0.25, 0.75)), float(np.clip(sy, 0.30, 0.64))
            self.text(sx, sy, label, fs, col, alpha=a, zorder=58, stroke=fs * 0.22)

    def draw(self, fi):
        S, D, R = self.S, self.D, self.D["frames"][fi]
        for a in self.dyn:
            a.remove()
        self.dyn = []
        ax, ov = self.ax, self.ov
        z = R["z"]
        cx, cy = R["cam"]
        ax.set_xlim(cx - VIEW_W / z, cx + VIEW_W / z)
        ax.set_ylim(cy - VIEW_H / z, cy + VIEW_H / z)
        ppw = W_PX / (2 * VIEW_W / z)          # пикселей на мировую единицу
        pt = 72 / DPI                           # пикселей -> points
        lwz = ppw * pt                          # мировая единица в points

        self.rim.set_linewidth(0.012 * lwz)
        self.rim_outer.set_linewidth(0.03 * lwz)
        self.rim_shadow.set_linewidth(0.03 * lwz)
        self.rim_hl.set_linewidth(0.012 * lwz)
        self.rim_hl2.set_linewidth(0.008 * lwz)

        I = interp(S, R["s"])
        champ, names = D["champ"], D["names"]
        outro = R.get("outro", -1)

        if len(R["str_"]):
            sc = ax.scatter(R["stp"][:, 0], R["stp"][:, 1], s=(2 * R["str_"] * lwz) ** 2,
                            c=R["stc"], alpha=0.4, linewidths=0, zorder=3)
            self.dyn.append(sc)

        if outro >= 0:
            ra = min(1, max(0, (outro - 18) / 25))
            if ra > 0:
                c = I["pos"][champ]
                for k in range(12):
                    th = k * 30 + fi * 0.6
                    self.add(Wedge(c, 1.2, th, th + 9, fc=GOLD, ec="none",
                                   alpha=0.07 * ra, zorder=4))
                self.add(Circle(c, I["size"][champ] * (3.2 + 0.3 * np.sin(fi / 5)), fc=GOLD,
                                ec="none", alpha=0.22 * ra, zorder=5))

        for (f0, p, lvl) in D["shocks"]:
            age = fi - f0
            if 0 <= age < 16:
                q = age / 16
                r = 0.05 + (0.25 + 0.25 * lvl) * ease(q)
                col = "white" if lvl else RED
                self.add(Circle(p, r, fc="none", ec=col, alpha=0.7 * (1 - q),
                                lw=(0.012 + 0.008 * lvl) * lwz * (1 - q), zorder=6))

        segs, cols, lws = [], [], []
        for i in range(N):
            sc_, al = R["vis"][i]
            if al <= 0:
                continue
            alive = bool(I["alive"][i])
            size = I["size"][i] * sc_ * (1.0 if I["alive"][i] else 0.78)
            if not alive and i in D["shrink"]:          # «высосан досуха» — сморщенный труп
                size *= 1 - 0.45 * ease((fi - D["shrink"][i]) / 20)
            pos = I["pos"][i]
            phase = I["phase"][i]
            if R["mode"] == "intro":
                phase = phase + 0.35 * np.sin(R["idle"] * 0.25 + i)
            head = I["head"][i]
            self.add(Circle(pos + np.array([0.012, -0.02]) * sc_,
                            size * (1.9 if I["alive"][i] else 1.25), fc="black",
                            ec="none", alpha=(0.28 if I["alive"][i] else 0.15) * al, zorder=7))
            stt = I["state"][i]
            if alive and stt in (sim.HUNT, sim.FIGHT) and R["mode"] == "sim":
                gc = "#ff8c1a" if stt == sim.HUNT else RED
                pulse = 0.5 + 0.5 * np.sin(fi * 0.6 + i)
                self.add(Circle(pos, size * (2.6 + 0.4 * pulse), fc=gc, ec="none",
                                alpha=(0.11 + 0.08 * pulse) * al, zorder=8))
            abd, ceph, s16 = sim.spider_geometry(pos, head, size, phase, alive)
            if alive:
                base = np.array(matplotlib.colors.to_rgb(GOLD if i == champ else PALETTE[i]))
                if i == champ:
                    base = base * 0.82
                if i == D["boss"]:
                    base = np.array([0.30, 0.06, 0.06])
                dim = 0.45 + 0.55 * max(I["hp"][i], 0)
                body = np.clip(base * dim, 0, 1)
                leg_c = (0.12, 0.08, 0.05, al)
                lw_leg = max(0.6, 0.0075 * lwz * (size / 0.045))
            else:
                body = np.array([0.42, 0.38, 0.34])
                leg_c = (0.3, 0.27, 0.24, 0.8 * al)
                lw_leg = max(0.5, 0.005 * lwz)
            segs += s16
            cols += [leg_c] * len(s16)
            lws += [lw_leg] * len(s16)
            edge = (0.08, 0.05, 0.03, al)
            self.add(Circle(abd, size, fc=(*body, al), ec=edge, lw=0.004 * lwz, zorder=10))
            hl = abd + np.array([-0.3, 0.35]) * size
            self.add(Circle(hl, size * 0.38, fc=(1, 1, 1, 0.22 * al), ec="none", zorder=11))
            self.add(Circle(ceph, size * 0.65, fc=(*(body * 0.8), al), ec=edge,
                            lw=0.004 * lwz, zorder=11))
            if alive:
                d = np.array([np.cos(head), np.sin(head)])
                nrm = np.array([-d[1], d[0]])
                for sgn in (-1, 1):
                    e = ceph + d * size * 0.45 + nrm * sgn * size * 0.22
                    self.add(Circle(e, size * 0.1, fc=(1, 1, 1, 0.9 * al), ec="none", zorder=12))
                fs = float(np.clip(13 * z ** 0.75, 12, 30))
                col = GOLD if i == champ else (1, 0.55, 0.5) if i == D["boss"] else "white"
                self.text(pos[0], pos[1] - size * 2.9 - 0.02 / z ** 0.3, names[i], fs, col,
                          alpha=0.92 * al, bold=True, axes=ax, zorder=30, stroke=fs * 0.25)
                if i == champ:
                    self.add(RegularPolygon((pos[0], pos[1] + size * 3.2 + 0.02 / z ** 0.3), 3,
                                            radius=0.018 / z ** 0.3, orientation=np.pi,
                                            fc=GOLD, ec="black", lw=1.2, zorder=30))
        if segs:
            lc = LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", zorder=9)
            self.add(lc)

        if len(R["pr"]):
            rgba = np.c_[R["pc"], 0.25 + 0.75 * R["pa"]]
            sc = ax.scatter(R["pp"][:, 0], R["pp"][:, 1], s=(2 * R["pr"] * lwz) ** 2,
                            c=rgba, linewidths=0, zorder=13)
            self.dyn.append(sc)

        self.draw_fatalities(fi, I, lwz, z)

        # ---------------- HUD ----------------
        lb = 0.065 * R["letter"]
        if lb > 0.002:
            self.add(Rectangle((0, 1 - lb), 1, lb, fc="black", ec="none", zorder=40), ov)
            self.add(Rectangle((0, 0), 1, lb, fc="black", ec="none", zorder=40), ov)

        cnt, cf = None, 0
        for (f0, v) in D["counter"]:
            if f0 <= fi:
                cnt, cf = v, f0
        if cnt is not None:
            pop = 1 + 0.55 * np.exp(-(fi - cf) / 4)
            ccol = GOLD if cnt == 1 else RED if cnt <= 3 else "white"
            self.text(0.5, 0.952, "ОСТАЛОСЬ", 19, (1, 1, 1), alpha=0.75, bold=True)
            self.text(0.5, 0.902, str(cnt), 74 * pop, ccol)
        if R["mode"] == "sim" and outro < 0:
            x0, w, y = 0.34, 0.32, 0.848
            h = R["hunger"]
            self.add(Rectangle((x0, y), w, 0.008, fc=(1, 1, 1, 0.15), ec="none", zorder=45), ov)
            self.add(Rectangle((x0, y), w * h, 0.008, fc=(1, 0.18 + 0.4 * (1 - h), 0.1, 0.9),
                               ec="none", zorder=46), ov)
            self.text(0.5, 0.868, "ГОЛОД", 12, (1, 1, 1), alpha=0.6, bold=True, stroke=2)

        active = None
        for c in D["caps"]:
            if c["f"] <= fi < c["f"] + c["dur"]:
                active = c
        if active is not None:
            age = fi - active["f"]
            left = active["f"] + active["dur"] - fi
            a = min(1, age / 3) * min(1, left / 6)
            sc_ = 1 + 0.35 * np.exp(-age / 3.0) * np.cos(age * 0.7)
            base = 92 if active["big"] else 58
            longest = max(len(x) for x in active["text"].split("\n"))
            base *= min(1.0, (9 if active["big"] else 15) / max(longest, 1))   # длинный титр — мельче
            two = "\n" in active["text"]
            ym = 0.78 if two else 0.765
            self.text(0.5, ym, active["text"], base * sc_, active["color"], alpha=a)
            if active["sub"]:
                ys = ym - (0.072 if two else 0.05) - (0.015 if active["big"] else 0)
                self.text(0.5, ys, active["sub"], 27, "white", alpha=a * min(1, age / 6),
                          bold=True)

        shown = [e for e in D["feed"] if 0 <= fi - e[0] < 120][-3:]
        for k, (f0, txt, is_champ, _kl) in enumerate(reversed(shown)):
            age = fi - f0
            a = min(1, age / 4) * min(1, (120 - age) / 25)
            self.text(0.5, 0.215 - 0.034 * k, txt, 22 if k == 0 else 18,
                      GOLD if is_champ else "white", alpha=a * (1 - 0.25 * k), bold=True)

        if R.get("vs", 0) > 0.01:
            a, age = R["vs"], R["vs_age"]
            e = ease(age / 10)
            boss = D["boss"]
            self.add(Rectangle((0, 0.385), 1, 0.23, fc="black", ec="none", alpha=0.72 * a,
                               zorder=55), ov)
            self.add(Rectangle((0, 0.385), 1, 0.004, fc=GOLD, alpha=a, zorder=56), ov)
            self.add(Rectangle((0, 0.611), 1, 0.004, fc=RED, alpha=a, zorder=56), ov)
            ck = sum(1 for f in D["feed"] if f[0] <= fi and f[3] == champ)
            bk = sum(1 for f in D["feed"] if f[0] <= fi and f[3] == boss)
            cn, bn = names[champ].upper(), names[boss].upper()
            self.text(0.24 - 0.5 * (1 - e), 0.52, cn, 46 if len(cn) <= 7 else 36, GOLD, alpha=a)
            self.text(0.24 - 0.5 * (1 - e), 0.46, f"съел {ck}", 24, "white", alpha=a, bold=True)
            self.text(0.76 + 0.5 * (1 - e), 0.52, bn, 46 if len(bn) <= 7 else 36, (1, 0.4, 0.35), alpha=a)
            self.text(0.76 + 0.5 * (1 - e), 0.46, f"съел {bk}", 24, "white", alpha=a, bold=True)
            self.text(0.5, 0.497, "VS", 84 * (1 + 0.8 * np.exp(-age / 3)), RED, alpha=a)

        fl = 0.0
        flc = "white"
        for (f0, c, strength) in D["flashes"]:
            age = fi - f0
            if 0 <= age < 20:
                v = strength * np.exp(-age / 3.5)
                if v > fl:
                    fl, flc = v, c
        if fl > 0.01:
            self.add(Rectangle((0, 0), 1, 1, fc=flc, ec="none", alpha=min(fl, 0.9), zorder=70), ov)

        fade = 0.0
        if fi < 6:
            fade = 1 - fi / 6
        tail = D["total"] - fi
        if tail < 20:
            fade = max(fade, 1 - tail / 20)
        if fade > 0.01:
            self.add(Rectangle((0, 0), 1, 1, fc="black", ec="none", alpha=fade, zorder=80), ov)

    def frame_bytes(self, fi):
        self.draw(fi)
        self.fig.canvas.draw()
        return bytes(self.fig.canvas.buffer_rgba())


# ------------------------------------------------------------------ рендер (несколько процессов)
_G = {}


def render_chunk(args):
    lo, hi, path = args
    r = Renderer(_G["S"], _G["D"], _G.get("cache"))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W_PX}x{H_PX}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(lo, hi):
        p.stdin.write(r.frame_bytes(fi))
    p.stdin.close()
    p.wait()
    return path


# ------------------------------------------------------------------ звук
SR = 44100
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


def place(buf, t, x, g=1.0):
    i = int(round(t * SR))
    if i < 0 or i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    buf[i:j] += x[:j - i] * g


def fatal_sfx(kind):
    """Короткий фирменный звук приёма поверх удара."""
    if kind == "cocoon":                       # шелест паутины по кругу
        n = int(0.9 * SR)
        return sweep(noise(n), lambda q: 2500 + 2000 * np.sin(q * 14), 0.3) * np.hanning(n) * 0.9
    if kind == "venom":                        # шипение
        n = int(0.8 * SR)
        return bfilt(noise(n), "bandpass", [3000, 9000]) * np.exp(-_t(n) / 0.35) * 0.8
    if kind == "slam":                         # двойной сабвуферный удар
        x = impact(True)
        y = np.zeros(len(x) + int(0.13 * SR))
        y[:len(x)] += x
        y[int(0.13 * SR):] += 0.7 * x
        return y * 0.7
    if kind == "guillotine":                   # лязг лезвия
        n = int(0.6 * SR)
        t = _t(n)
        return (np.sin(2 * np.pi * 2400 * t) + 0.6 * np.sin(2 * np.pi * 3720 * t)) * np.exp(-t / 0.12) * 0.5 \
            + whoosh(0.6, 6000, 800, 0.2) * 0.4
    if kind == "drain":                        # всасывание: глиссандо вниз
        n = int(1.0 * SR)
        t = _t(n)
        f = 600 * np.exp(-t / 0.4) + 80
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1, t / 0.05) * np.exp(-t / 0.5) * 0.5
    return np.zeros(1)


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

    drone, beat, sfx, hb, sk, music = (np.zeros(n) for _ in range(6))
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
        k += 1
        t += stp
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
        elif kind == "slam":
            place(sfx, t, impact(False), 0.8)
            add_duck(t)
        elif kind == "slam_big":
            place(sfx, t, impact(True), 0.9)
            place(sfx, t, crunch(), 0.4)
            add_duck(t, 0.8)
        elif kind == "whoosh_in":
            place(sfx, t, whoosh(0.6, 300, 6000, 0.8), 0.5)
        elif kind == "whoosh_out":
            place(sfx, t, whoosh(0.5, 5000, 300, 0.3), 0.45)
        elif kind == "drop":
            place(sfx, t, impact(True), 1.0)
            cr = bfilt(noise(int(2.5 * SR)), "highpass", 4000) * np.exp(-_t(int(2.5 * SR)) / 0.7)
            place(sfx, t, cr, 0.18)
            add_duck(t, 0.7)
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
        elif kind == "fatal":
            place(sfx, t + 0.03, fatal_sfx(kw["finisher"]), 0.6)
        elif kind == "riser_final":
            pass
        elif kind == "vs":
            place(sfx, t, impact(True), 0.85)
            place(sfx, t - 0.3, whoosh(0.5, 400, 7000, 0.85), 0.5)
            add_duck(t, 0.7)
        elif kind == "reveal":
            place(sfx, t, impact(True), 0.7)
            bell_k = chord_k if chord_k >= 0.75 else chord_k * 2      # колокольчики в той же тональности
            for k2, f in enumerate((880, 1318.5, 1760)):
                place(music, t + 0.05 + k2 * 0.09, bell(f * bell_k), 0.35)
            add_duck(t, 0.5)

    m = int(2.6 * SR)
    p = np.linspace(0, 1, m)
    rs = sweep(noise(m), lambda q: 250 * 24 ** q, 0.5) * p ** 2.2 * 1.4
    rs += np.sin(2 * np.pi * np.cumsum(140 * 6 ** p) / SR) * p ** 3 * 0.25
    place(sfx, final_t - 2.6, rs, 0.6)
    chord = [f * chord_k for f in (110, 164.81, 220, 261.63, 329.63, 493.88)]
    place(music, final_t + 0.05, pad(chord, total - final_t + 0.5, 1.5, 2.0), 0.9)

    sfx_wet = reverb(sfx, 1.6, 0.25, 1)
    beat = reverb(beat, 0.9, 0.12, 2)
    mixL = (0.30 * drone + 0.55 * beat) * duck + 0.9 * sfx_wet + 0.75 * hb + 0.10 * sk \
        + 0.6 * reverb(music, 2.5, 0.35, 3)
    mixR = (0.30 * drone + 0.55 * beat) * duck + 0.9 * reverb(sfx, 1.6, 0.25, 4) + 0.75 * hb \
        + 0.10 * np.roll(sk, 300) + 0.6 * reverb(music, 2.5, 0.35, 5)
    st = np.stack([mixL, mixR], 1)
    st = st[: int(total * SR)]
    fade = int(0.6 * SR)
    st[-fade:] *= np.linspace(1, 0, fade)[:, None]
    st = np.tanh(1.3 * st / np.abs(st).max())
    st = st / np.abs(st).max() * 0.93
    wavfile.write(path, SR, (st * 32767).astype(np.int16))


# ------------------------------------------------------------------ точка входа для конвейера
def generate(episode: dict, out_path: Path, cache_dir: Path | None = None, workers: int | None = None,
             candidates: int = 8, preview: bool = False, log=print) -> dict:
    """Собрать ролик эпизода. Возвращает итоги боя для турнира и аналитики."""
    global EP
    EP = episode
    assert len(EP["slots"]) == N, "в эпизоде должно быть 12 пауков"
    work = Path(out_path).with_suffix("")
    work = work.parent / (work.name + "_build")
    work.mkdir(parents=True, exist_ok=True)

    log("режиссёр выбирает сид…")
    score, seed, S, kills, size0, D = direct(int(EP["seed"]), candidates, log)
    log(f"выбран сид {seed}: {D['total'] / FPS:.1f} с, финал на {D['final_t']:.1f} с")
    _G["S"], _G["D"], _G["cache"] = S, D, cache_dir

    if preview:
        r = Renderer(S, D, cache_dir)
        caps = [c["f"] + 8 for c in D["caps"]] + [f[0] + 10 for f in D["fatal"]]
        picks = sorted(set([20, 60, 115] + caps + [D["total"] - 40]))
        for fi in picks:
            if fi < D["total"]:
                r.draw(fi)
                r.fig.savefig(work / f"prev_{fi:04d}.png", dpi=DPI / 2)
        log(f"превью: {work}")
    else:
        wav = work / "audio.wav"
        build_audio(D, str(wav), EP["params"])
        nw = workers or max(1, os.cpu_count() or 2)
        bounds = np.linspace(0, D["total"], nw + 1).astype(int)
        jobs = [(bounds[k], bounds[k + 1], str(work / f"part{k}.mp4")) for k in range(nw)]
        with mp.get_context("fork").Pool(nw) as p:
            parts = p.map(render_chunk, jobs)
        lst = work / "parts.txt"
        lst.write_text("".join(f"file '{os.path.abspath(q)}'\n" for q in parts))
        raw = work / "video.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", str(raw)], check=True)
        a, b = D.get("freeze", (0, 0))
        vf = (f"hue=s=0:enable='between(t,{a:.3f},{b:.3f})',"
              f"vignette=PI/4.2,noise=alls=4:allf=t+u,eq=contrast=1.06:saturation=1.08")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-i", str(wav), "-vf", vf,
                        "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                        str(out_path)], check=True)
        shutil.rmtree(work, ignore_errors=True)

    slots = EP["slots"]
    champ, boss = D["champ"], D["boss"]
    kills_by = {}
    eaten = []
    for k in kills:
        if k["killer"] >= 0:
            sid = slots[k["killer"]]["id"]
            kills_by[sid] = kills_by.get(sid, 0) + 1
        eaten.append(slots[k["victim"]]["id"])
    return {
        "winner": slots[champ]["id"], "runner_up": slots[boss]["id"],
        "duration": D["total"] / FPS, "seed": seed, "drama": round(score, 2),
        "champ_rank": D["rank"], "champ_kills": D["champ_kills"], "growth": round(D["growth"], 2),
        "kills": kills_by, "eliminated": eaten,
        "fatalities": [FINISHERS[f[1]][0] for f in D["fatal"]],
    }


def demo_episode(seed=0) -> dict:
    import yaml
    roster = yaml.safe_load((Path(__file__).resolve().parent.parent / "config" / "roster.yaml")
                            .read_text(encoding="utf-8"))["spiders"]
    slots = [dict(s, fan_bonus=0.0) for s in roster[:12]]
    slots[3]["fan_bonus"] = 0.12
    return {"seed": seed, "slots": slots, "intro_sub": "отбор #1 · выходит один",
            "champ_sub": "ПРОХОДИТ В ФИНАЛ СЕЗОНА", "next_label": "Завтра — отбор #2",
            "params": {"hook": "survive_one", "pace": 1.0, "bpm": 140, "scale": "a_minor",
                       "outro_cta": "bet", "title_style": "story"}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/demo.mp4")
    ap.add_argument("--candidates", type=int, default=8)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res = generate(demo_episode(args.seed), Path(args.out), Path("cache"), candidates=args.candidates,
                   preview=args.preview)
    print(res)
