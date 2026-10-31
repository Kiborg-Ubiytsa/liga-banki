#!/usr/bin/env python3
"""
«Лига Банки» — генератор YouTube Shorts (1080x1920, 30 fps, со звуком).

Основа — исходный spiders_short.py: агентная модель (spider_sim.py, без изменений),
режиссура с замедлениями и камерой, рендер matplotlib, синтез звука (audio.py).

Поверх:
  * физика: отбрасывание при ударах, тела не проходят друг сквозь друга, выбывших отшвыривает,
    отскок от стекла;
  * понятные правила на экране (цвет свечения = поведение) и комикс-эффекты;
  * кастомные пауки (цвет, узор, аксессуар, корона чемпиона), локации по этапам сезона;
  * анимированная турнирная сетка в конце, фирменный логотип и джингл;
  * режиссёр перебирает несколько сидов и берёт самый драматичный;
  * без спойлеров: до финального вылета ролик ничем не выделяет победителя (интро
    представляет паука, выбранного до боя, подписи и слоу-мо одинаковы для всех,
    размер победителя на старте случаен от эпизода к эпизоду);
  * безопасный словарь (без крови и «трупов»), вариативные шутливые титры;
  * тематические сезоны (themes.py): костюмы, банки, титры, приёмы, оверлеи и цветокор
    берутся из темы эпизода (EP["theme"]); без темы — обычное оформление;
  * премьера сезона и финал — события (EP["kind"]): 2-секундная заставка до сброса пауков
    (премьера — новая крышка «СЕЗОН N» откручивается и слетает, тема сезона на ней;
    финал — прожекторы, золотые лучи, корона и «ФИНАЛ» под фанфары и гул трибун),
    плашка в углу на весь ролик, в финале — золотая рамка, «БОЙ ЗА КОРОНУ» и церемония
    после финального вылета: корона падает на голову чемпиона, конфетти, салют.

Ручной запуск:  python -m src.short_gen --demo [--preview] [--stage 1..5] [--theme halloween] [--kind final]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import argparse
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import (Circle, Rectangle, Arc, Wedge, RegularPolygon, Polygon, Ellipse, FancyBboxPatch,
                                PathPatch)
from matplotlib.path import Path as MPath
import matplotlib.patheffects as pe

from . import spider_sim as sim
from . import cta, fatal_girl, formats, jokes, lexicon, look, themes
from .audio import build_audio
from .brand import BRAND, GOLD, RED, BLUE, ORANGE, CREAM

EP: dict = {}


def TH() -> dict:
    """Оформление текущего эпизода (тема сезона или обычное)."""
    return themes.get(EP.get("theme"))

# ------------------------------------------------------------------ настройки
FPS = 30
W_PX, H_PX, DPI = 1080, 1920, 120
N = 12

VIEW_W = 1.12
VIEW_H = VIEW_W * H_PX / W_PX
HOME = np.array([0.0, 0.12])

_FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FONT_BLACK = str(_FONT_DIR / "InterDisplay-Black.otf")
FONT_BOLD = str(_FONT_DIR / "InterDisplay-ExtraBold.otf")
for _f in (FONT_BLACK, FONT_BOLD):
    font_manager.fontManager.addfont(_f)

EP: dict = {}     # текущий эпизод (см. demo_episode)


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


def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def bounce(x):
    """Падение с отскоком (для короны)."""
    x = min(max(x, 0.0), 1.0)
    n, d = 7.5625, 2.75
    if x < 1 / d:
        return n * x * x
    if x < 2 / d:
        x -= 1.5 / d
        return n * x * x + 0.75
    if x < 2.5 / d:
        x -= 2.25 / d
        return n * x * x + 0.9375
    x -= 2.625 / d
    return n * x * x + 0.984375


# ------------------------------------------------------------------ события сезона
OPENER_T = {"premiere": 2.0, "final": 2.0}     # длина заставки до сброса пауков, с
# призыв (src/cta.py): плашка «ЛАЙК = ПОДКОРМКА» после чемпиона, кнопка подписки на сетке
LIKE_T = (1.6, 2.7)                             # плашка появляется / паук жмёт лайк (с от чемпиона)
BRACKET_T = 3.8                                 # турнирная сетка без призыва
CTA_EXT = 1.8                                   # на столько дольше сетка: подписка и «1000 подписчиков»
SUB_AGE, SUB_PRESS = 80, 28                     # кадров от начала сетки до блока подписки / до нажатия
CROWN_LAND = 16                                 # кадров от «чемпиона» до приземления короны
LID = dict(slam=0.30, twist=1.15, pop=1.60)     # премьера: крышка падает, откручивается, слетает
FIN = dict(slam=0.27)                           # финал: удар «ФИНАЛ»


def episode_kind() -> str:
    """premiere / qualifier / final (см. tournament.episode_kind); старые эпизоды — по этапу."""
    k = EP.get("kind")
    if k:
        return k
    return "final" if (EP.get("bracket") or {}).get("stage", 0) > 4 else "qualifier"


# ------------------------------------------------------------------ физика поверх модели
ALLY_R = 0.34          # союзники в этом радиусе «наваливаются» вместе (команды и толпа против босса)
TEAM_HUNT = 0.18       # в командных боях охотятся раньше: бой не должен ждать голода


class PhysJar(sim.Jar):
    """Модель из spider_sim.py + команды + импульсы: удары отбрасывают, тела не перекрываются.

    team[i] = -1 — каждый сам за себя (битва, дуэль: поведение как в исходной модели);
    0/1 — команда: своих не трогает, охотится на ближайшего чужого и смелеет рядом с союзниками
    (сила стаи = сумма сил союзников рядом) — так толпа мелких наваливается на босса."""
    STRIKE_P = 0.10      # вероятность «удара» за шаг для пары в схватке
    KNOCK = 0.9          # скорость отбрасывания проигравшего обмен ударами
    FLING = 1.3          # скорость, с которой отшвыривает выбывшего
    DAMP = 7.0

    def __init__(self, n, seed, team=None):
        super().__init__(n, seed)
        self.vel = np.zeros((n, 2))
        self.strikes = []
        self.team = np.array(team if team is not None else [-1] * n, dtype=int)
        self.teamed = bool((self.team >= 0).any())
        self.hp_max = np.ones(n)                 # у босса запас здоровья больше (make_jar)
        self.boosts = []                         # бусты на поле: {pos, kind, born, taken, by}
        self.boost_events = []                   # (шаг, кто, вид, позиция)
        self.steps = 0
        self.boost_rng = np.random.default_rng(int(seed) + 991)
        self.dmg = 1.0                           # множитель урона: в дуэли меньше — бой дольше, больше обменов
        t = self.team
        self.enemy = (t[:, None] < 0) | (t[None, :] < 0) | (t[:, None] != t[None, :])
        np.fill_diagonal(self.enemy, False)

    def _base_step(self):
        """sim.Jar.step с командами (без команд — то же самое, что исходная модель)."""
        rng = self.rng
        alive_idx = np.flatnonzero(self.alive)
        if len(alive_idx) == 0:
            return
        self.hunger[alive_idx] = np.minimum(1.0, self.hunger[alive_idx] + sim.HUNGER_RATE * sim.DT)
        F = self.strength()
        diff = self.pos[None, :, :] - self.pos[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        dist[~self.alive, :] = np.inf
        dist[:, ~self.alive] = np.inf
        np.fill_diagonal(dist, np.inf)
        dist_e = np.where(self.enemy, dist, np.inf)
        thresh = TEAM_HUNT if self.teamed else sim.HUNT_THRESH

        self.state[:] = sim.WANDER
        speed = np.full(self.n, sim.V_WANDER)
        for i in alive_idx:
            j = int(np.argmin(dist_e[i]))
            if not np.isfinite(dist_e[i, j]):
                self.head[i] += sim.TURN_NOISE * np.sqrt(sim.DT) * rng.standard_normal()
                continue
            sense = sim.SENSE_R * (1 + 2 * self.hunger[i] ** 2) * (1.6 if self.teamed else 1.0)
            if dist_e[i, j] < sense:
                ang = np.arctan2(diff[i, j, 1], diff[i, j, 0])
                Fi = F[i]
                if self.teamed:
                    near = (~self.enemy[i]) & (dist[i] < ALLY_R) & self.alive
                    Fi = F[i] + F[near].sum()
                if self.hunger[i] > thresh and Fi >= 0.85 * F[j]:
                    target, self.state[i] = ang, sim.HUNT
                    speed[i] = sim.V_HUNT * (0.5 + self.hunger[i])
                elif Fi < F[j]:
                    target, self.state[i] = ang + np.pi, sim.FLEE
                    speed[i] = sim.V_FLEE
                else:
                    self.head[i] += sim.TURN_NOISE * np.sqrt(sim.DT) * rng.standard_normal()
                    speed[i] = 0.5 * sim.V_WANDER
                    continue
                d = sim.wrap(target - self.head[i])
                self.head[i] += np.clip(d, -sim.TURN_RATE * sim.DT, sim.TURN_RATE * sim.DT)
                self.head[i] += 0.3 * np.sqrt(sim.DT) * rng.standard_normal()
            else:
                self.head[i] += sim.TURN_NOISE * np.sqrt(sim.DT) * rng.standard_normal()
                if self.teamed:                     # в командах бродят к центру, а не замирают
                    to_c = np.arctan2(-self.pos[i, 1], -self.pos[i, 0])
                    self.head[i] += 0.25 * sim.wrap(to_c - self.head[i]) * sim.DT * 4
                elif rng.random() < 0.3:
                    speed[i] = 0.2 * sim.V_WANDER

        live = [b for b in self.boosts if b["taken"] is None]
        if live:                                   # голодный бежит к бусту, если он ближе врага
            for i in alive_idx:
                if self.state[i] == sim.FIGHT:
                    continue
                bd = [float(np.hypot(*(b["pos"] - self.pos[i]))) for b in live]
                k = int(np.argmin(bd))
                de = float(dist_e[i].min()) if np.isfinite(dist_e[i]).any() else 9.0
                if bd[k] < 0.55 and bd[k] < 0.8 * de and self.hunger[i] > 0.15:
                    d_ = live[k]["pos"] - self.pos[i]
                    ang = np.arctan2(d_[1], d_[0])
                    self.head[i] += np.clip(sim.wrap(ang - self.head[i]), -sim.TURN_RATE * sim.DT, sim.TURN_RATE * sim.DT)
                    speed[i] = max(speed[i], sim.V_HUNT * 0.9)
                    self.state[i] = sim.HUNT

        r = np.linalg.norm(self.pos, axis=1)
        phi = np.arctan2(self.pos[:, 1], self.pos[:, 0])
        near_w = self.alive & (r > sim.R_JAR - 3 * self.size)
        for i in np.flatnonzero(near_w):
            if np.cos(self.head[i] - phi[i]) > 0:
                t1, t2 = phi[i] + np.pi / 2, phi[i] - np.pi / 2
                self.head[i] = t1 if abs(sim.wrap(t1 - self.head[i])) < abs(sim.wrap(t2 - self.head[i])) else t2

        fighting = np.zeros(self.n, dtype=bool)
        for i in alive_idx:
            for j in alive_idx:
                if j <= i or not (self.alive[i] and self.alive[j]) or not self.enemy[i, j]:
                    continue
                if dist[i, j] < sim.CONTACT_K * (self.size[i] + self.size[j]):
                    fighting[[i, j]] = True
                    share_i = F[j] / (F[i] + F[j])
                    self.hp[i] -= self.dmg * sim.DAMAGE_K * sim.DT * share_i * rng.uniform(0.5, 1.5)
                    self.hp[j] -= self.dmg * sim.DAMAGE_K * sim.DT * (1 - share_i) * rng.uniform(0.5, 1.5)
                    self.head[i] = np.arctan2(diff[i, j, 1], diff[i, j, 0])
                    self.head[j] = self.head[i] + np.pi
                    self._resolve(i, j)
                    self._resolve(j, i)
        self.state[fighting & self.alive] = sim.FIGHT
        speed[fighting] = 0.02

        speed[~self.alive] = 0.0
        self.speed = speed
        self.pos += (speed * sim.DT)[:, None] * np.c_[np.cos(self.head), np.sin(self.head)]
        r = np.linalg.norm(self.pos, axis=1)
        lim = sim.R_JAR - self.size * 1.5
        out = r > lim
        self.pos[out] *= (lim[out] / r[out])[:, None]
        self.phase += speed * sim.DT * 120
        self.t += sim.DT
        self._boosts()

    def _boosts(self):
        """Бусты: появляются на поле по расписанию, кто первым коснулся — тот и съел."""
        self.steps += 1
        br = self.boost_rng
        alive_n = int(self.alive.sum())
        live = [b for b in self.boosts if b["taken"] is None]
        every = BOOST_EVERY.get(fmt(), 130)
        if (self.steps >= BOOST_FIRST and alive_n >= 2 and not live and len(self.boosts) < BOOST_MAX
                and (self.steps - BOOST_FIRST) % every == 0):
            for _ in range(30):
                r = 0.55 * np.sqrt(br.random())
                a = 2 * np.pi * br.random()
                p = np.array([r * np.cos(a), r * np.sin(a)])
                A = np.flatnonzero(self.alive)
                if len(A) == 0 or np.linalg.norm(self.pos[A] - p, axis=1).min() > 0.2:
                    break
            kind = BOOST_KINDS[int(br.integers(0, len(BOOST_KINDS)))]
            self.boosts.append({"pos": p, "kind": kind, "born": self.steps, "taken": None, "by": None})
        for b in self.boosts:
            if b["taken"] is not None:
                continue
            A = np.flatnonzero(self.alive)
            if not len(A):
                break
            d = np.linalg.norm(self.pos[A] - b["pos"], axis=1)
            k = int(np.argmin(d))
            i = int(A[k])
            if d[k] < self.size[i] * 1.6 + 0.02:
                b["taken"], b["by"] = self.steps, i
                if b["kind"] == "shawarma":            # лечит
                    self.hp[i] = min(self.hp_max[i], self.hp[i] + 0.6)
                    self.hunger[i] = 0.0
                elif b["kind"] == "protein":           # подрастает
                    self.size[i] *= 1.12
                else:                                  # энергетик: голодный и злой
                    self.hunger[i] = 1.0
                    self.hp[i] = min(self.hp_max[i], self.hp[i] + 0.25)
                self.boost_events.append((self.steps, i, b["kind"], b["pos"].copy()))

    def step(self):
        alive0 = self.alive.copy()
        self._base_step()
        rng, pos, size = self.rng, self.pos, self.size
        self.strikes = []
        F = self.strength()
        fighting = self.state == sim.FIGHT
        A = np.flatnonzero(self.alive)
        for a_i, i in enumerate(A):
            for j in A[a_i + 1:]:
                d = pos[j] - pos[i]
                dist = float(np.hypot(*d)) + 1e-9
                u = d / dist
                if (fighting[i] and fighting[j] and self.enemy[i, j]
                        and dist < sim.CONTACT_K * (size[i] + size[j]) * 1.05):
                    if rng.random() < self.STRIKE_P:
                        p_i = F[i] / (F[i] + F[j] + 1e-12)          # кто кого — по силе
                        w, l = (i, j) if rng.random() < p_i else (j, i)
                        sgn = 1.0 if l == j else -1.0
                        self.vel[l] += sgn * u * self.KNOCK
                        self.vel[w] -= sgn * u * self.KNOCK * 0.25
                        self.strikes.append((int(w), int(l), (pos[i] + pos[j]) / 2))
                else:
                    min_d = 1.05 * (size[i] + size[j])               # тела не проходят насквозь
                    if dist < min_d:
                        push = (min_d - dist) / 2
                        pos[i] -= u * push
                        pos[j] += u * push
        for v in np.flatnonzero(alive0 & ~self.alive):            # выбывшего отшвыривает
            if len(A):
                k = A[np.argmin(np.linalg.norm(pos[A] - pos[v], axis=1))]
                d = pos[v] - pos[k]
                self.vel[v] += d / (np.hypot(*d) + 1e-9) * self.FLING
        pos += self.vel * sim.DT
        self.vel *= np.exp(-self.DAMP * sim.DT)
        r = np.linalg.norm(pos, axis=1)
        lim = sim.R_JAR - size * 1.5
        out = r > lim
        if out.any():                                             # отскок от стекла
            nrm = pos[out] / r[out][:, None]
            vn = np.sum(self.vel[out] * nrm, axis=1)
            self.vel[out] -= (1.4 * np.maximum(vn, 0))[:, None] * nrm
            pos[out] = nrm * lim[out][:, None]

    def _resolve(self, victim, killer):
        """Как в модели, но лечение — до своего запаса здоровья (у босса он больше единицы)."""
        if self.hp[victim] > 0 or not self.alive[victim]:
            return
        self.alive[victim] = False
        self.state[victim] = sim.WANDER
        if self.alive[killer] and self.hp[killer] > 0:
            self.size[killer] = np.sqrt(self.size[killer] ** 2 + 0.5 * self.size[victim] ** 2)
            self.hunger[killer] = 0.0
            self.hp[killer] = min(self.hp_max[killer], self.hp[killer] + 0.5)
            self.kills[killer] += 1
            self.events.append((self.t, f"#{killer} съел #{victim}"))
        else:
            self.alive[killer] = False
            self.events.append((self.t, f"#{killer} и #{victim} убили друг друга"))

    def teams_alive(self) -> set:
        return {int(t) for t in self.team[self.alive]}


# ------------------------------------------------------------------ бусты на поле
BOOST_KINDS = ("shawarma", "energy", "protein")
BOOST_NAMES = {"shawarma": ("ШАУРМА", "+здоровье"), "energy": ("ЭНЕРГЕТИК", "злость на максимум"),
               "protein": ("ПРОТЕИН", "+размер")}
BOOST_COL = {"shawarma": "#e8b25a", "energy": "#39c6ff", "protein": "#ff5ad1"}
BOOST_FIRST = 70                                   # первый буст — через ≈2,8 с симуляции
BOOST_EVERY = {"duel": 90, "boss": 120, "team": 110, "royale": 140}
BOOST_MAX = 4

# ------------------------------------------------------------------ симуляция
BOSS_K = 2.15          # во сколько раз босс крупнее мелких
DUEL_DMG = 0.4         # в дуэли урон слабее: больше обменов ударами, бой не кончается за секунду
BOSS_HP = 2.0          # запас здоровья босса (у остальных 1): толпа наваливается разом


def fmt() -> str:
    return EP.get("format") or "royale"


def team_array() -> np.ndarray:
    return np.array([s["team"] if s.get("team") is not None else -1 for s in EP["slots"]], dtype=int)


def _spread(rng, n, r_max=0.82, gap=0.33, region=None):
    pts, tries = [], 0
    while len(pts) < n:
        tries += 1
        if tries > 5000:
            pts, tries, gap = [], 0, gap * 0.9
        r = r_max * np.sqrt(rng.random())
        a = 2 * np.pi * rng.random()
        p = np.array([r * np.cos(a), r * np.sin(a)])
        if region is not None and not region(p):
            continue
        if all(np.linalg.norm(p - q) > gap for q in pts):
            pts.append(p)
    return pts


def make_jar(seed):
    f = fmt()
    team = team_array()
    j = PhysJar(N, seed, team if (team >= 0).any() else None)
    rng = np.random.default_rng(seed + 77)
    if f == "duel":                            # друг напротив друга
        a = 2 * np.pi * rng.random()
        r = rng.uniform(0.38, 0.5)
        j.pos = np.array([[r * np.cos(a), r * np.sin(a)], [-r * np.cos(a), -r * np.sin(a)]])
        j.head = np.array([a + np.pi, a]) + rng.uniform(-0.6, 0.6, 2)
        base = rng.uniform(0.045, 0.055)
        j.size[:] = base * rng.uniform(0.94, 1.06, N)
        j.hunger[:] = rng.uniform(0.38, 0.5, N)
        j.dmg = DUEL_DMG
    elif f == "boss":                          # босс в центре, толпа по кругу
        b = int(np.flatnonzero(team == 0)[0])
        small = [i for i in range(N) if i != b]
        ring = rng.uniform(0, 2 * np.pi)
        pos = np.zeros((N, 2))
        for k, i in enumerate(small):
            a = ring + 2 * np.pi * k / len(small) + rng.uniform(-0.15, 0.15)
            r = rng.uniform(0.62, 0.8)
            pos[i] = (r * np.cos(a), r * np.sin(a))
        pos[b] = rng.uniform(-0.08, 0.08, 2)
        j.pos = pos
        j.size[:] = rng.uniform(0.03, 0.04, N)
        j.size[b] = BOSS_K * float(np.mean(j.size[small])) * rng.uniform(0.95, 1.05)
        j.hp[b] = j.hp_max[b] = BOSS_HP
        j.hunger[:] = rng.uniform(0.2, 0.35, N)
    elif f == "team":                          # команды на своих половинах
        a = 2 * np.pi * rng.random()
        u = np.array([np.cos(a), np.sin(a)])
        pos = np.zeros((N, 2))
        for t in (0, 1):
            idx = np.flatnonzero(team == t)
            sgn = 1 if t == 0 else -1
            pts = _spread(rng, len(idx), 0.82, 0.25, region=lambda p, s=sgn: s * float(p @ u) > 0.22)
            for i, p in zip(idx, pts):
                pos[i] = p
        j.pos = pos
        j.size[:] = rng.uniform(0.036, 0.052, N)
        j.hunger[:] = rng.uniform(0.15, 0.3, N)
    else:
        j.pos = np.array(_spread(rng, N))
        j.hunger[:] = rng.uniform(0, 0.12, N)
        j.size[:] = rng.uniform(0.034, 0.058, N)
    return j


def finished(j) -> bool:
    if j.teamed:
        return len(j.teams_alive()) <= 1
    return j.alive.sum() <= 1


def simulate(seed, max_steps=6000):
    global N
    N = len(EP["slots"])                       # число пауков — по формату эпизода
    j = make_jar(seed)
    size0 = j.size.copy()
    keys = ("pos", "head", "size", "alive", "state", "hp", "phase", "hunger", "speed")
    snaps = {k: [] for k in keys}

    def snap():
        for k in keys:
            snaps[k].append(np.array(getattr(j, k), copy=True))

    snap()
    boosts_t = [[]]
    kills, strikes, step, final = [], [], 0, None
    tail = 120 if fmt() != "royale" else 300
    while step < max_steps:
        a0, k0, p0 = j.alive.copy(), j.kills.copy(), j.pos.copy()
        j.step()
        step += 1
        snap()
        boosts_t.append([(b["pos"], b["kind"], b["born"]) for b in j.boosts if b["taken"] is None])
        for (w, l, p) in j.strikes:
            strikes.append(dict(step=step, w=w, l=l, pos=np.array(p)))
        died = np.flatnonzero(a0 & ~j.alive)
        killers = np.flatnonzero(j.kills > k0)
        for v in died:
            if len(killers):
                kl = int(killers[np.argmin(np.linalg.norm(p0[killers] - p0[v], axis=1))])
            else:
                kl = -1
            kills.append(dict(step=step, killer=kl, victim=int(v), pos=p0[v].copy(),
                              alive_after=int(j.alive.sum())))
        if final is None and finished(j):
            final = step
        if final is not None and step >= final + tail:
            break
    need = FORMATS_MIN_KILLS.get(fmt(), 6)
    if final is None or not j.alive.any() or len(kills) < need or kills[-1]["killer"] < 0:
        return None
    if not j.teamed and j.alive.sum() != 1:
        return None
    S = {k: np.array(v) for k, v in snaps.items()}
    S["boosts"] = boosts_t
    S["boost_events"] = [e for e in j.boost_events if final is None or e[0] <= final]
    return S, kills, size0, strikes


FORMATS_MIN_KILLS = {"duel": 1, "boss": 3, "team": 4, "royale": 6}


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
    out["boosts"] = S["boosts"][i] if "boosts" in S else []
    return out


# ------------------------------------------------------------------ режиссёр
# Принцип: до финального вылета ролик ничем не выдаёт победителя. Всё, что видно в бою
# (подписи, цвета, слоу-мо, камера, VS), строится по правилам, одинаковым для любого паука,
# или по фактам, известным до боя. Победитель впервые выделяется в концовке.
#
# Раскладка ролика (короткий формат, 2026-11-01): бой с первого кадра — пауки уже в банке и бегут,
# поверх 2 секунды висит ставка (opening: «НА КОГО СТАВИШЬ?», имена через VS или ставки формата).
# Пустые отрезки идут быстро, слоу-мо — короткое. Концовка ≈ 5 с: имя победителя, «лайк, если угадал»,
# ники угадавших и карточка следующего боя с кнопкой подписки; последние кадры перетекают в первый
# (ролик закольцован: повтор в Shorts засчитывается и поднимает досмотр).
SPOT_SUB = {
    "big": ("самый крупный. главный фаворит", "самая крупная. главный фаворит"),
    "small": ("самый мелкий. шансов — ноль?", "самая мелкая. шансов — ноль?"),
    "fan": ("любимец зрителей · +{bonus}% подкормки", "любимица зрителей · +{bonus}% подкормки"),
    "wild": ("вернулся по голосам зрителей", "вернулась по голосам зрителей"),
    "crown": ("чемпион прошлого сезона", "чемпионка прошлого сезона"),
}
SPOT_OUT = lexicon.SPOT_OUT                    # подпись, если «запомненный» паук вылетел


def spotlight_reason(slots: list[dict], seed: int) -> str:
    """Кого представить в интро — решается по эпизоду, до боя и без знания исхода (старые выпуски)."""
    reasons = ["big", "small", "any"]
    if any(s.get("fan_bonus", 0) > 0.005 for s in slots):
        reasons.append("fan")
    if any(s.get("wildcard") for s in slots):
        reasons.append("wild")
    if any(s.get("crowned") for s in slots):
        reasons.append("crown")
    return pick(np.random.default_rng(int(seed) + 7), reasons)


def spotlight_index(slots: list[dict], size0, reason: str, seed: int) -> int:
    rng = np.random.default_rng(int(seed) + 8)
    if reason == "big":
        return int(np.argmax(size0))
    if reason == "small":
        return int(np.argmin(size0))
    if reason == "fan":
        return int(np.argmax([s.get("fan_bonus", 0) for s in slots]))
    for key, flag in (("wild", "wildcard"), ("crown", "crowned")):
        if reason == key:
            return int(pick(rng, [i for i, s in enumerate(slots) if s.get(flag)]))
    return int(rng.integers(0, len(slots)))


BLOOD = [(0.78, 0.02, 0.05), (0.55, 0.0, 0.03), (0.95, 0.12, 0.12)]   # gore: true в config/channel.yaml
FATAL_F = fatal_girl.SPAN     # сцена добивания на финальном вылете (2 с): крупный план, спортсменка, лапы отлетают
FATAL_LEG0, FATAL_LEG_DT = fatal_girl.HIT, 3      # первая лапа отлетает, когда снаряд долетел
FATAL_TEAR = FATAL_LEG0 + 8 * FATAL_LEG_DT + 3    # gore: брюшко отрывается после последней лапы
OPEN_T = 2.2            # ставка поверх банки, с
RULES_T = (2.3, 2.6)    # подсказка «правила банки»: начало, длительность
FREEZE_F = 14           # стоп-кадр на финальном вылете, кадров
REVEAL_O = 2.1          # имя победителя — после сцены добивания (2 с)
LIKE_O = (2.6, 3.3)     # плашка «лайк, если угадал»: появилась / паук нажал (с после вылета)
END_O = 3.8             # карточка «угадавшие + следующий бой + подписка»
END_PRESS = 1.15        # паук жмёт «подписаться» через столько секунд после карточки
LOOP_F = 12             # кадров перетекания в первый кадр
OUTRO_LEN = 6.9         # длина концовки после вылета, с (без перетекания; 2 с из них — добивание)
SPEED = {"tight": 1.25, "normal": 1.0, "loose": 0.8}


def winner_info(S, kills, slots) -> dict:
    """Кто победил и кто проходит дальше — по концу симуляции (известно только режиссёру)."""
    team = np.array([s["team"] if s.get("team") is not None else -1 for s in slots], dtype=int)
    alive = [int(i) for i in np.flatnonzero(S["alive"][-1])]
    f = fmt()
    kills_by = {}
    for k in kills:
        if k["killer"] >= 0:
            kills_by[k["killer"]] = kills_by.get(k["killer"], 0) + 1
    teams_alive = {int(team[i]) for i in alive}
    if f in ("team", "boss"):
        wt = min(teams_alive) if teams_alive else 0
        if f == "boss" and wt == 1:                       # толпа победила: дальше тот, кто добил босса
            b = int(np.flatnonzero(team == 0)[0])
            q = next((k["killer"] for k in kills if k["victim"] == b and k["killer"] >= 0), alive[0])
        else:
            mates = [i for i in range(len(slots)) if team[i] == wt]
            q = max(mates, key=lambda i: (kills_by.get(i, 0), i in alive, float(S["size"][-1][i])))
        return {"champ": int(q), "alive": alive, "teams_alive": teams_alive, "win_team": wt, "kills_by": kills_by}
    return {"champ": alive[0], "alive": alive, "teams_alive": teams_alive, "win_team": None, "kills_by": kills_by}


def build_timeline(S, kills, size0, strikes, cap_seed=0, speed_k=1.0):
    P_ = EP["params"]
    f = fmt()
    rich = P_.get("comic", "normal") == "rich"
    slots = EP["slots"]
    n = len(slots)
    team = np.array([s["team"] if s.get("team") is not None else -1 for s in slots], dtype=int)
    W = winner_info(S, kills, slots)
    champ = W["champ"]
    boss = kills[-1]["victim"]                         # последний выбывший (у дуэли — проигравший)
    names = {i: slots[i]["name"] for i in range(n)}
    acc = {i: slots[i]["acc"] for i in range(n)}
    fem = {i: slots[i].get("g") == "f" for i in range(n)}
    rank = int(np.flatnonzero(np.argsort(size0) == champ)[0])
    boss_i = int(np.flatnonzero(team == 0)[0]) if f == "boss" else -1
    tnames = EP.get("team_names") or [{"nom": "Красные", "gen": "Красных"}, {"nom": "Синие", "gen": "Синих"}]
    length = P_.get("length", "normal")
    mult = SPEED.get(length, 1.0) * speed_k

    rng = np.random.default_rng(5)
    rc = np.random.default_rng(cap_seed + 991)
    th = TH()
    TX = th["text"]

    def gx(i, m, f_):
        return f_ if fem[i] else m

    def verb(i):
        return pick(rc, th["verbs"])[1 if fem[i] else 0]

    def gpick(key, i, **kw):
        """Подпись с родом: варианты в TX[key] — пары (м, ж) с {N} — имя капсом."""
        return pick(rc, TX[key])[1 if fem[i] else 0].format(N=names[i].upper(), **kw)

    used_peak = set()                        # матное слово звучит в ролике один раз

    def peak_ok():
        return fi / FPS >= lexicon.PEAK_MIN_T

    def peak_pick(pool):
        w = pick(rc, lexicon.fresh(pool, used_peak))
        used_peak.add(lexicon.peak_root(w))
        return w

    def peaky(key, chance):
        """Момент особого напряжения: с вероятностью chance — мат со звёздочками (TX[key + '_peak'])."""
        if rc.random() < chance and peak_ok():
            return peak_pick(TX[key + "_peak"])
        return pick(rc, TX[key])

    # стороны VS-плашки — монеткой, цвета нейтральные: по плашке исход не угадать
    vs_pair = (champ, boss) if rc.random() < 0.5 else (boss, champ)
    duel_step = kills[-2]["step"] if len(kills) >= 2 else 0
    duel_sizes = (float(S["size"][duel_step][champ]), float(S["size"][duel_step][boss]))
    kind = episode_kind()
    final_ep = kind == "final"
    D = dict(frames=[], ev=[], caps=[], feed=[], shocks=[], flashes=[], counter=[],
             fatal=[], shrink={}, comic=[], action=[], names=names, champ=champ, boss=boss,
             rank=rank, rules=None, bracket=None, bk=EP.get("bracket"),
             loc=EP.get("location", "pickles"), spot=-1, spot_reason=None, spot_sub="",
             vs_pair=vs_pair, duel_sizes=duel_sizes, theme=EP.get("theme"),
             crown_drop=None, confetti=[], fireworks=[], like_cta=None, sub_cta=None, cta_t=0.0,
             goal=cta.goal(EP.get("subs"), EP.get("subs_goal") or cta.SUBS_GOAL),
             fmt=f, team=team, team_names=tnames, boss_i=boss_i, win=W, calls=[], end=None, pickups=[],
             fatality=None, manga=None, invert=[],
             opening=None, loop=LOOP_F, target_len=EP.get("target_len"))
    D.update(kind=kind, pre_t=0.0, opener=None)
    fi = 0

    def ev(kind_, at=None, **kw):
        D["ev"].append(((fi if at is None else at) / FPS, kind_, kw))

    def call(kind_, at=None, **kw):                   # события для комментатора (src/jokes.py)
        D["calls"].append(((fi if at is None else at) / FPS, kind_, kw))

    def cap(text, sub="", color="white", dur=1.6, big=False, at=None, sfx=True):
        f0 = fi if at is None else at
        D["caps"].append(dict(f=f0, text=text, sub=sub, color=color,
                              dur=int(dur * FPS), big=big))
        if sfx:
            ev("pop", at=f0)

    last_comic = [-999]

    def comic(word, pos, big=False, force=False):
        gap = 9 if rich else 15
        if not force and fi - last_comic[0] < gap:
            return
        last_comic[0] = fi
        D["comic"].append(dict(f=fi, word=word, pos=np.array(pos, float), big=big,
                               rot=float(rc.uniform(-14, 14)),
                               jit=rc.uniform(0.85, 1.15, 8)))
        ev("comic", big=big)

    cam = HOME.copy()
    logz = np.log(1.0)
    if f == "duel":                                    # двое — сразу крупнее
        cam = (S["pos"][0][0] + S["pos"][0][1]) / 2 + np.array([0.0, 0.08])
        logz = np.log(1.55)
    st = dict(shake=0.0, punch=0.0, slow=0.0, letter=0.0)
    P = dict(p=np.zeros((0, 2)), v=np.zeros((0, 2)), life=np.zeros(0), life0=np.zeros(0),
             r=np.zeros(0), c=np.zeros((0, 3)))
    stains = dict(p=np.zeros((0, 2)), r=np.zeros(0), c=np.zeros((0, 3)))

    def spawn(pos, k, power, color, fluid=None):
        """Брызги в цвет паука (или «соус» приёма) + золотые искры. Без крови."""
        ang = rng.uniform(0, 2 * np.pi, k)
        spd = rng.uniform(0.25, 1.4, k) * power
        v = np.c_[np.cos(ang), np.sin(ang)] * spd[:, None]
        base = np.array(matplotlib.colors.to_rgb(color))
        pal = np.array(fluid if fluid is not None else
                       [np.clip(base * 1.35, 0, 1), base * 0.75, np.clip(base * 1.1 + 0.1, 0, 1)])
        cols = pal[rng.integers(0, 3, k)]
        sparks = rng.random(k) < 0.2
        cols[sparks] = matplotlib.colors.to_rgb(GOLD)
        life0 = rng.uniform(0.25, 0.8, k)
        P["p"] = np.vstack([P["p"], np.repeat(pos[None], k, 0)])
        P["v"] = np.vstack([P["v"], v])
        P["life"] = np.r_[P["life"], life0]
        P["life0"] = np.r_[P["life0"], life0]
        P["r"] = np.r_[P["r"], rng.uniform(0.0022, 0.0065, k) * (1 + 0.25 * power)]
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
            stains["c"] = np.vstack([stains["c"], P["c"][dead] * 0.85])
            for k_ in P:
                P[k_] = P[k_][~dead]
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

    # ---------------- ПЕРВАЯ СЕКУНДА: ставка поверх уже идущего боя ----------------
    opening = P_.get("opening", "bet")
    big_t, small_t = EP.get("stakes") or ("ВЫЖИВЕТ ОДИН", "")
    sides = EP.get("sides") or ("", "")
    if opening == "versus" and not sides[0]:
        opening = "bet"                                 # у битвы двенадцати сторон нет
    hook_txt = TX["hooks"].get("bet", "НА КОГО\nСТАВИШЬ?")
    D["opening"] = dict(f0=0, f1=int(OPEN_T * FPS), kind=opening, sides=sides, big=big_t, small=small_t,
                        hook=hook_txt, final=final_ep, premiere=kind == "premiere",
                        season=EP.get("season"), theme_name=th.get("name") or "")
    ev("jingle", at=0)
    ev("slam", at=1)
    ev("whoosh_out", at=int(OPEN_T * FPS) - 8)
    call("start", at=int(0.15 * FPS))
    D["rules"] = (int(RULES_T[0] * FPS), int((RULES_T[0] + RULES_T[1]) * FPS))
    if f == "royale":
        D["counter"].append((0, n))

    # ---------------- БОЙ ----------------
    key, so_far = [], {}
    for i, k in enumerate(kills):
        kl = k["killer"]
        so_far[kl] = so_far.get(kl, 0) + 1
        if f == "royale":
            kk = i == 0 or k["alive_after"] <= 3 or (kl >= 0 and so_far[kl] >= 2)
        elif f == "duel":
            kk = True
        else:
            vt = team[k["victim"]]
            left_v = int(sum(1 for j_ in range(n) if team[j_] == vt and S["alive"][k["step"]][j_]))
            kk = i == 0 or left_v <= 1 or k["victim"] == boss_i or (kl >= 0 and so_far[kl] >= 3)
        key.append(kk)
    final_step = kills[-1]["step"]
    windows = []
    for k, kk in zip(kills, key):
        if kk:
            last = k["step"] == final_step
            windows.append((k["step"] - (12 if last else 6), k["step"] + (5 if last else 4), last, k))
    triggered = [False] * len(kills)
    first_step = kills[0]["step"]
    champ_kills = boss_kills = 0
    run_kills = {}
    hot = []
    chaos_done = False
    vs_start = vs_end = None
    vs_wait_step = None
    close_said = contact_said = boss_low_said = False
    freeze = 0
    outro_start = None
    s, speed = 0.0, 1.0 * mult
    in_window_prev = False
    T = len(S["pos"])
    sp_i = 0
    boost_ev = list(S.get("boost_events") or [])
    bi = 0

    def pair_dist(i_step):
        A = np.flatnonzero(S["alive"][i_step])
        if len(A) < 2:
            return 9.0, A
        p = S["pos"][i_step][A]
        d = np.linalg.norm(p[:, None] - p[None], axis=2)
        if f in ("team", "boss"):
            tA = team[A]
            d[tA[:, None] == tA[None, :]] = 9
        np.fill_diagonal(d, 9)
        return float(d.min()), A

    def team_left(i_step, t):
        return int(sum(1 for j_ in range(n) if team[j_] == t and S["alive"][i_step][j_]))

    while True:
        i = min(int(s), T - 2)
        win = None
        for w in windows:
            if w[0] <= s <= w[1]:
                win = w
                break
        dmin, A = pair_dist(i)
        n_alive = len(A)
        action = (S["state"][i][A] == sim.FIGHT).any() or dmin < 0.3

        if outro_start is not None:
            tgt = 0.25
        elif vs_start is not None and fi < vs_end:
            tgt = 0.12
        elif win is not None:
            tgt = 0.16 if win[2] else 0.35
        elif f == "duel":
            tgt = (0.9 if action else 2.6 if dmin > 0.5 else 1.6) * mult
        elif n_alive == 2:                                   # двое далеко друг от друга — быстро
            tgt = (4.2 if dmin > 0.8 else 2.0 if dmin > 0.45 else 0.9) * mult
        elif s < first_step:
            tgt = (1.6 if action else 4.0) * mult
        else:
            tgt = (1.0 if action else 2.8) * mult
        if fi < int(0.6 * FPS) and outro_start is None:      # первая секунда — бег, но без мельтешения
            tgt = min(tgt, 1.6 * mult)
        speed += (tgt - speed) * 0.25
        if freeze > 0:
            freeze -= 1
            spd = 0.0
        else:
            spd = speed

        if win is not None and not in_window_prev and not win[2]:
            ev("slowin")
        in_window_prev = win is not None

        s_new = min(s + spd, T - 2.0)

        while sp_i < len(strikes) and strikes[sp_i]["step"] <= s_new:
            sk_ = strikes[sp_i]
            sp_i += 1
            if sk_["step"] <= s or outro_start is not None:
                continue
            visible = spd <= 1.3 or rc.random() < (0.5 if rich else 0.3)
            if visible:
                comic(pick(rc, th["hit_words"]), sk_["pos"])
                if D.get("manga") and D["manga"][1] is None and fi - (D["invert"][-1] if D["invert"] else -99) > 12:
                    D["invert"].append(fi)                  # манга: удар — вспышка негативом

        while bi < len(boost_ev) and boost_ev[bi][0] <= s_new and outro_start is None:
            b_step, b_who, b_kind, b_pos = boost_ev[bi]
            bi += 1
            nm_, sub_ = BOOST_NAMES[b_kind]
            D["feed"].append((fi, f"{names[b_who]} {gx(b_who, 'схватил', 'схватила')} {nm_.lower()}!", False, -1))
            D["pickups"].append(dict(f=fi, who=b_who, kind=b_kind, pos=np.array(b_pos)))
            ev("boost")
            call("boost", who=b_who, kind=b_kind)
        if f == "duel" and not contact_said and outro_start is None and (S["state"][i] == sim.FIGHT).any():
            contact_said = True
            cap(pick(rc, ["СХЛЕСТНУЛИСЬ!", "ПОНЕСЛАСЬ!", "ЛОБ В ЛОБ!", "ЗАРУБА!"]), color=RED, dur=1.0)
            call("contact")
        if (f == "duel" and not close_said and outro_start is None
                and min(float(S["hp"][i][0]), float(S["hp"][i][1])) < 0.35):
            close_said = True
            cap(peaky("close", lexicon.PEAK_P["close"]), color=RED, dur=1.2)
            call("close")
            ev("meme", sound="boom")
        if f == "boss" and not boss_low_said and outro_start is None and S["alive"][i][boss_i] \
                and float(S["hp"][i][boss_i]) < 0.6:
            boss_low_said = True
            cap("БОСС ШАТАЕТСЯ!", "толпа, жми!", color=RED, dur=1.3)
            call("boss_low", who=boss_i)
            ev("meme", sound="error")

        for idx, k in enumerate(kills):
            if triggered[idx] or k["step"] > s_new:
                continue
            triggered[idx] = True
            big, last = key[idx], k["step"] == final_step
            kl, vc = k["killer"], k["victim"]
            vpos = S["pos"][k["step"]][vc]
            fin = slots[kl]["finisher"] if (big and kl >= 0) else None
            D["shocks"].append((fi, vpos.copy(), 2 if last else 1 if big else 0))
            gore = bool(EP.get("gore"))
            spawn(vpos, int((130 if last else 70 if big else 32) * (1.6 if gore else 1.0)),
                  2.2 if last else 1.5 if big else 1.0, slots[vc].get("color", "#8b5a2b"),
                  BLOOD if gore else (th["finishers"][fin][2] if fin else None))
            D["flashes"].append((fi, "white" if big else GOLD, 0.95 if last else 0.5 if big else 0.22))
            st["shake"] += 0.05 if last else 0.028 if big else 0.012
            st["punch"] += 0.2 if last else 0.1 if big else 0.04
            word = pick(rc, th["kill_words"])
            if peak_ok() and (last or (big and k["alive_after"] <= 3
                                       and rc.random() < lexicon.PEAK_P["late_kill"])):
                word = peak_pick(th["peak_kill_words"])
            comic(word, vpos, big=big, force=big)
            if big:
                D["action"].append((fi, vpos.copy(), 2 if last else 1))
            if fin:
                D["fatal"].append((fi, fin, vpos.copy(), kl, vc))
                ev("finisher", finisher=fin)
                if fin == "pancake":
                    D["shocks"].append((fi + 4, vpos.copy(), 2))
                    st["shake"] += 0.03
                if fin == "smoothie":
                    D["shrink"][vc] = fi
            if f == "royale":
                D["counter"].append((fi, k["alive_after"]))
            if kl >= 0:
                D["feed"].append((fi, f"{names[kl]} {verb(kl)} {acc[vc]}", False, kl))
                run_kills[kl] = run_kills.get(kl, 0) + 1
            ev("hit", big=big, final=last)
            if kl == champ:
                champ_kills += 1
            if kl == boss:
                boss_kills += 1
            alive_now = np.flatnonzero(S["alive"][k["step"]])
            if last:
                freeze = FATAL_F
                outro_start = fi
                D["freeze"] = (fi / FPS, (fi + 6) / FPS)
                call("final_kill", at=fi)
                ev("meme", sound="scratch")                  # стоп-кадр под скретч пластинки
                fin_lab = th["finishers"][slots[kl]["finisher"]][0] if kl >= 0 else ""
                if D.get("manga") and D["manga"][1] is None:
                    D["manga"][1] = fi + FATAL_F
                D["fatality"] = dict(f0=fi, f1=fi + FATAL_F, victim=vc, killer=kl, pos=vpos.copy(),
                                     head=float(S["head"][k["step"]][vc]), size=float(S["size"][k["step"]][vc]),
                                     phase=float(S["phase"][k["step"]][vc]), label=fin_lab,
                                     color=slots[vc].get("color", "#8b5a2b"), gore=bool(EP.get("gore")),
                                     fluid=th["finishers"][slots[kl]["finisher"]][2] if kl >= 0 else None,
                                     girl=fatal_girl.look_for(slots[kl]["id"], slots[kl].get("color", "#8b5a2b"),
                                                              slots[kl].get("sport")) if kl >= 0 else None)
                if kl >= 0:
                    ev("whoosh_in", at=fi + 1)                       # въезжает плашка со спортсменкой
                    ev("whoosh_out", at=fi + fatal_girl.LAUNCH)      # удар — снаряд летит в жертву
                ev("meme", at=fi + FATAL_LEG0, sound="boom")
                for leg in range(8):
                    ev("leg_pop", at=fi + FATAL_LEG0 + FATAL_LEG_DT * leg, gore=bool(EP.get("gore")))
                if EP.get("gore"):
                    ev("tear", at=fi + FATAL_TEAR)
                continue
            if idx == 0:
                cap(pick(rc, TX["first_kill"]),
                    f"{names[kl]} {verb(kl)} {acc[vc]}" if kl >= 0 else "столкнулись лбами", color=RED, dur=1.4)
                call("first_kill", who=kl, victim=vc)
                ev("meme", at=fi + 3, sound="boom")
            elif f == "boss" and kl == boss_i and run_kills[kl] >= 3 and run_kills[kl] % 3 == 0:
                cap(f"БОСС ЕСТ УЖЕ {run_kills[kl]}-ГО", "толпа тает", color=RED, dur=1.3)
                call("multi", who=kl, k=run_kills[kl])
                ev("meme", sound="airhorn")
            elif f in ("team", "boss") and team_left(k["step"], team[vc]) == 1:
                t_ = int(team[vc])
                last_i = next(j_ for j_ in alive_now if team[j_] == t_)
                if f == "boss":
                    cap("ОСТАЛСЯ ОДИН МЕЛКИЙ", f"{names[last_i].upper()} ПРОТИВ БОССА", color=RED, dur=1.4)
                else:
                    cap(f"У {tnames[t_]['gen'].upper()} ОСТАЛСЯ ОДИН", names[last_i].upper(), color=RED, dur=1.4)
                call("last_one", who=last_i)
                vs_wait_step = k["step"] + 8 if team_left(k["step"], 1 - t_) == 1 else vs_wait_step
            elif kl >= 0 and run_kills[kl] == 2 and kl not in hot and len(hot) < 2 and f != "duel":
                hot.append(kl)
                if len(hot) == 1:
                    cap(gpick("hot_title", kl), pick(rc, TX["hot_sub"]), dur=1.3)
                else:
                    cap(gpick("hot2_title", kl), pick(rc, TX["hot2_sub"]), dur=1.3)
                call("multi", who=kl, k=2)
                ev("meme", sound="airhorn")
            elif f == "royale" and k["alive_after"] == 3:
                three = [names[int(a)] for a in rc.permutation(alive_now)]
                cap(pick(rc, TX["three"]), f"{three[0]}, {three[1]} и {three[2]}", color=RED, dur=1.6)
                call("three_left")
            elif f == "royale" and k["alive_after"] == 2:
                if final_ep:
                    cap(TX["crown_fight"], color=RED, dur=1.2, big=True)
                    D["manga"] = [fi, None]                 # финал сезона: двое — манга-режим до добивания
                    ev("meme", sound="boom")
                else:
                    cap(peaky("two_left", lexicon.PEAK_P["two_left"]), color=RED, dur=1.0, big=True)
                vs_wait_step = k["step"] + 8
                call("two_left")
            elif kl >= 0 and fin:
                call("finisher", who=kl)
            if (f == "royale" and not chaos_done and idx >= 3 and k["alive_after"] > 3
                    and k["step"] - first_step < 100
                    and (idx + 1 >= len(kills) or kills[idx + 1]["step"] - k["step"] > 50)):
                chaos_done = True
                nd = n - k["alive_after"]
                sec = max(1, round((k["step"] - first_step) * sim.DT))
                cap(f"МИНУС {nd}", f"за {sec} {plural(sec, 'секунду', 'секунды', 'секунд')}. "
                    + pick(rc, TX["chaos_sub"]), color=RED, dur=1.6, at=fi + 20)
            if f in ("team", "boss") and outro_start is None:
                D["counter"].append((fi, (team_left(k["step"], 0), team_left(k["step"], 1))))

        if (vs_wait_step is not None and vs_start is None and s_new >= vs_wait_step
                and outro_start is None and n_alive == 2):
            vs_start, vs_end = fi, fi + int(1.3 * FPS)
            ev("vs")
        if vs_start is not None and fi == vs_end and outro_start is None:
            cap(peaky("vs", lexicon.PEAK_P["vs"]), dur=1.1)
        if (f == "royale" and vs_start is not None and fi > vs_end and not close_said and n_alive == 2
                and dmin < 0.42 and outro_start is None):
            close_said = True
            cap(peaky("close", lexicon.PEAK_P["close"]), color=RED, dur=1.1)
            call("close")

        step_particles(spd * sim.DT)
        s = s_new

        slow_tgt = 1.0 if (win is not None or freeze > 0
                           or (vs_start is not None and vs_start <= fi < vs_end)) else 0.0
        st["slow"] += (slow_tgt - st["slow"]) * 0.2
        st["letter"] += (max(slow_tgt, 0.0) - st["letter"]) * 0.15

        I = interp(S, s)
        end_on = outro_start is not None and fi - outro_start >= int(END_O * FPS)
        if end_on:                                         # к перетеканию в первый кадр — общий план
            move_cam(HOME, 1.0, 0.1, 0.1)
        elif outro_start is not None and fi - outro_start < FATAL_F:      # добивание: крупно на жертву
            move_cam(D["fatality"]["pos"] - np.array([0, 0.035]), 3.4, 0.22, 0.16)    # жертва выше плашки
        elif outro_start is not None:
            move_cam(I["pos"][champ] + np.array([0, 0.04]), 2.7, 0.08, 0.06)
        elif win is not None:
            k = win[3]
            mid = (I["pos"][max(k["killer"], 0)] + I["pos"][k["victim"]]) / 2
            move_cam(mid + np.array([0, 0.03]), 3.0 if win[2] else 2.3, 0.14, 0.12)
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
        record(s, np.ones((n, 2)), "sim", extra)
        fi += 1

        if outro_start is not None:
            o = fi - outro_start
            if o == int(REVEAL_O * FPS):
                head, sub = names[champ].upper(), EP.get("champ_sub", "ЧЕМПИОН БАНКИ")
                if f == "team":
                    head, sub = f"ПОБЕДА: {tnames[W['win_team']]['nom'].upper()}", \
                        f"{names[champ]} — {gx(champ, 'лучший', 'лучшая')} в команде. в финал!"
                elif f == "boss" and W["win_team"] == 0:
                    head, sub = f"БОСС {names[champ].upper()} ВЫСТОЯЛ", "один против десятерых. в финал!"
                elif f == "boss":
                    head, sub = "ТОЛПА ПОБЕДИЛА!", f"{names[champ]} {gx(champ, 'добил', 'добила')} босса. в финал!"
                elif final_ep and TX.get("champ_final"):
                    sub = TX["champ_final"][1 if fem[champ] else 0]
                cap(head, sub, color=GOLD, dur=2.0, big=True, sfx=False)
                ev("reveal")
                call("winner", who=champ, team=W["win_team"])
                if final_ep:                      # церемония: корона на голову, фанфары, конфетти
                    ev("fanfare", big=True)
                    ev("crowd", dur=4.0, big=True)
                    D["crown_drop"] = fi
                    D["confetti"].append((fi, 77))
                    for k_, (dt_, xy, colr) in enumerate(((0.3, (0.2, 0.7), GOLD), (0.8, (0.8, 0.74), RED),
                                                          (1.4, (0.5, 0.86), "#ff9a3d"))):
                        f_fw = fi + int(dt_ * FPS)
                        D["fireworks"].append((f_fw, xy, colr, cap_seed + k_))
                        ev("firework", at=f_fw)
                else:
                    ev("jingle")
                    ev("meme", at=fi + 4, sound="airhorn")       # победа — под эйрхорн
            if o == int(LIKE_O[0] * FPS):           # «лайк, если угадал»: паук спускается и жмёт лайк
                press = fi + int((LIKE_O[1] - LIKE_O[0]) * FPS)
                D["like_cta"] = dict(f0=fi, press=press, f1=outro_start + int(END_O * FPS),
                                     lines=cta.like_lines(kind, names[champ], fem[champ], EP.get("season")))
                ev("whoosh_in", at=press - 14)
                ev("cta_like", at=press)
            if final_ep and D["crown_drop"] is not None and fi == D["crown_drop"] + CROWN_LAND:
                D["shocks"].append((fi, interp(S, s)["pos"][champ].copy(), 1))
                ev("crown_land")
            if o == int(END_O * FPS):               # угадавшие + следующий бой + подписка
                key_ = outcome_key(W)
                nicks = (EP.get("guesses") or {}).get(key_, [])
                card = EP.get("next_card") or {}
                D["end"] = dict(f0=fi, press=fi + int(END_PRESS * FPS), guess=formats.guess_line(nicks),
                                n_guess=len(nicks), card=card,
                                sub=cta.sub_lines(P_.get("sub_cta", "spider"), D["bk"]["stage"] if D["bk"] else 1,
                                                  EP.get("season")))
                D["sub_cta"] = D["end"]
                ev("whoosh_in")
                ev("tick", at=fi + 4)
                ev("whoosh_in", at=D["end"]["press"] - 14)
                ev("cta_sub", at=D["end"]["press"])
                call("next", at=fi + 6)
            if o >= int((OUTRO_LEN + (0.5 if final_ep else 0.0)) * FPS) + LOOP_F:
                break

    D["total"] = len(D["frames"])
    D["final_t"] = outro_start / FPS
    D["intro_t"] = 0.0
    D["champ_kills"] = champ_kills
    D["boss_kills"] = boss_kills
    D["growth"] = float(S["size"][-1][champ] / size0[champ])
    D["fight_t"] = D["final_t"]
    return D


def outcome_key(W: dict) -> str:
    """Ключ исхода для угадываний (как в formats.outcome_key)."""
    slots = EP["slots"]
    f = fmt()
    if f == "boss":
        return "boss" if W["teams_alive"] == {0} else "crowd"
    if f == "team":
        return str(W["win_team"])
    return slots[W["champ"]]["id"]


# ------------------------------------------------------------------ выбор сида
def target_rank(base_seed: int, n: int = 12) -> int:
    """Каким по размеру на старте должен оказаться победитель: случайно и равновероятно
    для каждого эпизода. Иначе режиссёр раз за разом выбирал бы, например, мелкого —
    и зрители научились бы угадывать победителя по размеру."""
    return int(np.random.default_rng(int(base_seed) + 4242).integers(0, n))


def target_side(base_seed: int) -> int:
    """Дуэль, босс, стенка: какая сторона должна победить — монеткой на эпизод (0/1)."""
    return int(np.random.default_rng(int(base_seed) + 4343).integers(0, 2))


def drama_score(D, target: int | None = None) -> float:
    total = D["total"] / FPS
    tlen = D.get("target_len") or 32.0
    f = D.get("fmt", "royale")
    score = -0.5 * abs(total - tlen)                 # длина — главное: короткий ролик досматривают
    if f == "royale":
        fit = 1 - abs(D["rank"] - (D["rank"] if target is None else target)) / max(N - 1, 1)
        score += 3.0 * fit + 0.35 * min(D["champ_kills"], 4) + 0.35 * min(D["boss_kills"], 4)
        a, b = D["duel_sizes"]
        gap = abs(a - b) / max(a, b)
        score += 0.8 * (1 - min(gap / 0.3, 1.0))
    else:
        W = D["win"]
        side = (0 if W["champ"] == 0 else 1) if f == "duel" else W["win_team"]
        if target is not None:
            score += 3.0 if side == target else 0.0
        if f == "duel":
            score += 1.5 * min(1.0, D.get("duel_hits", 0) / 6)
        elif f == "team":
            score += 0.6 * (1.0 if len(W["alive"]) <= 2 else 0.0)      # концовка на волоске
        elif f == "boss":
            score += 0.15 * min(len(D["feed"]), 8)
    score += 0.4 * len(D["fatal"]) + 0.05 * min(len(D["comic"]), 20)
    return score


def direct(base_seed: int, candidates: int = 8, log=print):
    best = None
    f = fmt()
    target = target_rank(base_seed, len(EP["slots"])) if f == "royale" else target_side(base_seed)
    tlen = EP.get("target_len") or 32.0
    log(f"  формат {f}, цель длины {tlen:.0f} с, цель исхода {target}")
    for k in range(candidates * 4):
        if best is not None and k >= candidates:
            break
        seed = base_seed + 101 * k
        res = simulate(seed)
        if res is None:
            continue
        S, kills, size0, strikes = res
        D = build_timeline(S, kills, size0, strikes, cap_seed=seed)
        # подогнать темп под цель длины (один пересчёт): бой быстрее/медленнее, концовка та же
        fight = D["final_t"]
        want = max(6.0, tlen - OUTRO_LEN - 0.5)
        if abs(fight - want) > 1.5:
            k_ = float(np.clip(fight / want, 0.45, 2.2))
            D = build_timeline(S, kills, size0, strikes, cap_seed=seed, speed_k=k_)
            D["speed_k"] = k_
        D["duel_hits"] = sum(1 for s_ in strikes if s_["step"] <= kills[-1]["step"])
        sc = drama_score(D, target)
        log(f"  сид {seed}: {D['total'] / FPS:.1f} с, бой {D['final_t']:.1f} с, победитель {D['champ']}, "
            f"вылетов {len(kills)}, score {sc:.2f}")
        if best is None or sc > best[0]:
            best = (sc, seed, S, kills, size0, D)
    if best is None:
        raise RuntimeError("ни один сид не дал развязки")
    return best


# ------------------------------------------------------------------ фоны локаций (кэшируются)
def radial(nx, ny, center, c_in, c_out, power=1.4, extent=(-1, 1, -1, 1), radius=1.0):
    x = np.linspace(extent[0], extent[1], nx)
    y = np.linspace(extent[2], extent[3], ny)
    X, Y = np.meshgrid(x, y)
    r = np.clip(np.hypot(X - center[0], Y - center[1]) / radius, 0, 1) ** power
    c_in = np.array(matplotlib.colors.to_rgb(c_in))
    c_out = np.array(matplotlib.colors.to_rgb(c_out))
    return c_in * (1 - r[..., None]) + c_out * r[..., None]


def _stamp(img, X, Y, cx, cy, rx, ry, col, alpha, ang=0.0):
    ca, sa = np.cos(ang), np.sin(ang)
    u = ((X - cx) * ca + (Y - cy) * sa) / rx
    v = (-(X - cx) * sa + (Y - cy) * ca) / ry
    m = np.clip(1.0 - (u * u + v * v), 0, 1)
    m = np.clip(m * 6, 0, 1) * alpha
    img[:] = img * (1 - m[..., None]) + np.array(col) * m[..., None]


def _tiles8(deco: str, L: dict, rng, g: int = 50) -> np.ndarray:
    """Пиксельный пол «уровня»: сетка g×g клеток (потом растягивается без сглаживания)."""
    c0 = np.array(matplotlib.colors.to_rgb(L["floor"][0]))
    c1 = np.array(matplotlib.colors.to_rgb(L["floor"][1]))
    I, J = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    R = np.hypot(I - g / 2 + 0.5, J - g / 2 + 0.5) / (g / 2)
    shade = np.clip(R, 0, 1)[..., None] ** 1.6
    img = c0 * (1 - shade) + c1 * shade
    img = np.round(img * 8) / 8                                        # ступенчатый градиент — «палитра»

    def put(i, j, col, a=1.0):
        if 0 <= i < g and 0 <= j < g:
            img[i, j] = img[i, j] * (1 - a) + np.array(col) * a

    if deco == "grass8":                         # трава: шахматка, цветочки и монетки
        img[(I + J) % 2 == 0] *= 0.92
        for _ in range(70):
            put(*rng.integers(0, g, 2), [(1, 1, 1), (1, 0.9, 0.2), (1, 0.35, 0.45)][rng.integers(0, 3)])
        for _ in range(9):
            i, j = rng.integers(4, g - 5, 2)
            for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
                put(i + di, j + dj, (1.0, 0.8, 0.2))
            put(i, j, (1, 1, 0.75))
    elif deco == "water8":                       # вода: волны полосами и пузыри-колечки
        for i in range(0, g, 4):
            for j in range(g):
                if (j + i // 4 * 3) % 8 < 3:
                    put(i, j, (0.75, 0.92, 1.0), 0.35)
        for _ in range(14):
            i, j = rng.integers(2, g - 3, 2)
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                put(i + di, j + dj, (0.85, 0.97, 1.0), 0.8)
    elif deco == "dungeon8":                     # подземелье: кирпичная кладка и трещины
        for i in range(g):
            for j in range(g):
                brick_row = i // 2
                if i % 2 == 0 or (j + (brick_row % 2) * 2) % 4 == 0:
                    img[i, j] *= 0.62                                   # швы
        for _ in range(40):
            put(*rng.integers(0, g, 2), (0.25, 0.22, 0.35), 0.8)
        for _ in range(5):                       # отсветы факелов
            ci, cj = rng.integers(6, g - 6, 2)
            m = np.clip(1 - np.hypot(I - ci, J - cj) / 6, 0, 1)
            img[:] = img * (1 - 0.35 * m[..., None]) + np.array([1.0, 0.7, 0.3]) * 0.35 * m[..., None]
    elif deco == "lava8":                        # лава: тёмный кирпич и светящиеся реки
        for i in range(g):
            for j in range(g):
                if i % 3 == 0 or (j + (i // 3 % 2) * 3) % 6 == 0:
                    img[i, j] *= 0.55
        for _ in range(4):
            i, j = rng.integers(0, g, 2)
            for _ in range(40):
                put(i, j, (1.0, 0.55, 0.1))
                put(i, j + 1, (1.0, 0.85, 0.25), 0.8)
                i += rng.integers(-1, 2)
                j += rng.integers(-1, 2)
                i, j = int(np.clip(i, 0, g - 1)), int(np.clip(j, 0, g - 1))
    elif deco == "boss8":                        # уровень босса: шахматный пол, неоновые кольца, звезда
        img[(I + J) % 2 == 0] *= 0.7
        for rr, col in ((0.92, (1.0, 0.24, 0.94)), (0.62, (0.16, 0.89, 1.0)), (0.35, (1.0, 0.8, 0.2))):
            ring = np.abs(R - rr) < 0.025
            img[ring] = img[ring] * 0.45 + np.array(col) * 0.55
        star = ["....Y....", "...YYY...", "YYYYYYYYY", ".YYYYYYY.", "..YYYYY..", ".YY...YY.", "YY.....YY"]
        for i, row in enumerate(star):
            for j, ch in enumerate(row):
                if ch == "Y":
                    put(g // 2 - 3 + i, g // 2 - 4 + j, (1.0, 0.85, 0.25))
    return np.clip(img, 0, 1)


def _stars8(bg: np.ndarray, rng) -> None:
    """Пиксельные звёзды на фоне вокруг банки."""
    h, w = bg.shape[:2]
    for _ in range(260):
        i, j = rng.integers(0, h), rng.integers(0, w)
        bg[i, j] = [(1, 1, 1), (0.6, 0.9, 1.0), (1.0, 0.7, 0.95)][rng.integers(0, 3)]


def _blend(floor, m, col):
    floor[:] = floor * (1 - m[..., None]) + np.array(col) * m[..., None]


def _star_mask(X, Y, cx, cy, r_out, r_in, rot=np.pi / 2):
    """Пятиконечная звезда: радиус границы меняется треугольником между вершинами и впадинами."""
    th = np.arctan2(Y - cy, X - cx) - rot
    q = np.abs(((th / (2 * np.pi / 5)) % 1.0) - 0.5) * 2         # 1 — на вершине, 0 — во впадине
    rb = r_in + (r_out - r_in) * q
    return np.hypot(X - cx, Y - cy) < rb


def _set_desert(floor, X, Y, rng):
    """Павильон вестерна: рябь песка, кактусы, перекати-поле и следы подков."""
    rip = 0.5 + 0.5 * np.sin(X * 38 + 3 * np.sin(Y * 5))
    _blend(floor, rip ** 6 * 0.18, (1.0, 0.92, 0.70))
    for _ in range(6):                                            # кактусы
        cx, cy = rng.uniform(-0.7, 0.7, 2)
        g, h = (0.22, 0.55, 0.25), rng.uniform(0.08, 0.12)
        _stamp(floor, X, Y, cx + 0.012, cy - 0.012, 0.03, h, (0.35, 0.20, 0.08), 0.35)
        _stamp(floor, X, Y, cx, cy, 0.028, h, g, 0.9)
        for s in (-1, 1):
            ax_, ay_ = cx + s * 0.045, cy + s * 0.02 + 0.02
            _stamp(floor, X, Y, ax_, ay_, 0.018, 0.045, g, 0.9)
            _stamp(floor, X, Y, cx + s * 0.025, ay_ - 0.035, 0.03, 0.014, g, 0.9)
        _stamp(floor, X, Y, cx - 0.008, cy + h * 0.3, 0.007, h * 0.55, (0.45, 0.78, 0.40), 0.6)
    for _ in range(7):                                            # перекати-поле
        cx, cy = rng.uniform(-0.8, 0.8, 2)
        R = np.hypot(X - cx, Y - cy)
        for rr in (0.045, 0.032, 0.02):
            m = np.clip(1 - np.abs(R - rr) / 0.004, 0, 1) * 0.6
            _blend(floor, m, (0.55, 0.35, 0.15))
    for k in range(9):                                            # следы подков по дуге
        a = -0.9 + k * 0.22
        cx, cy = 0.62 * np.cos(a) - 0.1, 0.62 * np.sin(a) * 0.9
        R = np.hypot(X - cx, Y - cy)
        m = (np.clip(1 - np.abs(R - 0.022) / 0.005, 0, 1) * (Y - cy > -0.012)) * 0.35
        _blend(floor, m, (0.45, 0.25, 0.08))
    for _ in range(90):
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        _stamp(floor, X, Y, cx, cy, 0.006, 0.005, (0.62, 0.42, 0.22), 0.6)


def _set_sea(floor, X, Y, rng):
    """Подводные съёмки: солнечные блики (каустика), песчаная рябь, морские звёзды и ракушки."""
    c1 = np.abs(np.sin(X * 17 + 2.2 * np.sin(Y * 11)) * np.sin(Y * 15 + 2.0 * np.sin(X * 9)))
    _blend(floor, np.clip((c1 - 0.72) * 3.0, 0, 1) * 0.45, (0.85, 1.0, 1.0))
    for _ in range(7):
        cx, cy = rng.uniform(-0.75, 0.75, 2)
        r, a0 = rng.uniform(0.05, 0.075), rng.uniform(0, 6.28)
        col = [(1.0, 0.50, 0.25), (1.0, 0.35, 0.45), (1.0, 0.75, 0.25)][rng.integers(0, 3)]
        for k in range(5):
            a = a0 + 2 * np.pi * k / 5
            _stamp(floor, X, Y, cx + 0.5 * r * np.cos(a), cy + 0.5 * r * np.sin(a), r * 0.55, r * 0.2, col, 0.95, a)
        _stamp(floor, X, Y, cx, cy, r * 0.25, r * 0.25, col, 1.0)
    for _ in range(10):                                           # ракушки
        cx, cy = rng.uniform(-0.85, 0.85, 2)
        a = rng.uniform(0, 3)
        _stamp(floor, X, Y, cx, cy, 0.03, 0.022, (0.98, 0.92, 0.85), 0.85, a)
        for k in (-1, 0, 1):
            _stamp(floor, X, Y, cx + 0.012 * k * np.cos(a), cy + 0.012 * k * np.sin(a), 0.004, 0.018,
                   (0.85, 0.70, 0.62), 0.7, a + 0.3 * k)
    for _ in range(40):
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        r = rng.uniform(0.006, 0.016)
        _stamp(floor, X, Y, cx, cy, r, r, (0.9, 1.0, 1.0), 0.3)


def _set_noir(floor, X, Y, rng):
    """Нуарный павильон: чёрно-белая плитка, полосы тени от жалюзи и пятно прожектора."""
    chk = ((np.floor((X + 1) * 7) + np.floor((Y + 1) * 7)) % 2 == 0)
    floor[chk] *= 0.66
    blinds = (np.sin((X * 0.7 + Y) * 34) > 0.25) & (X + Y > -0.9)
    floor[blinds] *= 0.55
    R = np.hypot(X + 0.15, Y - 0.2)
    _blend(floor, np.clip(1 - R / 0.75, 0, 1) ** 1.5 * 0.35, (1.0, 0.97, 0.88))
    for _ in range(60):                                           # пылинки в луче
        cx, cy = rng.uniform(-0.6, 0.5, 2)
        _stamp(floor, X, Y, cx, cy, 0.004, 0.004, (1, 1, 1), 0.5)


def _set_moon(floor, X, Y, rng):
    """Космическая декорация: кратеры, следы ботинок и звёздная пыль."""
    for _ in range(16):
        cx, cy = rng.uniform(-0.85, 0.85, 2)
        r = rng.uniform(0.04, 0.14)
        _stamp(floor, X, Y, cx + r * 0.12, cy - r * 0.12, r * 1.05, r * 1.05, (0.95, 0.96, 1.0), 0.35)
        _stamp(floor, X, Y, cx, cy, r, r, (0.42, 0.43, 0.55), 0.45)
        _stamp(floor, X, Y, cx - r * 0.15, cy + r * 0.15, r * 0.7, r * 0.7, (0.30, 0.31, 0.42), 0.35)
    for k in range(14):                                           # цепочка следов
        t = -0.75 + k * 0.11
        cx, cy = t, 0.25 * np.sin(t * 2.4) - 0.35 + (0.035 if k % 2 else -0.035)
        _stamp(floor, X, Y, cx, cy, 0.03, 0.017, (0.30, 0.31, 0.42), 0.55, 0.3 * np.cos(t * 2.4))
    for _ in range(120):
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        r = rng.uniform(0.003, 0.007)
        _stamp(floor, X, Y, cx, cy, r, r, (1.0, 1.0, 1.0), 0.7)


def _set_carpet(floor, X, Y, rng):
    """Красная дорожка финала: ворс, золотые кольца, звезда в центре и вспышки фотокамер."""
    floor *= (1 + 0.06 * np.sin(Y * 220))[..., None]
    R = np.hypot(X, Y)
    for rr in (0.62, 0.64, 0.9):
        _blend(floor, np.clip(1 - np.abs(R - rr) / 0.006, 0, 1) * 0.65, (1.0, 0.80, 0.35))
    star = _star_mask(X, Y, 0, 0, 0.3, 0.13)
    inner = _star_mask(X, Y, 0, 0, 0.25, 0.105)
    floor[star] = np.array([1.0, 0.78, 0.30])
    floor[inner] = floor[inner] * 0.3 + np.array([0.92, 0.12, 0.22]) * 0.7
    for _ in range(26):                                           # вспышки
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        if np.hypot(cx, cy) < 0.35:
            continue
        r = rng.uniform(0.012, 0.025)
        _stamp(floor, X, Y, cx, cy, r * 2.2, r * 0.25, (1, 1, 1), 0.7)
        _stamp(floor, X, Y, cx, cy, r * 0.25, r * 2.2, (1, 1, 1), 0.7)
        _stamp(floor, X, Y, cx, cy, r * 0.6, r * 0.6, (1, 1, 0.9), 0.9)
    for _ in range(200):
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        _stamp(floor, X, Y, cx, cy, 0.004, 0.004, (1.0, 0.86, 0.5), 0.7)


MOVIE_SETS = {"desert": _set_desert, "seaset": _set_sea, "noir": _set_noir, "moonset": _set_moon,
              "redcarpet": _set_carpet}


# --- «Аниме-сезон»: арены турнирной арки
def _set_rooftop(floor, X, Y, rng):
    """Школьная крыша на закате: бетонные плиты, тень сетчатого забора, тёплый свет, лужи и лепестки."""
    gx = np.abs(((X + 1) * 6) % 1 - 0.5) > 0.47
    gy = np.abs(((Y + 1) * 6) % 1 - 0.5) > 0.47
    floor[gx | gy] *= 0.78
    for _ in range(18):                                           # пятна на бетоне
        cx, cy = rng.uniform(-0.85, 0.85, 2)
        _stamp(floor, X, Y, cx, cy, rng.uniform(0.04, 0.1), rng.uniform(0.03, 0.06), (0.55, 0.52, 0.5), 0.18,
               rng.uniform(0, 3))
    fence = (np.abs(np.sin((X + Y) * 26)) < 0.12) | (np.abs(np.sin((X - Y) * 26)) < 0.12)
    shade = fence & (X - Y > 0.55)
    floor[shade] *= 0.62                                          # тень сетчатого забора в углу
    sun = np.clip(1 - np.hypot(X + 0.9, Y - 0.9) / 1.6, 0, 1) ** 1.3
    _blend(floor, sun * 0.35, (1.0, 0.62, 0.35))                  # закатный свет
    for _ in range(4):                                            # лужи с отражением неба
        cx, cy = rng.uniform(-0.6, 0.6, 2)
        _stamp(floor, X, Y, cx, cy, rng.uniform(0.07, 0.12), rng.uniform(0.04, 0.07), (0.62, 0.55, 0.78), 0.45,
               rng.uniform(0, 3))
    for _ in range(26):
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        _stamp(floor, X, Y, cx, cy, 0.014, 0.0065, (1.0, 0.72, 0.84), 0.9, rng.uniform(0, 6.28))


def _set_koi(floor, X, Y, rng):
    """Пруд с карпами: блики на воде, круги ряби, кувшинки и карпы кои (бело-оранжевые)."""
    c1 = np.abs(np.sin(X * 14 + 2.0 * np.sin(Y * 9)) * np.sin(Y * 13 + 1.8 * np.sin(X * 8)))
    _blend(floor, np.clip((c1 - 0.75) * 3.0, 0, 1) * 0.35, (0.8, 1.0, 0.95))
    for _ in range(6):                                            # круги ряби
        cx, cy = rng.uniform(-0.7, 0.7, 2)
        R = np.hypot(X - cx, Y - cy)
        for rr in (0.05, 0.09, 0.13):
            _blend(floor, np.clip(1 - np.abs(R - rr) / 0.004, 0, 1) * 0.35, (0.85, 1.0, 0.97))
    for _ in range(8):                                            # кои
        cx, cy = rng.uniform(-0.72, 0.72, 2)
        a = rng.uniform(0, 6.28)
        u = np.array([np.cos(a), np.sin(a)])
        body = (1.0, 0.97, 0.92)
        _stamp(floor, X, Y, cx, cy, 0.075, 0.03, body, 0.9, a)
        for k, off in enumerate((0.03, -0.025)):
            p = np.array([cx, cy]) + u * off
            _stamp(floor, X, Y, p[0], p[1], 0.03, 0.022, (1.0, 0.42, 0.12) if k == 0 else (0.95, 0.25, 0.1), 0.9,
                   a + 0.4 * k)
        t = np.array([cx, cy]) - u * 0.085
        _stamp(floor, X, Y, t[0], t[1], 0.025, 0.03, body, 0.75, a)
    for _ in range(9):                                            # кувшинки с вырезом
        cx, cy = rng.uniform(-0.8, 0.8, 2)
        r = rng.uniform(0.045, 0.075)
        R, A = np.hypot(X - cx, Y - cy), np.arctan2(Y - cy, X - cx)
        a0 = rng.uniform(-np.pi, np.pi)
        cut = np.abs(np.angle(np.exp(1j * (A - a0)))) < 0.3
        m = (R < r) & ~cut
        floor[m] = floor[m] * 0.15 + np.array([0.30, 0.62, 0.25]) * 0.85
        if rng.random() < 0.4:
            _stamp(floor, X, Y, cx, cy, r * 0.35, r * 0.35, (1.0, 0.75, 0.86), 0.95)


def _set_ramen(floor, X, Y, rng):
    """Миска рамена: бульон с каплями масла, лапша волнами, половинки яиц, нори и зелёный лук."""
    R = np.hypot(X, Y)
    _blend(floor, np.clip(1 - R / 0.9, 0, 1) * 0.25, (1.0, 0.85, 0.55))
    for k in range(16):                                           # лапша
        y0 = -0.75 + k * 0.1
        wave = np.abs(Y - (y0 + 0.035 * np.sin(X * 22 + k))) < 0.009
        band = wave & (np.abs(X + 0.15 * np.sin(k)) < 0.62)
        floor[band] = floor[band] * 0.2 + np.array([1.0, 0.92, 0.66]) * 0.8
    for (cx, cy, a) in ((0.42, 0.35, 0.4), (-0.45, -0.3, 2.1), (0.15, -0.55, -0.6)):   # яйца
        _stamp(floor, X, Y, cx, cy, 0.12, 0.085, (0.99, 0.98, 0.94), 1.0, a)
        _stamp(floor, X, Y, cx, cy, 0.06, 0.05, (1.0, 0.62, 0.12), 1.0, a)
        _stamp(floor, X, Y, cx - 0.01, cy + 0.01, 0.025, 0.02, (1.0, 0.82, 0.4), 0.8, a)
    for (cx, cy, a) in ((-0.62, 0.42, 0.3), (-0.5, 0.58, 0.5)):  # нори у края
        m = (np.abs((X - cx) * np.cos(a) + (Y - cy) * np.sin(a)) < 0.1) & \
            (np.abs(-(X - cx) * np.sin(a) + (Y - cy) * np.cos(a)) < 0.16)
        floor[m] = floor[m] * 0.1 + np.array([0.08, 0.16, 0.10]) * 0.9
    for (cx, cy) in ((0.5, -0.2), (-0.15, 0.45)):                 # кусочки мяса
        _stamp(floor, X, Y, cx, cy, 0.1, 0.08, (0.78, 0.45, 0.35), 0.95, 0.3)
        _stamp(floor, X, Y, cx, cy, 0.07, 0.05, (0.92, 0.66, 0.55), 0.9, 0.3)
    for _ in range(40):                                           # зелёный лук колечками
        cx, cy = rng.uniform(-0.8, 0.8, 2)
        Rr = np.hypot(X - cx, Y - cy)
        _blend(floor, np.clip(1 - np.abs(Rr - 0.014) / 0.005, 0, 1) * 0.9, (0.35, 0.72, 0.25))
    for _ in range(70):                                           # капли масла
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        r = rng.uniform(0.006, 0.02)
        _stamp(floor, X, Y, cx, cy, r, r, (1.0, 0.86, 0.35), 0.45)


def _set_sakura(floor, X, Y, rng):
    """Сад сакуры: розовый ковёр из лепестков, цветки, каменная дорожка."""
    for k in range(7):                                            # плиты дорожки по диагонали
        t = -0.75 + k * 0.25
        _stamp(floor, X, Y, t, t * 0.6 - 0.1, 0.085, 0.06, (0.80, 0.76, 0.74), 0.85, 0.6)
    for _ in range(320):                                          # лепестки
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        col = [(1.0, 0.82, 0.90), (1.0, 0.66, 0.80), (0.98, 0.93, 0.95)][rng.integers(0, 3)]
        _stamp(floor, X, Y, cx, cy, 0.016, 0.008, col, 0.9, rng.uniform(0, 6.28))
    for _ in range(14):                                           # цветки
        cx, cy = rng.uniform(-0.8, 0.8, 2)
        a0 = rng.uniform(0, 6.28)
        for k in range(5):
            a = a0 + 2 * np.pi * k / 5
            _stamp(floor, X, Y, cx + 0.022 * np.cos(a), cy + 0.022 * np.sin(a), 0.022, 0.013, (1.0, 0.75, 0.86),
                   0.95, a)
        _stamp(floor, X, Y, cx, cy, 0.009, 0.009, (1.0, 0.85, 0.3), 1.0)


def _set_tourney(floor, X, Y, rng):
    """Арена турнира: каменные плиты, трещины от ударов из центра, кольцо ринга и следы энергии."""
    R, A = np.hypot(X, Y), np.arctan2(Y, X)
    gx = np.abs(((X + 1) * 5) % 1 - 0.5) > 0.475
    gy = np.abs(((Y + 1) * 5) % 1 - 0.5) > 0.475
    floor[gx | gy] *= 0.7
    for _ in range(9):                                            # трещины лучами из центра
        a = rng.uniform(-np.pi, np.pi)
        r1 = rng.uniform(0.35, 0.7)
        crack = (np.abs(np.angle(np.exp(1j * (A - a - 0.08 * np.sin(R * 30))))) * R < 0.006) & (R > 0.08) & (R < r1)
        floor[crack] *= 0.35
    for rr in (0.62, 0.64):
        _blend(floor, np.clip(1 - np.abs(R - rr) / 0.006, 0, 1) * 0.7, (0.45, 0.78, 1.0))
    crater = np.clip(1 - R / 0.16, 0, 1)
    _blend(floor, crater * 0.45, (0.30, 0.27, 0.24))
    _blend(floor, np.clip(1 - np.abs(R - 0.2) / 0.02, 0, 1) * 0.35, (0.55, 0.85, 1.0))
    for _ in range(120):                                          # искры энергии
        cx, cy = rng.uniform(-0.95, 0.95, 2)
        r = rng.uniform(0.003, 0.008)
        _stamp(floor, X, Y, cx, cy, r, r, (0.75, 0.92, 1.0), 0.8)


ANIME_SETS = {"rooftop": _set_rooftop, "koi": _set_koi, "ramen": _set_ramen, "sakura": _set_sakura,
              "tourney": _set_tourney}


def bake_location(loc_id: str, theme: str | None = None):
    L = themes.get(theme)["locations"][loc_id]
    bg = radial(300, 400, (0, 0.1), L["bg"][0], L["bg"][1], 1.1, (-3, 3, -4, 4), 2.6)
    rng = np.random.default_rng(3)
    if L.get("pixel"):                           # пиксельные «уровни»: пол из клеток, фон в звёздах
        bg = np.round(bg * 10) / 10
        _stars8(bg, rng)
        g = 50
        floor = np.kron(_tiles8(L["deco"], L, rng, g), np.ones((10, 10, 1)))
        return bg, np.clip(floor, 0, 1)
    n = 500
    floor = radial(n, n, (-0.25, 0.3), L["floor"][0], L["floor"][1], 1.6, (-1, 1, -1, 1), 1.45)
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    deco = L["deco"]
    if deco == "pickles":                      # кружочки огурцов и пузырьки рассола
        for _ in range(9):
            cx, cy = rng.uniform(-0.75, 0.75, 2)
            r = rng.uniform(0.07, 0.11)
            _stamp(floor, X, Y, cx, cy, r, r, (0.36, 0.52, 0.20), 0.45)
            _stamp(floor, X, Y, cx, cy, r * 0.8, r * 0.8, (0.72, 0.80, 0.45), 0.45)
            for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                _stamp(floor, X, Y, cx + 0.4 * r * np.cos(a), cy + 0.4 * r * np.sin(a),
                       0.012, 0.02, (0.92, 0.93, 0.75), 0.6, a)
        for _ in range(40):
            cx, cy = rng.uniform(-0.9, 0.9, 2)
            r = rng.uniform(0.006, 0.016)
            _stamp(floor, X, Y, cx, cy, r, r, (1, 1, 1), 0.35)
    elif deco == "pebbles":                    # галька и пузыри
        for _ in range(60):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            rx, ry = rng.uniform(0.02, 0.05), rng.uniform(0.015, 0.035)
            g = rng.uniform(0.35, 0.7)
            _stamp(floor, X, Y, cx, cy, rx, ry, (g, g * 1.02, g * 1.08), 0.5, rng.uniform(0, 3))
        for _ in range(25):
            cx, cy = rng.uniform(-0.9, 0.9, 2)
            r = rng.uniform(0.008, 0.02)
            _stamp(floor, X, Y, cx, cy, r, r, (0.9, 0.97, 1.0), 0.4)
    elif deco == "brushed":                    # шлифованный металл: кольца и блик
        R = np.hypot(X, Y)
        floor *= (1 + 0.035 * np.sin(R * 260))[..., None]
        _stamp(floor, X, Y, -0.35, 0.4, 0.5, 0.18, (1, 1, 1), 0.18, 0.7)
    elif deco == "seeds":                      # косточки и глянец варенья
        for _ in range(140):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            _stamp(floor, X, Y, cx, cy, 0.009, 0.014, (0.35, 0.12, 0.06), 0.6, rng.uniform(0, 3))
        _stamp(floor, X, Y, -0.3, 0.45, 0.45, 0.2, (1, 0.95, 0.85), 0.22, 0.5)
    elif deco == "arena":                      # разметка ринга и блёстки
        R = np.hypot(X, Y)
        for rr in (0.35, 0.62, 0.64):
            m = np.clip(1 - np.abs(R - rr) / 0.006, 0, 1) * 0.55
            floor[:] = floor * (1 - m[..., None]) + np.array([0.75, 0.55, 0.15]) * m[..., None]
        for _ in range(160):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            r = rng.uniform(0.003, 0.008)
            _stamp(floor, X, Y, cx, cy, r, r, (1, 0.95, 0.7), 0.8)
    elif deco == "pumpkin_seeds":              # тыквенные семечки и дольки тыквы
        for _ in range(7):
            cx, cy = rng.uniform(-0.72, 0.72, 2)
            r = rng.uniform(0.08, 0.12)
            _stamp(floor, X, Y, cx, cy, r, r * 0.82, (0.92, 0.42, 0.06), 0.5, rng.uniform(0, 3))
            for k in (-0.45, 0.0, 0.45):
                _stamp(floor, X, Y, cx + k * r, cy, r * 0.12, r * 0.75, (0.70, 0.28, 0.03), 0.35)
        for _ in range(120):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            _stamp(floor, X, Y, cx, cy, 0.008, 0.016, (0.98, 0.94, 0.80), 0.75, rng.uniform(0, 3))
    elif deco == "ghosts":                     # туман, бледные призраки и пузыри
        for _ in range(14):
            cx, cy = rng.uniform(-0.85, 0.85, 2)
            _stamp(floor, X, Y, cx, cy, rng.uniform(0.12, 0.25), rng.uniform(0.05, 0.1), (0.9, 1.0, 0.98),
                   0.12, rng.uniform(0, 3))
        for _ in range(6):
            cx, cy = rng.uniform(-0.65, 0.65, 2)
            _stamp(floor, X, Y, cx, cy, 0.05, 0.065, (0.92, 0.98, 1.0), 0.32)
            _stamp(floor, X, Y, cx, cy - 0.05, 0.05, 0.03, (0.92, 0.98, 1.0), 0.32)
            for sx in (-0.018, 0.018):
                _stamp(floor, X, Y, cx + sx, cy + 0.012, 0.008, 0.012, (0.15, 0.2, 0.25), 0.55)
        for _ in range(30):
            cx, cy = rng.uniform(-0.9, 0.9, 2)
            r = rng.uniform(0.008, 0.02)
            _stamp(floor, X, Y, cx, cy, r, r, (0.85, 1.0, 0.95), 0.35)
    elif deco == "potion":                     # бурлящее зелье: свечение и пузыри
        R = np.hypot(X, Y)
        glow = np.clip(1 - R / 0.7, 0, 1) ** 1.5 * 0.45
        floor[:] = floor * (1 - glow[..., None]) + np.array([0.6, 1.0, 0.4]) * glow[..., None]
        for _ in range(90):
            cx, cy = rng.uniform(-0.92, 0.92, 2)
            r = rng.uniform(0.01, 0.035)
            _stamp(floor, X, Y, cx, cy, r, r, (0.75, 1.0, 0.6), 0.3)
            _stamp(floor, X, Y, cx - r * 0.3, cy + r * 0.3, r * 0.3, r * 0.3, (1, 1, 1), 0.5)
    elif deco == "candy":                      # кэнди-корн, конфеты в обёртках и посыпка
        for _ in range(26):
            cx, cy = rng.uniform(-0.85, 0.85, 2)
            a = rng.uniform(0, 6.28)
            u = np.array([np.cos(a), np.sin(a)])
            for k, col in enumerate(((1.0, 0.95, 0.85), (1.0, 0.55, 0.1), (1.0, 0.85, 0.2))):
                c2 = np.array([cx, cy]) + u * (0.022 * (k - 1))
                _stamp(floor, X, Y, c2[0], c2[1], 0.012 + 0.006 * k, 0.012, col, 0.85, a)
        for _ in range(10):
            cx, cy = rng.uniform(-0.8, 0.8, 2)
            col = [(0.6, 0.35, 1.0), (0.3, 0.9, 0.5), (1.0, 0.3, 0.4)][rng.integers(0, 3)]
            a = rng.uniform(0, 3)
            _stamp(floor, X, Y, cx, cy, 0.04, 0.025, col, 0.75, a)
            for sgn in (-1, 1):
                _stamp(floor, X, Y, cx + sgn * 0.055 * np.cos(a), cy + sgn * 0.055 * np.sin(a), 0.02, 0.02,
                       col, 0.6, a)
        for _ in range(220):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            col = [(1, 1, 1), (1, 0.6, 0.1), (0.6, 0.35, 1.0), (0.4, 1.0, 0.5)][rng.integers(0, 4)]
            _stamp(floor, X, Y, cx, cy, 0.004, 0.011, col, 0.8, rng.uniform(0, 3))
    elif deco == "midnight":                   # полночь: золотые кольца, звёзды и полумесяц
        R = np.hypot(X, Y)
        for rr in (0.35, 0.62, 0.64):
            m = np.clip(1 - np.abs(R - rr) / 0.006, 0, 1) * 0.6
            floor[:] = floor * (1 - m[..., None]) + np.array([1.0, 0.62, 0.2]) * m[..., None]
        moon = (np.hypot(X, Y) < 0.2) & (np.hypot(X - 0.08, Y - 0.06) > 0.17)
        floor[moon] = floor[moon] * 0.3 + np.array([1.0, 0.85, 0.45]) * 0.7
        for _ in range(140):
            cx, cy = rng.uniform(-0.95, 0.95, 2)
            r = rng.uniform(0.003, 0.009)
            _stamp(floor, X, Y, cx, cy, r, r, (1.0, 0.92, 0.75), 0.85)
    elif deco in MOVIE_SETS:                   # «Кинопробы»: полы съёмочных павильонов
        MOVIE_SETS[deco](floor, X, Y, rng)
    elif deco in ANIME_SETS:                   # «Аниме-сезон»: арены турнирной арки
        ANIME_SETS[deco](floor, X, Y, rng)
    floor *= (1 + 0.05 * rng.standard_normal((n, n, 1)))
    return bg, np.clip(floor, 0, 1)


_LAYERS: dict = {}


def static_layers(cache_dir: Path | None, loc_id: str, theme: str | None = None):
    """Фон и пол локации не меняются между роликами — считаются один раз и лежат в cache/."""
    key = f"{theme}_{loc_id}" if theme else loc_id
    if key in _LAYERS:
        return _LAYERS[key]
    path = cache_dir / f"loc_{key}.npz" if cache_dir else None
    if path and path.exists():
        z = np.load(path)
        res = (z["bg"], z["floor"])
    else:
        res = bake_location(loc_id, theme)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, bg=res[0].astype(np.float32), floor=res[1].astype(np.float32))
    _LAYERS[key] = res
    return res


# ------------------------------------------------------------------ отрисовка
class Renderer:
    def __init__(self, S, D, cache_dir=None):
        self.S, self.D = S, D
        self.slots = EP["slots"]
        self.th = TH()
        L = self.th["locations"][D["loc"]]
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

        bg, floor = static_layers(cache_dir, D["loc"], EP.get("theme"))
        interp_ = "nearest" if L.get("pixel") else "bilinear"       # пиксельные уровни — без сглаживания
        ax.imshow(bg, extent=(-3, 3, -4, 4), origin="lower", zorder=0, interpolation=interp_)
        im = ax.imshow(floor, extent=(-1, 1, -1, 1), origin="lower", zorder=1,
                       interpolation=interp_)
        im.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
        ax.set_aspect("auto")          # imshow ставит «equal»; кадр всегда заполнен целиком
        rim = L["rim"]
        self.rim_shadow = Circle((0, 0), 0.975, fc="none", ec=(0, 0, 0, 0.28), zorder=2)
        self.rim = Circle((0, 0), 1.0, fc="none", ec=(*rim, 0.6), zorder=20)
        self.rim_outer = Circle((0, 0), 1.035, fc="none", ec=(*rim, 0.16), zorder=20)
        self.rim_hl = Arc((0, 0), 1.96, 1.96, theta1=105, theta2=165, ec=(1, 1, 1, 0.55), zorder=21)
        self.rim_hl2 = Arc((0, 0), 1.96, 1.96, theta1=-60, theta2=-35, ec=(1, 1, 1, 0.25), zorder=21)
        for p in (self.rim_shadow, self.rim, self.rim_outer, self.rim_hl, self.rim_hl2):
            ax.add_patch(p)
        if "moon" in self.th["overlay"]:           # луна над банкой (видна, пока камера не наехала)
            for r_, a_ in ((0.42, 0.06), (0.3, 0.1)):
                ax.add_patch(Circle((-0.62, 1.52), r_, fc=(1.0, 0.75, 0.35), ec="none", alpha=a_, zorder=0.5))
            ax.add_patch(Circle((-0.62, 1.52), 0.2, fc=(1.0, 0.86, 0.55), ec="none", zorder=0.6))
            for (dx, dy, r_) in ((-0.06, 0.05, 0.04), (0.05, -0.04, 0.03), (0.07, 0.08, 0.022)):
                ax.add_patch(Circle((-0.62 + dx, 1.52 + dy), r_, fc=(0.92, 0.72, 0.42), ec="none", zorder=0.7))
        self.dyn = []
        self.fp_black = font_manager.FontProperties(fname=FONT_BLACK)
        self.fp_bold = font_manager.FontProperties(fname=FONT_BOLD)

    def add(self, artist, axes=None):
        (axes or self.ax).add_artist(artist)
        self.dyn.append(artist)
        return artist

    def text(self, x, y, s, size, color, alpha=1.0, bold=False, axes=None, zorder=60,
             stroke=None, ha="center", rot=0.0, anchor=False):
        fp = (self.fp_bold if bold else self.fp_black).copy()
        fp.set_size(size)
        axes = axes or self.ov
        t = axes.text(x, y, s, fontproperties=fp, color=color, alpha=alpha, ha=ha,
                      va="center", zorder=zorder, linespacing=0.95, multialignment="center",
                      clip_on=False, rotation=rot, rotation_mode="anchor" if anchor else "default")
        sw = size * 0.18 if stroke is None else stroke
        t.set_path_effects([pe.withStroke(linewidth=sw, foreground=(0, 0, 0, 0.92 * alpha))])
        self.dyn.append(t)
        return t

    def to_screen(self, p):
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        return (p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)

    # --- логотип «Лиги Банки» (банка с пауком + надпись) ---
    def logo(self, x, y, scale=1.0, alpha=1.0, wordmark=True, sub=None):
        w, h = 0.034 * scale, 0.026 * scale
        hh = h * W_PX / H_PX * 1.9
        self.add(Rectangle((x - w / 2, y - hh / 2), w, hh, fc=(1, 1, 1, 0.10 * alpha),
                           ec=(1, 0.78, 0.24, alpha), lw=2.2 * scale, zorder=73.5), self.ov)
        self.add(Rectangle((x - w * 0.62, y + hh / 2), w * 1.24, hh * 0.22, fc=(1, 0.18, 0.18, alpha),
                           ec=(0, 0, 0, alpha), lw=1.0 * scale, zorder=73.6), self.ov)
        self.add(Ellipse((x, y - hh * 0.08), w * 0.32, w * 0.32 * W_PX / H_PX, fc=(0.95, 0.9, 0.8, alpha),
                         ec="none", zorder=73.6), self.ov)
        legs = []
        for s in (-1, 1):
            for k in range(3):
                a = np.radians(30 + 40 * k)
                legs.append([(x, y - hh * 0.08), (x + s * w * 0.42 * np.cos(a), y - hh * 0.08 + w * 0.42 * np.sin(a - 0.6) * W_PX / H_PX)])
        self.add(LineCollection(legs, colors=[(0.95, 0.9, 0.8, alpha)], linewidths=1.2 * scale, zorder=73.6), self.ov)
        if wordmark:
            self.text(x + w * 0.85, y + (0.004 if sub else 0) * scale, BRAND, 15 * scale, GOLD, alpha=alpha,
                      ha="left", stroke=3 * scale)
            if sub:
                self.text(x + w * 0.85, y - 0.014 * scale, sub, 10 * scale, "white", alpha=0.8 * alpha,
                          bold=True, ha="left", stroke=2 * scale)

    # --- паук с узором, аксессуаром и короной ---
    def spider(self, i, I, R, lwz, z, fi, segs, cols, lws):
        D = self.D
        sl = self.slots[i]
        sc_, al = R["vis"][i]
        if al <= 0:
            return
        alive = bool(I["alive"][i])
        size = I["size"][i] * sc_ * (1.0 if alive else 0.78)
        if not alive and i in D["shrink"]:
            size *= 1 - 0.45 * ease((fi - D["shrink"][i]) / 20)
        pos, head = I["pos"][i], I["head"][i]
        phase = I["phase"][i]
        if R["mode"] == "intro":
            phase = phase + 0.35 * np.sin(R["idle"] * 0.25 + i)
        self.add(Circle(pos + np.array([0.012, -0.02]) * sc_, size * (1.9 if alive else 1.25),
                        fc="black", ec="none", alpha=(0.28 if alive else 0.15) * al, zorder=7))
        if alive:
            self.team_ring(i, pos, size, al)
        stt = I["state"][i]
        if alive and R["mode"] == "sim" and stt in (sim.HUNT, sim.FIGHT, sim.FLEE):
            gc = {sim.HUNT: ORANGE, sim.FIGHT: RED, sim.FLEE: BLUE}[stt]
            pulse = 0.5 + 0.5 * np.sin(fi * 0.6 + i)
            self.add(Circle(pos, size * (2.6 + 0.4 * pulse), fc=gc, ec="none",
                            alpha=(0.11 + 0.08 * pulse) * al, zorder=8))
        d = np.array([np.cos(head), np.sin(head)])
        nrm = np.array([-d[1], d[0]])
        if alive and R["mode"] == "sim" and I["speed"][i] > 0.2:      # линии скорости
            ln = size * (1.5 + 3 * I["speed"][i])
            tail = pos - d * size * 1.9
            self.add(LineCollection([[tail + nrm * size * o, tail + nrm * size * o - d * ln]
                                     for o in (-0.55, 0, 0.55)],
                                    colors=[(1, 1, 1, 0.35 * al)], linewidths=max(0.6, 0.004 * lwz),
                                    capstyle="round", zorder=6.5))
        F_ = D.get("fatality")
        fat_v = F_ is not None and i == F_["victim"] and fi >= F_["f0"]
        if fat_v:                                   # добивание: лапы целые и отлетают по одной
            pos, head, size, phase = F_["pos"], F_["head"], F_["size"], F_["phase"]
            abd, ceph, s16 = sim.spider_geometry(pos, head, size, phase, True)
            gone = {L for L in range(8) if fi - F_["f0"] >= FATAL_LEG0 + FATAL_LEG_DT * L}
            s16 = [sg for k_, sg in enumerate(s16) if k_ // 2 not in gone]
            ta = (fi - F_["f0"] - FATAL_TEAR) / FPS
            if F_.get("gore") and ta >= 0:          # брюшко отрывается и отлетает
                back = -np.array([np.cos(head), np.sin(head)])
                abd = abd + back * min(0.9 * ta, 0.25) + np.array([0, -0.5]) * min(ta, 0.5) ** 2
        else:
            abd, ceph, s16 = sim.spider_geometry(pos, head, size, phase, alive)
        if alive:
            base = np.array(matplotlib.colors.to_rgb(sl.get("color", "#8b5a2b")))
            dim = 0.55 + 0.45 * max(I["hp"][i], 0)
            body = np.clip(base * dim, 0, 1)
            leg_c = (*np.clip(base * 0.35, 0, 1), al)
            lw_leg = max(0.6, 0.0075 * lwz * (size / 0.045))
        else:
            body = np.array([0.42, 0.38, 0.34])
            leg_c = (0.3, 0.27, 0.24, 0.8 * al)
            lw_leg = max(0.5, 0.005 * lwz)
        segs += s16
        cols += [leg_c] * len(s16)
        lws += [lw_leg] * len(s16)
        edge = (0.06, 0.04, 0.03, al)
        self.add(Circle(abd, size, fc=(*body, al), ec=edge, lw=0.005 * lwz, zorder=10))
        for a_ in look.pattern(sl.get("pattern", "none"), abd, size, d, nrm, body,
                               al * (1.0 if alive else 0.35), lwz):
            self.add(a_)
        self.add(Circle(abd + np.array([-0.3, 0.35]) * size, size * 0.38, fc=(1, 1, 1, 0.2 * al),
                        ec="none", zorder=11))
        rc = size * 0.65
        self.add(Circle(ceph, rc, fc=(*(body * 0.82), al), ec=edge, lw=0.005 * lwz, zorder=11))
        if alive:
            for sgn in (-1, 1):
                e = ceph + d * size * 0.45 + nrm * sgn * size * 0.22
                self.add(Circle(e, size * 0.11, fc=(1, 1, 1, 0.95 * al), ec="none", zorder=12))
                self.add(Circle(e + d * size * 0.03, size * 0.05, fc=(0, 0, 0, al), ec="none", zorder=12.1))
            if sl.get("costume"):                                     # тематический сезон
                for a_ in look.costume(sl["costume"], sl["id"], ceph, rc, abd, size, d, nrm, head, al, lwz,
                                       phase):
                    self.add(a_)
            else:
                for a_ in look.gear(sl.get("gear", "none"), sl["id"], ceph, rc, d, nrm, head, al, lwz):
                    self.add(a_)
            cd = D.get("crown_drop")
            if cd is not None and i == D["champ"] and fi >= cd:          # финал сезона: корона падает
                q = (fi - cd) / CROWN_LAND
                lift = (1 - bounce(q)) * 0.55 / z ** 0.5
                cpos = ceph - d * rc * 0.1 + np.array([0.0, lift])
                if q >= 1:
                    glow = 0.5 + 0.5 * np.sin(fi * 0.25)
                    self.add(Circle(cpos, rc * (1.5 + 0.15 * glow), fc=GOLD, ec="none",
                                    alpha=0.25 * al, zorder=12.6))
                for a_ in look.crown(cpos, rc * 1.15, d, nrm, al, lwz):
                    self.add(a_)
            elif sl.get("crowned"):
                for a_ in look.crown(ceph - d * rc * 0.1, rc * 0.8, d, nrm, al, lwz):
                    self.add(a_)
            if R["mode"] == "sim" and R.get("outro", -1) < 0 and D.get("fmt", "royale") != "duel":
                self.hp_bar(i, I, pos, size, al, z)
            fs = float(np.clip(13 * z ** 0.75, 12, 30))
            won = R.get("outro", -1) >= 0 and i == D["champ"]       # золото — только после финального вылета
            label = ("БОСС " + sl["name"]) if sl.get("boss") and D.get("fmt") == "boss" else sl["name"]
            self.text(pos[0], pos[1] - size * 2.9 - 0.02 / z ** 0.3, label, fs, GOLD if won else "white",
                      alpha=0.92 * al, bold=True, axes=self.ax, zorder=30, stroke=fs * 0.25)

    # --- комикс-графика ---
    def comics(self, fi):
        for c in self.D["comic"]:
            age = fi - c["f"]
            if not 0 <= age < 22:
                continue
            sx, sy = self.to_screen(c["pos"])
            sx = float(np.clip(sx + 0.06, 0.2, 0.8))
            sy = float(np.clip(sy + 0.05, 0.3, 0.66))
            pop = 1.3 * ease(age / 3) if age < 3 else 1.3 - 0.3 * ease((age - 3) / 4)
            a = min(1.0, (22 - age) / 6)
            r_px = (120 if c["big"] else 82) * pop
            pts = look.starburst(sx, sy, r_px, 12, c["rot"], c["jit"], W_PX, H_PX)
            fill = RED if c["big"] else CREAM
            self.add(Polygon(pts, closed=True, fc=fill, ec=(0, 0, 0, a), lw=4, alpha=a, zorder=57), self.ov)
            fs = (34 if c["big"] else 24) * min(1.0, 6.5 / max(len(c["word"]), 1))
            self.text(sx, sy, c["word"], fs * pop, GOLD if c["big"] else RED,
                      alpha=a, zorder=58, rot=c["rot"] * 0.6, stroke=fs * 0.2)
        for (f0, p, lvl) in self.D["action"]:          # линии действия
            age = fi - f0
            if not 0 <= age < 12:
                continue
            sx, sy = self.to_screen(p)
            q = age / 12
            segs = []
            rng = np.random.default_rng(f0)
            for k in range(36):
                ang = 2 * np.pi * k / 36 + rng.uniform(-0.05, 0.05)
                r0, r1 = 0.32 + 0.1 * q, 1.2
                segs.append([(sx + r0 * np.cos(ang) * H_PX / W_PX * 0.56, sy + r0 * np.sin(ang) * 0.56),
                             (sx + r1 * np.cos(ang) * H_PX / W_PX * 0.56, sy + r1 * np.sin(ang) * 0.56)])
            self.add(LineCollection(segs, colors=[(1, 1, 1, 0.55 * (1 - q))],
                                    linewidths=2.5 + 2 * lvl, zorder=56), self.ov)

    def finishers(self, fi, I, lwz, z):
        active = [f[0] for f in self.D["fatal"] if 0 <= fi - f[0] < 48]
        newest = max(active) if active else None
        for (f0, kind, p, kl, vc) in self.D["fatal"]:
            age = fi - f0
            if not 0 <= age < 48:
                continue
            q = age / 48
            label, col, _fluid = self.th["finishers"][kind]
            sz = I["size"][vc]
            if kind == "wrap":                        # заворачивает в лаваш
                turns = 3.5 * ease(age / 20)
                th = np.linspace(0, 2 * np.pi * turns, 120)
                rr = sz * (2.6 - 1.4 * th / (2 * np.pi * 3.5 + 1e-9))
                seg = np.c_[p[0] + rr * np.cos(th + age * 0.15), p[1] + rr * np.sin(th + age * 0.15)]
                self.add(LineCollection([seg], colors=[(1, 0.97, 0.88, 0.9 * (1 - 0.6 * q))],
                                        linewidths=0.005 * lwz, zorder=14))
            elif kind == "sauce":                     # волны острого соуса
                for k in range(3):
                    if age >= 4 * k:
                        r = sz * (1.5 + 4 * ease((age - 4 * k) / 24))
                        self.add(Circle(p, r, fc="none", ec=col, alpha=0.6 * (1 - q),
                                        lw=0.008 * lwz * (1 - q), zorder=14))
            elif kind == "shred":                     # нарезка: три быстрых разреза
                for k, a in enumerate((np.pi / 4, -np.pi / 4, np.pi / 2)):
                    if age >= 3 * k:
                        L = sz * 4.5 * ease((age - 3 * k) / 5)
                        dd = np.array([np.cos(a), np.sin(a)]) * L
                        self.add(LineCollection([[p - dd, p + dd]],
                                                colors=[(*matplotlib.colors.to_rgb(col), 0.9 * (1 - q))],
                                                linewidths=0.01 * lwz * (1 - 0.5 * q), zorder=14))
            elif kind == "smoothie":                  # водоворот блендера
                for k in range(3):
                    th0 = age * 0.5 + k * 2.1
                    self.add(Wedge(p, sz * (2.4 - 0.3 * k), np.degrees(th0), np.degrees(th0) + 70,
                                   width=sz * 0.3, fc=col, ec="none", alpha=0.45 * (1 - q), zorder=14))
            if f0 != newest or self.cutin(fi):        # подпись — только у последнего приёма (в добивании —
                continue                              # она уже в строке под «ПАУКОЛИТИ!»)
            a = min(1, age / 3) * min(1, (48 - age) / 8)
            fs = float(np.clip(22 * z ** 0.6, 20, 40)) * (1 + 0.4 * np.exp(-age / 3))
            sx, sy = self.to_screen((p[0], p[1] - sz * 3.0))     # под местом вылета (звезда — над ним)
            sx, sy = float(np.clip(sx - 0.04, 0.25, 0.75)), float(np.clip(sy - 0.06, 0.27, 0.58))
            self.text(sx, sy, label, fs, col, alpha=a, zorder=59, stroke=fs * 0.22)

    def rules(self, fi):
        r = self.D["rules"]
        if not r or not r[0] <= fi < r[1]:
            return
        age, left = fi - r[0], r[1] - fi
        a = min(1, age / 6) * min(1, left / 8)
        y0 = 0.035 + 0.02 * (1 - ease(age / 6))
        self.add(Rectangle((0.05, y0), 0.9, 0.105, fc=(0, 0, 0, 0.72 * a), ec="none", zorder=62), self.ov)
        acc = self.th["accent"]
        self.add(Rectangle((0.05, y0 + 0.105), 0.9, 0.004, fc=acc, alpha=a, zorder=63), self.ov)
        self.text(0.5, y0 + 0.125, self.th["text"]["rules_title"], 15, acc, alpha=a, zorder=64, stroke=3)
        for k, (lab, col) in enumerate((("охотится", ORANGE), ("удирает", BLUE), ("дерётся", RED))):
            x = 0.2 + 0.3 * k
            self.add(Ellipse((x - 0.075, y0 + 0.073), 0.03, 0.03 * W_PX / H_PX, fc=col, ec="white",
                             lw=1.5, alpha=a, zorder=64), self.ov)
            self.text(x + 0.01, y0 + 0.073, lab, 19, "white", alpha=a, bold=True, zorder=64, stroke=3)
        self.text(0.5, y0 + 0.03, self.th["text"]["rules_line"], 15,
                  CREAM, alpha=a, bold=True, zorder=64, stroke=3)

    def bracket(self, fi):
        br = self.D["bracket"]
        bk = self.D["bk"]
        if not br or not bk or fi < br[0]:
            return
        age = fi - br[0]
        a = ease(age / 6)
        self.add(Rectangle((0, 0), 1, 1, fc=(0.02, 0.02, 0.03, 0.86 * a), ec="none", zorder=72), self.ov)
        self.logo(0.17, 0.875, scale=3.2, alpha=a, wordmark=False)
        self.text(0.58, 0.885, BRAND, 50, GOLD, alpha=a, zorder=74)
        TX, acc = self.th["text"], self.th["accent"]
        self.text(0.58, 0.845, TX["bracket_head"].format(season=bk["season"]), 18,
                  acc if self.th["id"] else "white", alpha=a, bold=True, zorder=74)
        if self.th.get("icon"):                     # значок темы (тыквы и т. п.); низ кадра занят подпиской
            spots = ((0.12, 0.2, 46), (0.88, 0.17, 38), (0.9, 0.42, 28)) if not self.D.get("sub_cta") else \
                ((0.1, 0.115, 40), (0.9, 0.105, 34), (0.9, 0.43, 28))
            for k_, (px, py, rr) in enumerate(spots):
                for a_ in look.icon(self.th["icon"], px, py + 0.006 * np.sin(age * 0.2 + k_), rr * a, W_PX, H_PX,
                                    al=a, z=74):
                    self.add(a_, self.ov)
        champ_name = self.D["names"][self.D["champ"]]
        final = bk["stage"] > 4
        qual = list(bk["qualified"])
        if not final:
            qual = qual + [champ_name]
        for k in range(4):
            t0 = 4 + 5 * k
            if age < t0:
                continue
            e = ease((age - t0) / 6)
            y = 0.72 - k * 0.1
            x = 0.27 - 0.6 * (1 - e)
            is_new = (not final and k == bk["stage"] - 1)
            done = k < len(qual)
            ec = acc if is_new else (1, 1, 1, 0.8) if done else (0.5, 0.5, 0.5, 0.8)
            self.add(Rectangle((x - 0.21, y - 0.035), 0.42, 0.07, fc=(0.1, 0.09, 0.08, 0.95 * a),
                               ec=ec, lw=4 if is_new else 2, zorder=74), self.ov)
            self.text(x, y + 0.019, f"ОТБОР #{k + 1} · {bk['locations'][k]}", 12, (0.85, 0.85, 0.85),
                      alpha=a, bold=True, zorder=75, stroke=2)
            nm = qual[k] if done else "???"
            pulse = 1 + 0.08 * np.sin(age * 0.5) if is_new else 1.0
            self.text(x, y - 0.008, nm, (27 if len(nm) <= 10 else 22) * pulse,
                      GOLD if is_new else "white" if done else (0.55, 0.55, 0.55), alpha=a, zorder=75)
            if is_new and age < t0 + 14:
                self.text(x + 0.2, y + 0.035, "NEW", 14, RED, alpha=a, zorder=76, stroke=3)
        if age >= 26:                                       # линии к финалу
            e = ease((age - 26) / 8)
            segs = []
            for k in range(4):
                y = 0.72 - k * 0.1
                segs.append([(0.48, y), (0.48 + 0.07 * e, y)])
            segs.append([(0.55, 0.72), (0.55, 0.72 - 0.3 * e)])
            segs.append([(0.55, 0.57), (0.55 + 0.05 * e, 0.57)])
            self.add(LineCollection(segs, colors=[(*matplotlib.colors.to_rgb(acc), a)], linewidths=3, zorder=74),
                     self.ov)
        if age >= 32:
            e = ease((age - 32) / 6)
            self.add(Rectangle((0.6, 0.505), 0.36 * e + 0.001, 0.13, fc=(0.16, 0.05, 0.05, 0.95 * a),
                               ec=RED, lw=4, zorder=74), self.ov)
            if e > 0.9:
                self.text(0.78, 0.61, "ФИНАЛ", 18, RED, alpha=a, zorder=75, stroke=3)
                if final:
                    self.text(0.78, 0.565, champ_name, 30 if len(champ_name) <= 9 else 23, GOLD, alpha=a, zorder=75)
                    self.text(0.78, 0.525, "ЧЕМПИОН СЕЗОНА", 13, "white", alpha=a, bold=True, zorder=75, stroke=2)
                    cpts = look.starburst(0.78, 0.655, 40, 5, 90, None, W_PX, H_PX)
                    self.add(Polygon(cpts, closed=True, fc=GOLD, ec="black", lw=2, alpha=a, zorder=76), self.ov)
                else:
                    self.text(0.78, 0.565, "4 + 8 WILDCARD", 21, "white", alpha=a, zorder=75)
                    self.text(0.78, 0.528, "8 мест решают зрители", 13, CREAM, alpha=a, bold=True, zorder=75, stroke=2)
        sub = self.D.get("sub_cta")
        if sub and fi >= sub["f0"] - 8:
            self.sub_cta(fi)
        if age >= 40 and not (sub and fi >= sub["f0"]):
            e = ease((age - 40) / 8)
            if sub:
                e *= 1 - ease((fi - (sub["f0"] - 8)) / 8)
            if final:
                self.text(0.5, 0.3, TX["new_season"], 34 * (0.8 + 0.2 * e), GOLD, alpha=a * e, zorder=75)
                self.text(0.5, 0.26, "за кого будешь болеть? пиши имя", 18, "white", alpha=a * e, bold=True, zorder=75)
            else:
                self.text(0.5, 0.3, "КОГО ВЕРНУТЬ В ФИНАЛ?", 34 * (0.8 + 0.2 * e), GOLD, alpha=a * e, zorder=75)
                self.text(0.5, 0.26, "имя в комментах = подкормка +15%", 18, "white", alpha=a * e, bold=True, zorder=75)

    # ------------------------------------------------ призыв: лайк = подкормка, подписка, 1000 подписчиков
    def text_w(self, s, size, bold=False):
        """Ширина надписи в долях кадра (для значков рядом с текстом по центру)."""
        from matplotlib.textpath import TextPath
        fp = (self.fp_bold if bold else self.fp_black).copy()
        fp.set_size(size)
        return TextPath((0, 0), s, prop=fp).get_extents().width * DPI / 72 / W_PX

    @staticmethod
    def rrect(cx, cy, w, h, r, n=7):
        """Скруглённый прямоугольник в пикселях кадра → точки многоугольника."""
        r = min(r, w / 2, h / 2)
        pts = []
        for (ox, oy, a0) in ((cx + w / 2 - r, cy + h / 2 - r, 0), (cx - w / 2 + r, cy + h / 2 - r, 90),
                             (cx - w / 2 + r, cy - h / 2 + r, 180), (cx + w / 2 - r, cy - h / 2 + r, 270)):
            for t in np.radians(np.linspace(a0, a0 + 90, n)):
                pts.append((ox + r * np.cos(t), oy + r * np.sin(t)))
        return np.array(pts)

    def poly_px(self, pts, fc, ec="black", lw=2.0, al=1.0, z=76):
        self.add(Polygon(self.pxp(pts), closed=True, fc=fc, ec=ec, lw=lw, alpha=al, zorder=z), self.ov)

    def thumb(self, x, y, s, fc, al=1.0, z=77, rot=0.0):
        """Значок «лайк» (большой палец вверх) с центром (x, y) в долях кадра, s — размер в пикселях."""
        cx, cy = x * W_PX, y * H_PX
        c, sn = np.cos(np.radians(rot)), np.sin(np.radians(rot))

        def tf(pts):
            pts = np.asarray(pts, float)
            return np.c_[cx + pts[:, 0] * c - pts[:, 1] * sn, cy + pts[:, 0] * sn + pts[:, 1] * c]
        ec = (0.05, 0.04, 0.03)
        self.poly_px(tf(self.rrect(-0.62 * s, -0.2 * s, 0.34 * s, 1.0 * s, 0.08 * s)), fc, ec, 2.2, al, z)
        th = self.rrect(0, 0, 0.38 * s, 0.86 * s, 0.18 * s)
        a = np.radians(-22)
        th = np.c_[th[:, 0] * np.cos(a) - th[:, 1] * np.sin(a), th[:, 0] * np.sin(a) + th[:, 1] * np.cos(a)]
        self.poly_px(tf(th + np.array([-0.02 * s, 0.5 * s])), fc, ec, 2.2, al, z)
        self.poly_px(tf(self.rrect(0.14 * s, -0.24 * s, 0.98 * s, 0.9 * s, 0.2 * s)), fc, ec, 2.2, al, z + 0.1)
        segs = [tf([(0.22 * s, yy * s), (0.6 * s, yy * s)]) for yy in (-0.47, -0.24, -0.01)]
        self.add(LineCollection([self.pxp(sg) for sg in segs], colors=[(*ec, al)], linewidths=2.0, zorder=z + 0.2),
                 self.ov)

    def mascot(self, x, y, s, al=1.0, z=78, wiggle=0.0):
        """Паучок на паутинке (головой вниз): x, y — центр брюшка в долях кадра, s — размер в пикселях."""
        cx, cy = x * W_PX, y * H_PX
        legs = []
        for side in (-1, 1):
            for k in range(4):
                a = np.radians(-40 + 32 * k) + 0.15 * wiggle * (1 if k % 2 else -1)
                hip = np.array([cx, cy - 0.55 * s])
                knee = hip + np.array([side * 1.25 * s * np.cos(a), 1.0 * s * np.sin(a) + 0.35 * s])
                foot = knee + np.array([side * 0.55 * s, -1.0 * s])
                legs.append(self.pxp([hip, knee, foot]))
        self.add(LineCollection(legs, colors=[(0.06, 0.05, 0.05, al)], linewidths=3.2, zorder=z,
                                capstyle="round", joinstyle="round"), self.ov)
        self.add(LineCollection(legs, colors=[(0.95, 0.9, 0.8, 0.55 * al)], linewidths=1.0, zorder=z + 0.05),
                 self.ov)
        self.add(Ellipse((x, (cy + 0.15 * s) / H_PX), 1.5 * s / W_PX, 1.8 * s / H_PX, fc=(0.08, 0.07, 0.07),
                         ec=(0.95, 0.9, 0.8), lw=1.6, alpha=al, zorder=z + 0.1), self.ov)
        self.add(Ellipse((x, (cy - 0.9 * s) / H_PX), 1.0 * s / W_PX, 0.9 * s / H_PX, fc=(0.12, 0.1, 0.1),
                         ec=(0.95, 0.9, 0.8), lw=1.4, alpha=al, zorder=z + 0.2), self.ov)
        for sd in (-1, 1):
            self.add(Ellipse(((cx + sd * 0.2 * s) / W_PX, (cy - 1.05 * s) / H_PX), 0.22 * s / W_PX,
                             0.22 * s / H_PX, fc="white", ec="none", alpha=al, zorder=z + 0.3), self.ov)
        self.add(Ellipse((x, (cy + 0.25 * s) / H_PX), 0.5 * s / W_PX, 0.5 * s / H_PX, fc=RED, ec="none",
                         alpha=0.9 * al, zorder=z + 0.25), self.ov)              # красная «метка» лиги

    def dangle(self, x, y_top, f0, f_press, fi, y_hit, s=26, al=1.0):
        """Паук спускается на нити к y_hit, «жмёт» в кадре f_press и уползает обратно наверх."""
        down = ease_io((fi - f0) / max(f_press - f0, 1))
        up = ease_io((fi - f_press - 16) / 20)
        if up >= 1:
            return
        dip = 0.006 * np.exp(-max(fi - f_press, 0) / 4) if fi >= f_press else 0.0
        y = y_top + (y_hit - y_top) * down * (1 - up) - dip
        self.add(Rectangle((x - 0.6 / W_PX, y + 0.012), 1.2 / W_PX, max(y_top - y - 0.012, 0.0),
                           fc=(1, 1, 1, 0.75 * al), ec="none", zorder=77.8), self.ov)
        self.mascot(x, y + 0.012, s, al, wiggle=np.sin(fi * 0.9))

    def burst(self, x, y, age, col, z=77.5, n=10, r0=40, r1=110):
        if not 0 <= age < 14:
            return
        q = age / 14
        segs = []
        for k in range(n):
            a = 2 * np.pi * k / n + 0.3
            ra, rb = r0 + (r1 - r0) * q, r0 + (r1 - r0) * min(1, q + 0.35)
            segs.append([(x + ra * np.cos(a) / W_PX, y + ra * np.sin(a) / H_PX),
                         (x + rb * np.cos(a) / W_PX, y + rb * np.sin(a) / H_PX)])
        self.add(LineCollection(segs, colors=[(*matplotlib.colors.to_rgb(col), 1 - q)], linewidths=4,
                                capstyle="round", zorder=z), self.ov)

    def like_cta(self, fi):
        """После чемпиона: плашка «ЛАЙК = ПОДКОРМКА», паук на паутинке жмёт лайк."""
        L = self.D.get("like_cta")
        if not L or fi < L["f0"] or (L["f1"] is not None and fi >= L["f1"]):
            return
        age = fi - L["f0"]
        left = (L["f1"] - fi) if L["f1"] is not None else self.D["total"] - fi
        a = ease(age / 7) * min(1, left / 6)
        cy = 0.302 - 0.025 * (1 - ease(age / 7))
        w, h = 0.84, 0.082
        self.add(FancyBboxPatch((0.5 - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                mutation_aspect=W_PX / H_PX, fc=(0.05, 0.04, 0.035, 0.86 * a),
                                ec=(*matplotlib.colors.to_rgb(GOLD), a), lw=3, zorder=76), self.ov)
        bx = 0.5 - w / 2 + 0.095
        pressed = fi >= L["press"]
        pa = fi - L["press"]
        pop = 1 + (0.35 * np.exp(-pa / 4) * np.cos(pa * 0.6) if pressed else 0.0)
        R_ = 56 * pop
        self.add(Ellipse((bx, cy), 2 * R_ / W_PX, 2 * R_ / H_PX, fc=GOLD if pressed else (0.2, 0.2, 0.22),
                         ec="white", lw=2.5, alpha=a, zorder=76.5), self.ov)
        self.thumb(bx + 3 / W_PX, cy - 2 / H_PX, 44 * pop, "white" if not pressed else (0.13, 0.1, 0.06), a, 77,
                   rot=(8 * np.sin(pa * 0.8) * np.exp(-pa / 8) if pressed else 0.0))
        if pressed:
            self.burst(bx, cy, pa, GOLD)
            if pa < 30:
                q = pa / 30
                self.text(bx + 0.05, cy + 0.04 + 0.05 * q, "+1", 30, GOLD, alpha=a * (1 - q), zorder=79)
        title, who, small = L["lines"]
        tx = bx + 0.085
        self.text(tx, cy + 0.02, title, 27, GOLD, alpha=a, ha="left", zorder=77, stroke=3)
        self.text(tx, cy - 0.008, who, 17 * min(1.0, 34 / max(len(who), 1)), "white", alpha=a, bold=True,
                  ha="left", zorder=77, stroke=2.5)
        self.text(tx, cy - 0.029, small, 12, CREAM, alpha=0.9 * a, bold=True, ha="left", zorder=77, stroke=2)
        if fi < L["press"] + 40:
            self.dangle(bx, 1.02, L["f0"] + 4, L["press"], fi, cy + R_ / H_PX + 0.006, s=32, al=a)

    def lock(self, x, y, s, opened, col, al=1.0, z=76):
        cx, cy = x * W_PX, y * H_PX
        t = np.radians(np.linspace(0, 180, 16))
        lift = 0.45 * s if opened else 0.0
        arc = np.c_[cx + 0.42 * s * np.cos(t) + (0.5 * s if opened else 0), cy + 0.25 * s + lift + 0.5 * s * np.sin(t)]
        legs = [[(arc[0][0], arc[0][1]), (arc[0][0], cy + 0.1 * s + lift)],
                [(arc[-1][0], arc[-1][1]), (arc[-1][0], cy + 0.1 * s + (lift if opened else 0))]]
        self.add(LineCollection([self.pxp(arc)] + [self.pxp(l) for l in legs],
                                colors=[(*matplotlib.colors.to_rgb(col), al)], linewidths=4.5, capstyle="round",
                                zorder=z), self.ov)
        self.poly_px(self.rrect(cx, cy - 0.25 * s, 1.25 * s, 0.95 * s, 0.14 * s), col, "black", 2, al, z + 0.1)
        self.add(Ellipse((x, (cy - 0.2 * s) / H_PX), 0.24 * s / W_PX, 0.24 * s / H_PX, fc=(0.1, 0.08, 0.05),
                         ec="none", alpha=al, zorder=z + 0.2), self.ov)

    def bell(self, x, y, s, rot, al=1.0, z=77):
        cx, cy = x * W_PX, y * H_PX
        t = np.linspace(0, 1, 12)
        side = np.c_[0.18 + 0.32 * t ** 1.6, 0.55 - 0.95 * t]
        pts = np.r_[side, [(0.62, -0.42), (-0.62, -0.42)], side[::-1] * [-1, 1]] * s
        c, sn = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        pts = np.c_[cx + pts[:, 0] * c - pts[:, 1] * sn, cy + pts[:, 0] * sn + pts[:, 1] * c]
        self.poly_px(pts, "white", "black", 2, al, z)
        self.add(Ellipse(((cx - 0.52 * s * sn) / W_PX, (cy - 0.52 * s * c) / H_PX), 0.3 * s / W_PX,
                         0.3 * s / H_PX, fc="white", ec="black", lw=1.5, alpha=al, zorder=z - 0.1), self.ov)

    def sub_cta(self, fi):
        """На турнирной сетке: кнопка «ПОДПИСАТЬСЯ», которую жмёт паук, и замок «1000 подписчиков»."""
        sub = self.D["sub_cta"]
        age = fi - sub["f0"]
        a = ease((age + 8) / 10)
        pressed = fi >= sub["press"]
        pa = fi - sub["press"]
        title, line = sub["lines"]["after" if pressed else "before"]
        y0 = 0.15 if self.D["goal"]["bar"] else 0.166
        self.add(FancyBboxPatch((0.06, y0), 0.88, 0.378 - y0, boxstyle="round,pad=0,rounding_size=0.03",
                                mutation_aspect=W_PX / H_PX, fc=(0.03, 0.03, 0.04, 0.93 * a),
                                ec=(*matplotlib.colors.to_rgb(self.th["accent"]), 0.55 * a), lw=2, zorder=74.5),
                 self.ov)
        pop_t = 1 + (0.18 * np.exp(-pa / 4) if pressed and sub["lines"]["after"] != sub["lines"]["before"] else 0)
        self.text(0.5, 0.352, title, 31 * min(1.0, 21 / max(len(title), 1)) * pop_t, GOLD, alpha=a, zorder=79)
        self.text(0.5, 0.318, line, 17, "white", alpha=a, bold=True, zorder=79, stroke=3)   # поверх паучка
        pop = 1 + (0.22 * np.exp(-pa / 4) * np.cos(pa * 0.7) if pressed else 0.0)
        bw, bh, by = 0.5 * pop, 0.047 * pop, 0.266
        fc = (0.24, 0.24, 0.26) if pressed else (0.86, 0.1, 0.1)
        self.add(FancyBboxPatch((0.5 - bw / 2, by - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.0235",
                                mutation_aspect=W_PX / H_PX, fc=fc, ec="white", lw=2.5, alpha=a, zorder=75), self.ov)
        if pressed:
            self.text(0.5 - 0.02, by, "ПОДПИСАН ✓", 23 * pop, (0.85, 0.85, 0.85), alpha=a, zorder=76, stroke=0.01)
            ring = 26 * np.sin(pa * 0.9) * np.exp(-pa / 12)
            self.bell(0.5 + bw / 2 - 0.05, by + 0.002, 34 * pop, ring, a, 77)
            self.burst(0.5 + 0.17, by + bh / 2, pa, "white", n=9, r0=24, r1=80)
        else:
            self.text(0.5, by, "ПОДПИСАТЬСЯ", 24, "white", alpha=a, zorder=76, stroke=0.01)
        if fi < sub["press"] + 40:
            self.dangle(0.5 + 0.17, 0.505, sub["f0"] - 2, sub["press"], fi, by + bh / 2 + 0.005, s=30, al=a)
        g = self.D["goal"]
        head, small = cta.goal_lines(g)
        gy = 0.212
        size = 15 * min(1.0, 34 / max(len(head), 1))
        wt = self.text_w(head, size)
        lx = 0.5 - (wt + 0.045) / 2
        col = GOLD if g["reached"] else CREAM
        shake = 2.0 * np.sin(fi * 1.7) if (not g["reached"] and (fi // 20) % 3 == 0) else 0.0
        self.lock(lx + 0.012 + shake / W_PX, gy + 0.002, 26, g["reached"], GOLD, a, 76)
        self.text(lx + 0.045, gy, head, size, col, alpha=a, ha="left", zorder=76, stroke=2.5)
        if g["bar"]:
            w = 0.42
            self.add(Rectangle((0.5 - w / 2, gy - 0.03), w, 0.009, fc=(1, 1, 1, 0.18 * a), ec="none", zorder=75),
                     self.ov)
            self.add(Rectangle((0.5 - w / 2, gy - 0.03), w * g["frac"], 0.009, fc=GOLD, alpha=a, ec="none",
                               zorder=75.5), self.ov)
            self.text(0.5, gy - 0.047, small, 12, "white", alpha=0.85 * a, bold=True, zorder=76, stroke=2)
        else:
            self.text(0.5, gy - 0.03, small, 12, "white", alpha=0.85 * a, bold=True, zorder=76, stroke=2)

    # ------------------------------------------------ короткий формат: ставка, HUD формата, концовка
    TEAM_COL = ((1.0, 0.36, 0.3), (0.35, 0.68, 1.0))

    def opening_overlay(self, fi):
        """Первая секунда: бой уже идёт, поверх — ставка («НА КОГО СТАВИШЬ?», VS или ставки формата)."""
        O = self.D.get("opening")
        if not O or not O["f0"] <= fi < O["f1"]:
            return
        age, left = fi - O["f0"], O["f1"] - fi
        a = min(1.0, (age + 3) / 3) * min(1.0, left / 7)
        pop = 1 + 0.18 * np.exp(-age / 3)
        self.add(Rectangle((0, 0.6), 1, 0.25, fc=(0, 0, 0, 0.42 * a), ec="none", zorder=58), self.ov)
        top = None
        if O["final"]:
            top = (self.th["text"]["final_title"] + " СЕЗОНА" + (f" {O['season']}" if O.get("season") else ""), GOLD)
        elif O["premiere"]:
            nm = O.get("theme_name")
            top = ("НОВЫЙ СЕЗОН" + (f" {O['season']}" if O.get("season") else "") + (f" · {nm.upper()}" if nm else ""),
                   self.th["accent"] if self.th["id"] else RED)
        if top:
            self.text(0.5, 0.835, top[0], 24 * min(1.0, 30 / max(len(top[0]), 1)), top[1], alpha=a, zorder=59.5)
        if O["kind"] == "versus":
            l, r = O["sides"]
            sz = float(np.clip(58 * 8 / max(len(l), len(r), 8), 30, 58))
            self.text(0.5, 0.775, l.upper(), sz * pop, self.TEAM_COL[0], alpha=a, zorder=59)
            self.text(0.5, 0.725, "VS", 46 * pop, "white", alpha=a, zorder=59)
            self.text(0.5, 0.675, r.upper(), sz * pop, self.TEAM_COL[1], alpha=a, zorder=59)
            self.text(0.5, 0.627, "на кого ставишь?", 22, CREAM, alpha=a, bold=True, zorder=59, stroke=3)
        elif O["kind"] == "stakes":
            self.text(0.5, 0.745, O["big"], 64 * pop * min(1.0, 13 / max(len(O["big"]), 1)), RED, alpha=a, zorder=59)
            self.text(0.5, 0.672, O["small"], 24 * min(1.0, 34 / max(len(O["small"]), 1)), "white", alpha=a,
                      bold=True, zorder=59, stroke=3)
        else:
            longest = max(len(x) for x in O["hook"].split("\n"))
            self.text(0.5, 0.745, O["hook"], 56 * pop * min(1.0, 13 / max(longest, 1)), RED, alpha=a, zorder=59)
            if O["sides"][0]:
                line = f"{O['sides'][0]} или {O['sides'][1]}?"
            else:
                line = O["small"]
            self.text(0.5, 0.645, line, 24 * min(1.0, 32 / max(len(line), 1)), "white", alpha=a, bold=True,
                      zorder=59, stroke=3)

    def bar(self, x, y, w, h, frac, col, a, flip=False, z=46):
        self.add(Rectangle((x, y), w, h, fc=(0, 0, 0, 0.55 * a), ec=(1, 1, 1, 0.5 * a), lw=1.5, zorder=z), self.ov)
        fw = w * float(np.clip(frac, 0, 1))
        self.add(Rectangle((x + (w - fw if flip else 0), y), fw, h, fc=col, alpha=a, ec="none", zorder=z + 0.5),
                 self.ov)

    def format_hud(self, fi, I, R):
        """Вместо «ОСТАЛОСЬ N»: у дуэли — полоски здоровья, у босса — его здоровье и толпа, у стенки — счёт."""
        D = self.D
        f = D.get("fmt", "royale")
        if f == "royale":
            return False
        outro = R.get("outro", -1)
        a = 1.0 if outro < 0 else max(0.0, 1 - outro / 12)
        if a <= 0.01:
            return True
        hp = np.clip(I["hp"], 0, None)
        if f == "duel":
            for i, (x, flip) in enumerate(((0.05, False), (0.55, True))):
                frac = float(hp[i]) if I["alive"][i] else 0.0
                col = self.TEAM_COL[i]
                self.bar(x, 0.872, 0.4, 0.024, frac, col, a, flip=flip)
                nm = self.slots[i]["name"].upper()
                self.text(x + (0.4 - 0.01 if flip else 0.01), 0.915, nm, float(np.clip(30 * 9 / max(len(nm), 9), 18, 30)),
                          col, alpha=a, ha="right" if flip else "left")
            self.text(0.5, 0.884, "VS", 34, "white", alpha=a)
            return True
        cnt = None
        for (f0, v) in D["counter"]:
            if f0 <= fi:
                cnt = v
        T = D["team"]
        live = [int(sum(1 for j in range(len(T)) if T[j] == t and I["alive"][j])) for t in (0, 1)]
        if f == "boss":
            b = D["boss_i"]
            frac = float(hp[b] / BOSS_HP) if I["alive"][b] else 0.0
            nm = "БОСС " + self.slots[b]["name"].upper()
            self.text(0.5, 0.918, nm, float(np.clip(28 * 12 / max(len(nm), 12), 18, 28)), self.TEAM_COL[0], alpha=a)
            self.bar(0.15, 0.882, 0.7, 0.022, frac, self.TEAM_COL[0], a)
            self.text(0.5, 0.845, f"ТОЛПА: {live[1]}", 30, self.TEAM_COL[1], alpha=a)
            return True
        tn = D["team_names"]
        pop = 1.0
        if cnt is not None:
            last_f = max((f0 for f0, _ in D["counter"] if f0 <= fi), default=-99)
            pop = 1 + 0.4 * np.exp(-(fi - last_f) / 4)
        self.text(0.27, 0.912, tn[0]["nom"].upper(), float(np.clip(26 * 9 / max(len(tn[0]["nom"]), 9), 16, 26)),
                  self.TEAM_COL[0], alpha=a)
        self.text(0.73, 0.912, tn[1]["nom"].upper(), float(np.clip(26 * 9 / max(len(tn[1]["nom"]), 9), 16, 26)),
                  self.TEAM_COL[1], alpha=a)
        self.text(0.5, 0.86, f"{live[0]} : {live[1]}", 60 * pop, "white", alpha=a)
        return True

    def hp_bar(self, i, I, pos, size, al, z):
        """Полоска здоровья над пауком: зелёная → жёлтая → красная."""
        hmax = BOSS_HP if (self.D.get("fmt") == "boss" and i == self.D.get("boss_i")) else 1.0
        frac = float(np.clip(I["hp"][i] / hmax, 0, 1))
        w = max(size * 3.4, 0.055 / z ** 0.3)
        h = w * 0.16
        x0, y0 = pos[0] - w / 2, pos[1] + size * 2.4 + 0.012 / z ** 0.3
        col = (0.25, 0.9, 0.35) if frac > 0.6 else (1.0, 0.8, 0.15) if frac > 0.3 else (1.0, 0.22, 0.18)
        self.add(Rectangle((x0, y0), w, h, fc=(0, 0, 0, 0.6 * al), ec=(1, 1, 1, 0.55 * al),
                           lw=max(0.6, 0.003 * self.lwz_), zorder=29))
        self.add(Rectangle((x0, y0), w * frac, h, fc=(*col, 0.95 * al), ec="none", zorder=29.5))

    def boosts_fx(self, fi, I, lwz):
        """Бусты на поле и вспышка, когда паук их схватил."""
        for (p, kind, born) in I.get("boosts") or []:
            age = max(0.0, (self.D["frames"][fi]["s"] - born))
            pop = ease(min(1.0, age / 6))
            col = matplotlib.colors.to_rgb(BOOST_COL[kind])
            r = 0.032 * (1 + 0.08 * np.sin(fi * 0.35)) * pop
            self.add(Circle(p, r * 2.2, fc=(*col, 0.18), ec="none", zorder=6))
            self.add(Circle(p, r, fc=(*col, 0.95), ec="white", lw=max(1.0, 0.004 * lwz), zorder=6.5))
            self.text(p[0], p[1], {"shawarma": "Ш", "energy": "Э", "protein": "П"}[kind],
                      float(np.clip(0.03 * lwz, 9, 26)) * pop, "white", axes=self.ax, zorder=6.6,
                      stroke=float(np.clip(0.006 * lwz, 1.5, 4)))
            nm = BOOST_NAMES[kind][0]
            self.text(p[0], p[1] - r * 2.0, nm, float(np.clip(0.022 * lwz, 8, 18)) * pop, col, axes=self.ax,
                      zorder=6.6, bold=True, stroke=float(np.clip(0.005 * lwz, 1.5, 3.5)))
        for pk in self.D.get("pickups", []):
            age = fi - pk["f"]
            if not 0 <= age < 26:
                continue
            q = age / 26
            col = BOOST_COL[pk["kind"]]
            self.add(Circle(pk["pos"], 0.03 + 0.15 * ease(q), fc="none", ec=col, alpha=0.8 * (1 - q),
                            lw=max(1.0, 0.01 * lwz * (1 - q)), zorder=14))
            nm, sub = BOOST_NAMES[pk["kind"]]
            self.text(pk["pos"][0], pk["pos"][1] + 0.06 + 0.08 * q, sub.upper(), float(np.clip(0.03 * lwz, 10, 24)),
                      col, alpha=1 - q, axes=self.ax, zorder=31)

    def cutin(self, fi):
        """Идёт вырезка со спортсменкой (низ кадра занят плашкой)."""
        F_ = self.D.get("fatality")
        return bool(F_ and F_.get("girl") is not None and F_["f0"] <= fi < F_["f1"])

    def fatality_fx(self, fi, lwz):
        """Сцена добивания: темнеет, крупный план, по низу въезжает победитель в образе спортсменки
        (src/fatal_girl.py), её снаряд прилетает в жертву — и лапы отлетают по одной. С gore — фонтаны крови,
        капли за лапами, брызги на «экран», брюшко отрывается; без gore — «соус» приёма и искры."""
        F_ = self.D.get("fatality")
        if not F_ or not F_["f0"] <= fi < F_["f1"] + 30:
            return 0.0
        age = fi - F_["f0"]
        span = F_["f1"] - F_["f0"]
        e = ease(min(1.0, age / 7)) * ease(min(1.0, max(0.0, span - age) / 8)) if age < span else 0.0
        _, _, s16 = sim.spider_geometry(F_["pos"], F_["head"], F_["size"], F_["phase"], True)
        col = np.clip(np.array(matplotlib.colors.to_rgb(F_["color"])) * 0.35, 0, 1)
        fluid = F_["fluid"] or [matplotlib.colors.to_rgb(GOLD)] * 3
        rng = np.random.default_rng(F_["victim"] * 7 + 3)
        for L in range(8):
            t0 = FATAL_LEG0 + FATAL_LEG_DT * L
            t = (age - t0) / FPS
            if t < 0 or t > 1.6:
                continue
            a, b = np.array(s16[2 * L]), np.array(s16[2 * L + 1])
            mid = a.mean(axis=0)
            out = mid - F_["pos"]
            out = out / (np.linalg.norm(out) + 1e-9)
            v = out * (0.5 + 0.3 * rng.random()) + np.array([0, 0.35])
            off = v * t + np.array([0, -1.4]) * t * t / 2
            ang = (6 + 4 * rng.random()) * t * (1 if L % 2 else -1)
            c, sn = np.cos(ang), np.sin(ang)
            Rm = np.array([[c, -sn], [sn, c]])
            segs = [[(Rm @ (q - mid)) + mid + off for q in seg] for seg in (a, b)]
            fade = min(1.0, (1.6 - t) / 0.4)
            lw_ = max(2.0, 0.012 * lwz * F_["size"] / 0.045)
            self.add(LineCollection(segs, colors=[(0, 0, 0, 0.8 * fade)], linewidths=lw_ * 1.7, capstyle="round",
                                    zorder=35.9))
            self.add(LineCollection(segs, colors=[(*np.clip(col * 2.2, 0, 1), fade)], linewidths=lw_,
                                    capstyle="round", zorder=36))
            if F_.get("gore"):                           # фонтан крови из места отрыва и капли за лапой
                if t < 0.6:
                    k = 28
                    ang2 = np.arctan2(out[1], out[0]) + rng.normal(0, 0.55, k)
                    sp = rng.uniform(0.25, 0.9, k)
                    pts = a[0] + np.c_[np.cos(ang2), np.sin(ang2)] * (sp * t)[:, None] + np.array([0, -0.9]) * t * t
                    cols = [BLOOD[j % 3] for j in range(k)]
                    self.dyn.append(self.ax.scatter(pts[:, 0], pts[:, 1], s=(0.009 * lwz) ** 2 * rng.uniform(2, 7, k),
                                                    c=cols, alpha=max(0.0, 1 - t / 0.6), linewidths=0, zorder=36.5))
                tip = segs[1][1]
                drops = np.array([tip - off * (j / 6.0) * 0.5 for j in range(1, 6)])
                self.dyn.append(self.ax.scatter(drops[:, 0], drops[:, 1], s=(0.006 * lwz) ** 2 * 3,
                                                c=[BLOOD[0]], alpha=0.8 * fade, linewidths=0, zorder=35.8))
            elif t < 0.35:                               # «соус» фирменного приёма и искры в месте отрыва
                k = 10
                ang2 = rng.uniform(0, 2 * np.pi, k)
                rr = (0.02 + 0.12 * t) * rng.uniform(0.4, 1.0, k)
                pts = a[0] + np.c_[np.cos(ang2), np.sin(ang2)] * rr[:, None]
                cols = [fluid[j % len(fluid)] for j in range(k)]
                self.dyn.append(self.ax.scatter(pts[:, 0], pts[:, 1], s=(0.006 * lwz) ** 2 * 4, c=cols,
                                                alpha=1 - t / 0.35, linewidths=0, zorder=36.5))
        if F_.get("gore"):
            ta = (age - FATAL_TEAR) / FPS                 # отрыв брюшка: фонтан из головогруди
            if 0 <= ta < 0.7:
                d_ = np.array([np.cos(F_["head"]), np.sin(F_["head"])])
                j0 = F_["pos"] - d_ * F_["size"] * 0.2
                k = 40
                ang2 = np.arctan2(-d_[1], -d_[0]) + rng.normal(0, 0.8, k)
                sp = rng.uniform(0.2, 1.1, k)
                pts = j0 + np.c_[np.cos(ang2), np.sin(ang2)] * (sp * ta)[:, None] + np.array([0, -1.0]) * ta * ta
                self.dyn.append(self.ax.scatter(pts[:, 0], pts[:, 1], s=(0.01 * lwz) ** 2 * rng.uniform(2, 8, k),
                                                c=[BLOOD[j % 3] for j in range(k)], alpha=max(0.0, 1 - ta / 0.7),
                                                linewidths=0, zorder=36.6))
        if e > 0.01:
            self.add(Rectangle((0, 0), 1, 1, fc=(0.02, 0.0, 0.02), ec="none", alpha=0.42 * e, zorder=35), self.ov)
            if F_.get("gore") and age >= FATAL_LEG0 + 2:   # кровь брызгает на «экран» (выше плашки)
                rs = np.random.default_rng(F_["victim"] + 77)
                for k_ in range(9):
                    q = min(1.0, (age - FATAL_LEG0 - 2 - 2 * k_) / 3)
                    if q <= 0:
                        continue
                    cx_, cy_ = rs.uniform(0.08, 0.92), rs.uniform(0.42, 0.88)
                    r_ = rs.uniform(0.02, 0.06) * ease(q)
                    self.add(Ellipse((cx_, cy_), 2 * r_, 2 * r_ * W_PX / H_PX * rs.uniform(0.7, 1.3), fc=BLOOD[k_ % 3],
                                     ec="none", alpha=0.7 * e, zorder=59), self.ov)
                    for _ in range(3):                     # потёки вниз
                        dx = rs.uniform(-r_ * 0.6, r_ * 0.6)
                        ln = rs.uniform(0.02, 0.07) * ease(min(1.0, (age - FATAL_LEG0 - 2 - 2 * k_) / 12))
                        self.add(Rectangle((cx_ + dx - 0.003, cy_ - ln), 0.006, ln, fc=BLOOD[1], ec="none",
                                           alpha=0.7 * e, zorder=59), self.ov)
        if F_.get("girl") is not None and age < span:     # победитель — паучиха-спортсменка (src/fatal_girl.py)
            fatal_girl.draw(self.ov, lambda a_: self.add(a_, self.ov), F_["girl"], age,
                            self.to_screen(F_["pos"]), fig_h_pt=H_PX / DPI * 72)
        if e > 0.01:
            t_hit = FATAL_LEG0 if F_.get("girl") is not None else 4
            pop = 1 + 0.5 * np.exp(-max(0, age - t_hit) / 3)
            if age >= t_hit:
                self.text(0.5, 0.74, "ПАУКОЛИТИ!", 78 * pop, RED, alpha=e, zorder=60, rot=-4)
                killer = self.D["names"].get(F_["killer"], "")
                line = f"{killer.upper()} · {F_['label']}" if F_["label"] else killer.upper()
                self.text(0.5, 0.675, line, 26 * min(1.0, 26 / max(len(line), 1)), "white", alpha=e, zorder=60)
        return e

    def manga_overlay(self, fi):
        """Финал сезона, двое в банке: скринтон, линии скорости, угрожающие «ГОГОГО» — манга-режим."""
        M = self.D.get("manga")
        if not M or M[1] is None or not M[0] <= fi < M[1]:
            return
        age, left = fi - M[0], M[1] - fi
        a = min(1.0, age / 8) * min(1.0, left / 8)
        if getattr(self, "_tone", None) is None:            # скринтон: точки, гуще к краям
            h, w = 240, 135
            yy, xx = np.mgrid[0:h, 0:w]
            r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
            cell = 6
            cy_, cx_ = (yy % cell) - cell / 2, (xx % cell) - cell / 2
            rad = np.clip(r - 0.35, 0, 1) * cell * 0.55
            dots = (np.hypot(cx_, cy_) < rad).astype(float)
            tone = np.zeros((h, w, 4))
            tone[..., 0], tone[..., 1], tone[..., 2] = 0.12, 0.0, 0.18
            tone[..., 3] = dots * 0.55
            self._tone = tone
        self.dyn.append(self.ov.imshow(self._tone, extent=(0, 1, 0, 1), origin="lower", zorder=34,
                                       alpha=a, interpolation="nearest", aspect="auto"))
        self.add(Rectangle((0, 0), 1, 1, fc=(0.55, 0.1, 0.65), ec="none", alpha=0.10 * a, zorder=34.2), self.ov)
        rng = np.random.default_rng(fi // 2)                 # линии скорости дрожат через кадр
        n = 46
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.05, 0.05, n)
        r0 = rng.uniform(0.42, 0.55, n)
        segs = [[(0.5 + r0[k] * np.cos(t) * H_PX / W_PX * 0.6, 0.5 + r0[k] * np.sin(t)),
                 (0.5 + 1.2 * np.cos(t), 0.5 + 1.2 * np.sin(t))] for k, t in enumerate(ang)]
        self.add(LineCollection(segs, colors=[(0, 0, 0, 0.55 * a)], linewidths=rng.uniform(1.5, 5.0, n),
                                zorder=34.4), self.ov)
        for k, (x, y, rot, sz) in enumerate(((0.1, 0.62, 12, 64), (0.88, 0.55, -10, 58), (0.12, 0.35, 8, 52),
                                             (0.9, 0.3, -14, 60))):
            wob = 0.008 * np.sin(fi * 0.3 + k)
            flick = 0.75 + 0.25 * np.sin(fi * 0.9 + 2 * k)
            self.text(x + wob, y + 0.01 * np.sin(fi * 0.17 + k), "ГО\nГО\nГО" if k % 2 == 0 else "ДО\nДО\nДО",
                      sz, (0.62, 0.25, 0.95), alpha=a * flick, rot=rot, zorder=58, stroke=sz * 0.22)

    def team_ring(self, i, pos, size, al):
        T = self.D.get("team")
        if T is None or T[i] < 0 or self.D.get("fmt") == "duel":
            return
        col = self.TEAM_COL[int(T[i])]
        self.add(Circle(pos, size * 2.15, fc="none", ec=(*col, 0.85 * al), lw=max(1.5, 0.006 * self.lwz_), zorder=7.5))

    def end_card(self, fi):
        """Концовка: ники угадавших, следующий бой, кнопка подписки (её жмёт паук) и замок «1000»."""
        E = self.D.get("end")
        if not E or fi < E["f0"]:
            return
        age = fi - E["f0"]
        a = ease((age + 2) / 8)
        y_top = 0.62
        self.add(FancyBboxPatch((0.05, 0.075), 0.9, y_top - 0.075, boxstyle="round,pad=0,rounding_size=0.03",
                                mutation_aspect=W_PX / H_PX, fc=(0.03, 0.03, 0.04, 0.9 * a),
                                ec=(*matplotlib.colors.to_rgb(self.th["accent"]), 0.6 * a), lw=2.5, zorder=74.5),
                 self.ov)
        if E["guess"]:
            self.text(0.5, 0.585, "УГАДАЛИ:", 26, GOLD, alpha=a, zorder=79)
            self.text(0.5, 0.548, E["guess"], 22 * min(1.0, 34 / max(len(E["guess"]), 1)), "white", alpha=a,
                      bold=True, zorder=79, stroke=3)
        else:
            self.text(0.5, 0.585, "А ТЫ УГАДАЛ?", 28, GOLD, alpha=a, zorder=79)
            self.text(0.5, 0.548, "пиши в комментах — покажем твой ник", 18, "white", alpha=a, bold=True,
                      zorder=79, stroke=3)
        self.add(Rectangle((0.15, 0.523), 0.7, 0.003, fc=(1, 1, 1, 0.35 * a), ec="none", zorder=79), self.ov)
        c = E["card"] or {}
        if c:
            self.text(0.5, 0.494, c.get("head", ""), 19, CREAM, alpha=a, bold=True, zorder=79, stroke=3)
            line = c.get("line", "")
            sz = 40 * min(1.0, 19 / max(len(line), 1))
            pop = 1 + 0.12 * np.exp(-max(0, age - 4) / 4)
            self.text(0.5, 0.455, line, sz * pop, RED, alpha=a, zorder=79)
            self.text(0.5, 0.417, c.get("q", ""), 18 * min(1.0, 38 / max(len(c.get("q", "")), 1)), "white",
                      alpha=a, bold=True, zorder=79, stroke=3)
        # кнопка «ПОДПИСАТЬСЯ» и замок — как раньше, но ниже и компактнее
        pressed = fi >= E["press"]
        pa = fi - E["press"]
        lines = E["sub"]
        title, sub_line = lines["after" if pressed else "before"]
        self.text(0.5, 0.372, title, 24 * min(1.0, 21 / max(len(title), 1)), GOLD, alpha=a, zorder=79)
        self.text(0.5, 0.343, sub_line, 15, "white", alpha=a, bold=True, zorder=79, stroke=3)
        pop = 1 + (0.22 * np.exp(-pa / 4) * np.cos(pa * 0.7) if pressed else 0.0)
        bw, bh, by = 0.5 * pop, 0.045 * pop, 0.288
        fc = (0.24, 0.24, 0.26) if pressed else (0.86, 0.1, 0.1)
        self.add(FancyBboxPatch((0.5 - bw / 2, by - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.0225",
                                mutation_aspect=W_PX / H_PX, fc=fc, ec="white", lw=2.5, alpha=a, zorder=75), self.ov)
        if pressed:
            self.text(0.5 - 0.02, by, "ПОДПИСАН ✓", 22 * pop, (0.85, 0.85, 0.85), alpha=a, zorder=76, stroke=0.01)
            ring = 26 * np.sin(pa * 0.9) * np.exp(-pa / 12)
            self.bell(0.5 + bw / 2 - 0.05, by + 0.002, 32 * pop, ring, a, 77)
            self.burst(0.5 + 0.17, by + bh / 2, pa, "white", n=9, r0=24, r1=80)
        else:
            self.text(0.5, by, "ПОДПИСАТЬСЯ", 23, "white", alpha=a, zorder=76, stroke=0.01)
        if fi < E["press"] + 40:
            self.dangle(0.5 + 0.17, 0.52, E["f0"] - 2, E["press"], fi, by + bh / 2 + 0.005, s=28, al=a)
        g = self.D["goal"]
        head, small = cta.goal_lines(g)
        gy = 0.215
        size = 15 * min(1.0, 34 / max(len(head), 1))
        wt = self.text_w(head, size)
        lx = 0.5 - (wt + 0.045) / 2
        col = GOLD if g["reached"] else CREAM
        self.lock(lx + 0.012, gy + 0.002, 24, g["reached"], GOLD, a, 76)
        self.text(lx + 0.045, gy, head, size, col, alpha=a, ha="left", zorder=76, stroke=2.5)
        if g["bar"]:
            w = 0.42
            self.add(Rectangle((0.5 - w / 2, gy - 0.03), w, 0.009, fc=(1, 1, 1, 0.18 * a), ec="none", zorder=75),
                     self.ov)
            self.add(Rectangle((0.5 - w / 2, gy - 0.03), w * g["frac"], 0.009, fc=GOLD, alpha=a, ec="none",
                               zorder=75.5), self.ov)
            self.text(0.5, gy - 0.047, small, 12, "white", alpha=0.85 * a, bold=True, zorder=76, stroke=2)
        else:
            self.text(0.5, gy - 0.03, small, 12, "white", alpha=0.85 * a, bold=True, zorder=76, stroke=2)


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
        ppw = W_PX / (2 * VIEW_W / z)
        lwz = ppw * 72 / DPI
        self.lwz_ = lwz

        self.rim.set_linewidth(0.012 * lwz)
        self.rim_outer.set_linewidth(0.03 * lwz)
        self.rim_shadow.set_linewidth(0.03 * lwz)
        self.rim_hl.set_linewidth(0.012 * lwz)
        self.rim_hl2.set_linewidth(0.008 * lwz)

        I = interp(S, R["s"])
        champ = D["champ"]
        outro = R.get("outro", -1)

        if len(R["str_"]):
            self.dyn.append(ax.scatter(R["stp"][:, 0], R["stp"][:, 1], s=(2 * R["str_"] * lwz) ** 2,
                                       c=R["stc"], alpha=0.45, linewidths=0, zorder=3))
        if outro >= 0:
            ra = min(1, max(0, (outro - 18) / 25))
            if ra > 0:
                c = I["pos"][champ]
                for k in range(12):
                    th = k * 30 + fi * 0.6
                    self.add(Wedge(c, 1.2, th, th + 9, fc=GOLD, ec="none", alpha=0.07 * ra, zorder=4))
                self.add(Circle(c, I["size"][champ] * (3.2 + 0.3 * np.sin(fi / 5)), fc=GOLD,
                                ec="none", alpha=0.22 * ra, zorder=5))
        for (f0, p, lvl) in D["shocks"]:
            age = fi - f0
            if 0 <= age < 16:
                q = age / 16
                r = 0.05 + (0.25 + 0.25 * lvl) * ease(q)
                self.add(Circle(p, r, fc="none", ec="white" if lvl else GOLD, alpha=0.7 * (1 - q),
                                lw=(0.012 + 0.008 * lvl) * lwz * (1 - q), zorder=6))

        segs, cols, lws = [], [], []
        for i in range(N):
            self.spider(i, I, R, lwz, z, fi, segs, cols, lws)
        if segs:
            self.add(LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", zorder=9))
        if len(R["pr"]):
            rgba = np.c_[R["pc"], 0.25 + 0.75 * R["pa"]]
            self.dyn.append(ax.scatter(R["pp"][:, 0], R["pp"][:, 1], s=(2 * R["pr"] * lwz) ** 2,
                                       c=rgba, linewidths=0, zorder=13))

        F_ = D.get("fatality")
        if F_ and F_.get("gore") and fi >= F_["f0"]:      # лужа крови под жертвой — до конца ролика
            q = ease(min(1.0, (fi - F_["f0"]) / 40))
            for k_, (dx, dy, rr) in enumerate(((0, 0, 3.2), (1.5, -1.0, 1.9), (-1.7, 0.8, 1.6), (0.6, 1.8, 1.3))):
                c_ = F_["pos"] + np.array([dx, dy]) * F_["size"]
                self.add(Ellipse(c_, 2 * rr * F_["size"] * q, 1.6 * rr * F_["size"] * q, fc=BLOOD[1 if k_ else 0],
                                 ec="none", alpha=0.85, zorder=6.8))
        self.boosts_fx(fi, I, lwz)
        self.fatality_fx(fi, lwz)
        self.lid(fi, z, lwz)
        self.finishers(fi, I, lwz, z)
        self.comics(fi)
        self.final_lights(fi, I)
        self.fireworks(fi)

        # ---------------- HUD ----------------
        lb = 0.065 * R["letter"]
        if lb > 0.002:
            self.add(Rectangle((0, 1 - lb), 1, lb, fc="black", ec="none", zorder=40), ov)
            self.add(Rectangle((0, 0), 1, lb, fc="black", ec="none", zorder=40), ov)
        self.logo(0.06, 0.965, scale=1.0, alpha=0.9, sub=EP.get("label", ""))

        cnt, cf = None, 0
        hud = self.format_hud(fi, I, R)
        for (f0, v) in D["counter"]:
            if f0 <= fi:
                cnt, cf = v, f0
        if cnt is not None and not hud:
            pop = 1 + 0.55 * np.exp(-(fi - cf) / 4)
            ccol = GOLD if cnt == 1 else RED if cnt <= 3 else "white"
            self.text(0.5, 0.952, "ОСТАЛОСЬ", 19, (1, 1, 1), alpha=0.75, bold=True)
            self.text(0.5, 0.902, str(cnt), 74 * pop, ccol)
        if R["mode"] == "sim" and outro < 0 and not hud:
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
            base *= min(1.0, (9 if active["big"] else 15) / max(longest, 1))
            two = "\n" in active["text"]
            ym = 0.78 if two else 0.765
            self.text(0.5, ym, active["text"], base * sc_, active["color"], alpha=a)
            if active["sub"]:
                ys = ym - (0.072 if two else 0.05) - (0.015 if active["big"] else 0)
                self.text(0.5, ys, active["sub"], 27 * min(1.0, 34 / max(len(active["sub"]), 1)), "white",
                          alpha=a * min(1, age / 6), bold=True)

        rules_on = D["rules"] is not None and D["rules"][0] <= fi < D["rules"][1]
        shown = [] if self.cutin(fi) else [e for e in D["feed"] if 0 <= fi - e[0] < 120][-(1 if rules_on else 3):]
        for k, (f0, txt, _hl, _kl) in enumerate(reversed(shown)):
            age = fi - f0
            a = min(1, age / 4) * min(1, (120 - age) / 25)
            self.text(0.5, 0.215 - 0.034 * k, txt, 22 if k == 0 else 18,
                      "white", alpha=a * (1 - 0.25 * k), bold=True)

        self.rules(fi)
        self.like_cta(fi)

        if R.get("vs", 0) > 0.01:
            a, age = R["vs"], R["vs_age"]
            e = ease(age / 10)
            left, right = D["vs_pair"]                 # стороны — монеткой, цвета не про исход
            c_l, c_r = (1, 0.42, 0.36), (0.45, 0.76, 1)
            self.add(Rectangle((0, 0.385), 1, 0.23, fc="black", ec="none", alpha=0.72 * a, zorder=55), ov)
            self.add(Rectangle((0, 0.385), 1, 0.004, fc=c_r, alpha=a, zorder=56), ov)
            self.add(Rectangle((0, 0.611), 1, 0.004, fc=c_l, alpha=a, zorder=56), ov)
            for (i, xc, col, sgn) in ((left, 0.25, c_l, -1), (right, 0.75, c_r, 1)):
                kk = sum(1 for f in D["feed"] if f[0] <= fi and f[3] == i)
                nm = D["names"][i].upper()
                x = xc + sgn * 0.5 * (1 - e)
                self.text(x, 0.535, nm, float(np.clip(46 * 7 / max(len(nm), 7), 24, 46)), col, alpha=a)
                self.text(x, 0.48, f"в меню: {kk}", 22, "white", alpha=a, bold=True)
                self.text(x, 0.445, "«" + self.slots[i].get("tag", "") + "»", 13, CREAM, alpha=a * 0.9,
                          bold=True, stroke=2)
            self.text(0.5, 0.505, "VS", 84 * (1 + 0.8 * np.exp(-age / 3)), RED, alpha=a)
            if D.get("kind") == "final":
                self.crown_icon(0.5, 0.572, 30 * e + 1, a, 57)

        fl, flc = 0.0, "white"
        for (f0, c, strength) in D["flashes"]:
            age = fi - f0
            if 0 <= age < 20:
                v = strength * np.exp(-age / 3.5)
                if v > fl:
                    fl, flc = v, c
        if fl > 0.01:
            self.add(Rectangle((0, 0), 1, 1, fc=flc, ec="none", alpha=min(fl, 0.9), zorder=70), ov)

        self.manga_overlay(fi)
        self.opening_overlay(fi)
        self.opener_final(fi)
        self.opener_premiere(fi)
        self.badge(fi)
        self.bracket(fi)
        self.end_card(fi)
        self.confetti(fi)
        self.gold_frame(fi)
        self.theme_overlay(fi)

        fade = 0.0
        if not D.get("loop"):                         # старые ролики: из чёрного и в чёрное
            if fi < 6:
                fade = 1 - fi / 6
            tail = D["total"] - fi
            if tail < 20:
                fade = max(fade, 1 - tail / 20)
        if fade > 0.01:
            self.add(Rectangle((0, 0), 1, 1, fc="black", ec="none", alpha=fade, zorder=80), ov)

    # ------------------------------------------------ события сезона: премьера и финал
    def pxp(self, pts):
        """Точки в пикселях кадра → координаты оверлея."""
        a = np.asarray(pts, float)
        return np.c_[a[:, 0] / W_PX, a[:, 1] / H_PX]

    def ell(self, cx, cy, r_px, fc, al=1.0, z=60, ec="none", lw=0):
        return self.add(Ellipse((cx, cy), 2 * r_px / W_PX, 2 * r_px / H_PX, fc=fc, ec=ec, lw=lw,
                                alpha=al, zorder=z), self.ov)

    def crown_icon(self, cx, cy, r, al=1.0, z=66):
        """Корона-значок (вид спереди) в координатах оверлея, r — полуширина в пикселях."""
        C = np.array([cx * W_PX, cy * H_PX])
        body = np.array([(-1, -0.55), (1, -0.55), (1, 0.55), (0.5, 0.02), (0, 0.8), (-0.5, 0.02), (-1, 0.55)])
        dark = (0.35, 0.22, 0.02)
        self.add(Polygon(self.pxp(C + body * r), closed=True, fc=GOLD, ec=dark, lw=max(1.5, r / 22),
                         alpha=al, zorder=z), self.ov)
        band = np.array([(-1, -0.55), (1, -0.55), (1, -0.25), (-1, -0.25)])
        self.add(Polygon(self.pxp(C + band * r), closed=True, fc="#e5a21c", ec=dark, lw=max(1.0, r / 30),
                         alpha=al, zorder=z + 0.1), self.ov)
        for (x, y, rr, c) in ((-1, 0.55, 0.15, CREAM), (0, 0.8, 0.17, RED), (1, 0.55, 0.15, CREAM),
                              (-0.5, -0.4, 0.1, RED), (0, -0.4, 0.1, BLUE), (0.5, -0.4, 0.1, RED)):
            self.ell(cx + x * r / W_PX, cy + y * r / H_PX, rr * r, c, al, z + 0.2, ec=dark, lw=max(0.8, r / 40))

    def rays(self, cx, cy, n, rot, al, color, z=64):
        C = np.array([cx * W_PX, cy * H_PX])
        dl = np.pi / n * 0.45
        tris = []
        for k in range(n):
            a = 2 * np.pi * k / n + rot
            tris.append(self.pxp([C, C + 1700 * np.array([np.cos(a - dl), np.sin(a - dl)]),
                                  C + 1700 * np.array([np.cos(a + dl), np.sin(a + dl)])]))
        self.add(PolyCollection(tris, facecolors=[color], edgecolors="none", alpha=al, zorder=z), self.ov)

    def beam(self, origin, target, half_w, al, z=39):
        """Луч прожектора из угла кадра в точку (оверлей); мягкий край — три слоя."""
        O = np.array([origin[0] * W_PX, origin[1] * H_PX])
        T = np.array([target[0] * W_PX, target[1] * H_PX])
        d = T - O
        L = float(np.hypot(*d)) + 1e-6
        u = d / L
        nrm = np.array([-u[1], u[0]])
        far = O + u * L * 1.3
        for wk, ak in ((1.0, 0.3), (0.65, 0.35), (0.35, 0.45)):
            poly = [O + nrm * half_w * 0.06, far + nrm * half_w * 1.3 * wk, far - nrm * half_w * 1.3 * wk,
                    O - nrm * half_w * 0.06]
            self.add(Polygon(self.pxp(poly), closed=True, fc=(1, 0.95, 0.78), ec="none", alpha=al * ak,
                             zorder=z), self.ov)
        self.add(Ellipse(target, 1.6 * half_w / W_PX, 0.9 * half_w / H_PX, fc=(1, 0.93, 0.7), ec="none",
                         alpha=al * 0.5, zorder=z), self.ov)

    def confetti(self, fi):
        for (f0, seed) in self.D.get("confetti", []):
            age = fi - f0
            if age < 0:
                continue
            r = np.random.default_rng(seed)
            n = 140
            x0, y0 = r.uniform(0, 1, n), r.uniform(1.02, 1.8, n)
            vy, amp = r.uniform(0.006, 0.012, n), r.uniform(0.006, 0.025, n)
            fq, ph, spin = r.uniform(0.08, 0.2, n), r.uniform(0, 6.3, n), r.uniform(0.15, 0.45, n)
            ang0, w, h = r.uniform(0, 3.14, n), r.uniform(11, 19, n), r.uniform(6, 10, n)
            pal = [matplotlib.colors.to_rgb(c) for c in (GOLD, RED, CREAM, "#ffffff", "#ffb02e", BLUE)]
            cols = np.array([pal[k] for k in r.integers(0, len(pal), n)])
            y = y0 - vy * age
            x = x0 + amp * np.sin(fq * age + ph)
            on = (y > -0.03) & (y < 1.03)
            if not on.any():
                continue
            flip = np.abs(np.cos(spin * age + ph)) * 0.85 + 0.15
            ang = ang0 + 0.06 * age
            polys = []
            for k in np.flatnonzero(on):
                ca, sa = np.cos(ang[k]), np.sin(ang[k])
                hw, hh = w[k] / 2 * flip[k], h[k] / 2
                c = np.array([x[k] * W_PX, y[k] * H_PX])
                pts = [c + np.array([ca * px_ - sa * py_, sa * px_ + ca * py_])
                       for px_, py_ in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
                polys.append(self.pxp(pts))
            shade = (0.75 + 0.25 * flip[on])[:, None]
            self.add(PolyCollection(polys, facecolors=np.c_[cols[on] * shade, np.full(on.sum(), 0.95)],
                                    edgecolors="none", zorder=77), self.ov)

    def fireworks(self, fi):
        for (f0, (cx, cy), color, seed) in self.D.get("fireworks", []):
            age = fi - f0
            if not 0 <= age < 36:
                continue
            r = np.random.default_rng(seed)
            n = 56
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + r.uniform(-0.05, 0.05, n)
            spd = r.uniform(0.75, 1.0, n) * 330
            base = np.array(matplotlib.colors.to_rgb(color))
            hot = np.clip(base * 0.4 + 0.6, 0, 1)

            def at(a):
                rad = spd * (1 - np.exp(-max(a, 0) / 6.0))
                return np.c_[cx * W_PX + rad * np.cos(ang), cy * H_PX + rad * np.sin(ang) - 0.25 * max(a, 0) ** 2]

            if age < 6:
                self.ell(cx, cy, 110 * (1 - age / 6) + 25, (1, 0.97, 0.88), 0.85 * (1 - age / 6), 50)
            fade = max(0.0, 1 - age / 32)
            head, tail = at(age), at(age - 5)
            segs = [self.pxp([tail[k], head[k]]) for k in range(n)]
            self.add(LineCollection(segs, colors=[(*base, 0.75 * fade)], linewidths=4.5, capstyle="round",
                                    zorder=50), self.ov)
            twinkle = 0.6 + 0.4 * np.sin(age * 1.7 + np.arange(n))
            self.dyn.append(self.ov.scatter(head[:, 0] / W_PX, head[:, 1] / H_PX, s=11 ** 2,
                                            c=np.c_[np.repeat(hot[None], n, 0), fade * twinkle],
                                            linewidths=0, zorder=50.5))

    def lid(self, fi, z, lwz):
        """Премьера сезона: новая крышка «СЕЗОН N» падает на банку, откручивается и слетает."""
        if self.D.get("kind") != "premiere":
            return
        t = fi / FPS
        if t > LID["pop"] + 0.4:
            return
        th, TX = self.th, self.th["text"]
        col = np.array(matplotlib.colors.to_rgb(th["accent"] if th["id"] else RED))
        dark = np.clip(col * 0.42, 0, 1)
        if t < LID["slam"]:
            e = ease(t / LID["slam"])
            sc, al, dy = 1.7 - 0.7 * e, min(1.0, 0.2 + e), 0.0
        else:
            sc, al, dy = 1.0, 1.0, 0.0
        ang = 110.0 * ease_io((t - LID["twist"]) / (LID["pop"] - LID["twist"] - 0.03))
        if t >= LID["pop"]:
            q = ease((t - LID["pop"]) / 0.38)
            sc, al, dy = 1 + 0.7 * q, 1 - q, 1.1 * q
        if al <= 0.01:
            return
        C = np.array([0.0, dy])
        R = 1.07 * sc
        ax = self.ax
        sh = 0.05 + 0.3 * (sc - 1)
        self.add(Circle(C + np.array([sh * 0.6, -sh]), R, fc="black", ec="none", alpha=0.4 * al, zorder=24))
        self.add(Circle(C, R, fc=np.clip(col * 0.8, 0, 1), ec=dark, lw=0.014 * lwz, alpha=al, zorder=25))
        self.add(Circle(C, R * 0.9, fc=col, ec=dark, lw=0.008 * lwz, alpha=al, zorder=25.1))
        self.add(Circle(C, R * 0.78, fc=np.clip(col * 1.08 + 0.03, 0, 1), ec=np.clip(col * 0.6, 0, 1),
                        lw=0.008 * lwz, alpha=al, zorder=25.2))
        self.add(Circle(C, R * 0.84, fc="none", ec=GOLD, lw=0.012 * lwz, alpha=0.9 * al, zorder=25.3))
        a0 = np.radians(ang)
        ticks = [[C + R * 0.93 * np.array([np.cos(a0 + a), np.sin(a0 + a)]),
                  C + R * 0.995 * np.array([np.cos(a0 + a), np.sin(a0 + a)])]
                 for a in np.linspace(0, 2 * np.pi, 96, endpoint=False)]
        self.add(LineCollection(ticks, colors=[(*dark, 0.55 * al)], linewidths=0.006 * lwz, zorder=25.4))
        self.add(Arc(C, 2 * R * 0.955, 2 * R * 0.955, theta1=105, theta2=160, ec=(1, 1, 1, 0.5 * al),
                     lw=0.02 * lwz, zorder=25.5))
        self.add(Ellipse(C + np.array([-0.32, 0.42]) * R, 0.75 * R, 0.28 * R, angle=35, fc="white", ec="none",
                         alpha=0.13 * al, zorder=25.5))

        def rp(x, y):
            v = np.array([x, y]) * R
            return C + np.array([v[0] * np.cos(a0) - v[1] * np.sin(a0), v[0] * np.sin(a0) + v[1] * np.cos(a0)])

        k = z * sc
        n = self.D["bk"]["season"] if self.D.get("bk") else ""
        num_c = "white" if th["id"] else GOLD
        p = rp(0, 0.43)
        self.text(p[0], p[1], "СЕЗОН", 44 * k, CREAM, alpha=al, axes=ax, zorder=26, rot=ang, anchor=True,
                  stroke=8 * k)
        p = rp(0, -0.04)
        self.text(p[0], p[1], str(n), 230 * k, num_c, alpha=al, axes=ax, zorder=26, rot=ang, anchor=True,
                  stroke=26 * k)
        bottom = th["name"].upper() if th["id"] else BRAND
        p = rp(0, -0.5)
        self.text(p[0], p[1], bottom, (30 if len(bottom) <= 10 else 24) * k, CREAM, alpha=al, axes=ax, zorder=26,
                  rot=ang, anchor=True, stroke=6 * k)

    def opener_premiere(self, fi):
        """Подписи над и под крышкой: «НОВЫЙ СЕЗОН», тема сезона, действующий чемпион."""
        if self.D.get("kind") != "premiere":
            return
        t = fi / FPS
        t0, t1 = LID["slam"] + 0.03, LID["pop"] + 0.3
        if not t0 <= t < t1:
            return
        TX, th = self.th["text"], self.th
        a = min(1, (t - t0) / 0.12) * min(1, (t1 - t) / 0.2)
        pop = 1 + 0.35 * np.exp(-(t - t0) * 12)
        self.text(0.5, 0.885, TX["premiere_title"], 64 * pop, GOLD, alpha=a, zorder=66)
        if th["id"]:
            nm = th["name"].upper()
            self.text(0.5, 0.832, nm, 46, th["accent"], alpha=a, zorder=66)
            if th.get("icon"):
                for sx in (-1, 1):
                    for a_ in look.icon(th["icon"], 0.5 + sx * (0.06 + 0.024 * len(nm)), 0.832, 34, W_PX, H_PX,
                                        al=a, z=66):
                        self.add(a_, self.ov)
            self.text(0.5, 0.797, TX["premiere_sub"], 20, "white", alpha=a, bold=True, zorder=66, stroke=3)
        else:
            self.text(0.5, 0.835, TX["premiere_sub"], 24, "white", alpha=a, bold=True, zorder=66, stroke=4)
        champ = EP.get("prev_champ")
        if champ and t > t0 + 0.25:
            b = a * min(1, (t - t0 - 0.25) / 0.15)
            self.crown_icon(0.5, 0.168, 26, b, 66)
            self.text(0.5, 0.128, f"действующий чемпион — {champ}", 24, CREAM, alpha=b, bold=True, zorder=66,
                      stroke=4)

    def opener_final(self, fi):
        """Финал сезона: темнота, прожекторы, золотые лучи, корона, «ФИНАЛ» под фанфары."""
        op = self.D.get("opener")
        if self.D.get("kind") != "final" or not op or fi >= op[1]:
            return
        t = fi / FPS
        end = op[1] / FPS
        a = min(1, (end - t) / 0.3)
        TX = self.th["text"]
        self.add(Rectangle((0, 0), 1, 1, fc=(0.02, 0.015, 0.0), ec="none", alpha=0.7 * a, zorder=58), self.ov)
        self.rays(0.5, 0.6, 18, t * 0.35, 0.11 * a, GOLD, z=58.5)
        for k, (ox, ph) in enumerate(((-0.02, 0.0), (1.02, 2.2))):
            tx = 0.5 + 0.28 * np.sin(t * 2.6 + ph)
            self.beam((ox, 1.02), (tx, 0.42 + 0.06 * np.cos(t * 1.9 + ph)), 120, 0.16 * a, z=59)
        s0 = FIN["slam"]
        if t >= 0.08:
            e = bounce((t - 0.08) / 0.3)
            self.crown_icon(0.5, 0.79 + 0.12 * (1 - e), 74, a, 66)
        if t >= 0.12:
            self.text(0.5, 0.692, f"СЕЗОН {self.D['bk']['season'] if self.D.get('bk') else ''}".strip(), 40,
                      "white", alpha=a * min(1, (t - 0.12) / 0.1), zorder=66)
        if t >= s0:
            q = t - s0
            sc = 1 + 1.3 * np.exp(-q * 14) + 0.06 * max(0.0, t - (end - 0.3)) / 0.3
            fs = 118 * min(1.0, 6 / max(len(TX["final_title"]), 1))
            self.text(0.5, 0.6, TX["final_title"], fs * sc, GOLD, alpha=a * min(1, q / 0.05), zorder=67,
                      stroke=fs * 0.18)
        if t >= s0 + 0.3:
            self.text(0.5, 0.515, TX["final_sub"], 30, CREAM, alpha=a * min(1, (t - s0 - 0.3) / 0.12), bold=True,
                      zorder=66, stroke=5)

    def final_lights(self, fi, I):
        """Финал: мягкие прожекторы над банкой; после финального вылета сходятся на чемпионе."""
        if self.D.get("kind") != "final":
            return
        R = self.D["frames"][fi]
        op = self.D.get("opener")
        if op and fi < op[1]:
            return
        outro = R.get("outro", -1)
        t = fi / FPS
        if outro >= 0:
            q = min(1.0, max(0.0, (outro - 20) / 20))
            if q <= 0:
                return
            tgt = self.to_screen(I["pos"][self.D["champ"]])
            br = self.D.get("bracket")
            if not (br and fi >= br[0] + 8):        # всё, кроме чемпиона, уходит в полутьму
                r_px = I["size"][self.D["champ"]] * 3.6 * W_PX / (self.ax.get_xlim()[1] - self.ax.get_xlim()[0])
                self.spot_dim(tgt[0], tgt[1], max(r_px, 150), 0.62 * q)
            for ox in (-0.02, 1.02):
                self.beam((ox, 1.02), (float(np.clip(tgt[0], 0.1, 0.9)), float(np.clip(tgt[1], 0.2, 0.8))),
                          110, 0.14 * q)
        else:
            for ox, ph in ((-0.02, 0.0), (1.02, 2.4)):
                self.beam((ox, 1.02), (0.5 + 0.3 * np.sin(t * 0.7 + ph), 0.45 + 0.1 * np.cos(t * 0.5 + ph)),
                          130, 0.05)

    def spot_dim(self, cx, cy, r_px, al, z=37):
        """Затемнение кадра с круглым «окном» света (мягкий край — три слоя)."""
        C = np.array([cx * W_PX, cy * H_PX])
        outer = [(-0.1, -0.1), (1.1, -0.1), (1.1, 1.1), (-0.1, 1.1), (-0.1, -0.1)]
        for rr in (1.0, 1.3, 1.7):
            ang = np.linspace(0, 2 * np.pi, 72)[::-1]
            hole = self.pxp(np.c_[C[0] + r_px * rr * np.cos(ang), C[1] + r_px * rr * np.sin(ang)])
            verts = np.r_[outer, hole, hole[:1]]
            codes = ([MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
                     + [MPath.MOVETO] + [MPath.LINETO] * (len(hole) - 1) + [MPath.CLOSEPOLY])
            self.add(PathPatch(MPath(verts, codes), fc=(0.02, 0.015, 0.0), ec="none", alpha=al / 3, zorder=z),
                     self.ov)

    def badge(self, fi):
        """Плашка события в правом верхнем углу: «ФИНАЛ» (золото, корона) или «НОВЫЙ СЕЗОН»."""
        kind = self.D.get("kind")
        if kind not in ("final", "premiere"):
            return
        op = self.D.get("opener")
        f0 = op[1] if op else 0
        if fi < f0:
            return
        br = self.D.get("bracket")
        if br and fi >= br[0]:
            return
        age = fi - f0
        e = ease(age / 8)
        pop = 1 + 0.25 * np.exp(-age / 4)
        cx, cy = 0.845 + 0.2 * (1 - e), 0.962
        if "score" in self.th["overlay"]:             # угол занят аркадным счётом (8 бит) — плашка под ним
            cy = 0.912
        if kind == "final":
            label, fc, tc, w = self.th["text"]["final_title"], GOLD, "#1c1204", 0.2
        else:
            label = self.th["text"]["premiere_badge"]
            fc, tc, w = (self.th["accent"] if self.th["id"] else RED), "white", 0.235
        w *= pop
        h = 0.032 * pop
        self.add(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.016",
                                mutation_aspect=W_PX / H_PX, fc=fc, ec=(0, 0, 0, 0.9), lw=2.5, zorder=74), self.ov)
        if kind == "final":
            self.crown_icon(cx - w * 0.3, cy + 0.001, 15 * pop, 1.0, 74.5)
            self.text(cx + w * 0.1, cy, label, 21 * pop, tc, zorder=75, stroke=0.01)
        else:
            self.text(cx, cy, label, 15 * pop, tc, zorder=75, stroke=3)

    def gold_frame(self, fi):
        if self.D.get("kind") != "final":
            return
        pulse = 0.75 + 0.25 * np.sin(fi * 0.12)
        for lw, al in ((16, 0.16 * pulse), (5, 0.9)):
            self.add(Rectangle((0.004, 0.0024), 0.992, 0.9952, fc="none", ec=GOLD, lw=lw, alpha=al, zorder=79),
                     self.ov)

    def theme_overlay(self, fi):
        """Оверлеи тематического сезона: паутина, летучие мыши, сканлайны, счёт."""
        ov = self.th["overlay"]
        if "scanlines" in ov:                          # строки ЭЛТ-экрана: каждые 8 px (2 «пикселя» по 4)
            ys = (np.arange(0, H_PX, 8) + 6) / H_PX
            self.add(LineCollection([[(0, y), (1, y)] for y in ys], colors=[(0, 0, 0, 0.16)],
                                    linewidths=2 * 72 / DPI, zorder=78), self.ov)
        if "score" in ov:                              # аркадный счёт: 100 очков за каждый вылет
            left = 12
            for (f0, v) in self.D["counter"]:
                if f0 <= fi:
                    left = v
            score = max(0, 12 - left) * 100 if fi >= self.D["intro_t"] * FPS else 0
            self.text(0.9, 0.968, "SCORE", 13, self.th["accent"], alpha=0.95, zorder=61, stroke=3)
            self.text(0.9, 0.948, f"{score:06d}", 17, "white", alpha=0.95, zorder=61, stroke=3)
        if "filmstrip" in ov:                          # киноплёнка по бокам кадра, перфорация «едет» вниз
            sw, hole_h, pitch = 30 / W_PX, 22 / H_PX, 58 / H_PX
            off = (fi * 6 / H_PX) % pitch
            holes = []
            for x0 in (0.0, 1 - sw):
                self.add(Rectangle((x0, 0), sw, 1, fc=(0.02, 0.02, 0.025, 0.62), ec="none", zorder=77), self.ov)
                y = -pitch + off
                while y < 1:
                    holes.append([(x0 + sw * 0.25, y), (x0 + sw * 0.75, y), (x0 + sw * 0.75, y + hole_h),
                                  (x0 + sw * 0.25, y + hole_h)])
                    y += pitch
            self.add(PolyCollection(holes, facecolors=[(0.96, 0.93, 0.85, 0.55)], edgecolors="none", zorder=77.5),
                     self.ov)
        if "rec" in ov and fi >= 6:                    # индикатор записи камеры и тайм-код под логотипом
            sec = fi / FPS
            if (fi // 15) % 2 == 0:
                self.add(Ellipse((0.06, 0.93), 20 / W_PX, 20 / H_PX, fc=(1.0, 0.16, 0.2), ec="none", zorder=61),
                         self.ov)
            self.text(0.078, 0.93, "REC", 13, "white", alpha=0.95, zorder=61, stroke=3, ha="left")
            tc = f"00:{int(sec // 60):02d}:{int(sec % 60):02d}:{fi % FPS:02d}"
            self.text(0.152, 0.93, tc, 12, "white", alpha=0.85, bold=True, zorder=61, stroke=3, ha="left")
        if "halftone" in ov:                           # манга-скринтон: точки по нижним углам
            if not hasattr(self, "_tone"):
                pts, rs = [], []
                for (cx0, dx) in ((0.0, 1), (1.0, -1)):
                    for i in range(14):
                        for j in range(9):
                            x, y = cx0 + dx * (i + 0.5 * (j % 2)) * 0.026, 0.004 + j * 0.0146
                            r = max(0.0, 1 - np.hypot(i / 13, j / 8.5)) * 7.5
                            if r > 0.6:
                                pts.append((x, y))
                                rs.append(r)
                self._tone = (np.array(pts), np.array(rs))
            pts, rs = self._tone
            self.dyn.append(self.ov.scatter(pts[:, 0], pts[:, 1], s=(2 * rs * 72 / DPI) ** 2,
                                            c=[matplotlib.colors.to_rgba(self.th["accent"], 0.45)],
                                            linewidths=0, zorder=41))
        if "petals" in ov:                             # лепестки сакуры падают через кадр
            for k in range(9):
                period = 170 + 23 * k
                t = ((fi + 61 * k) % period) / period
                x = (0.08 + 0.105 * k + 0.07 * np.sin(t * 6 + k)) % 1.0
                y = 1.04 - 1.1 * t
                for a_ in look.petal_shape(x, y, 34 - 2 * (k % 4), fi * 0.05 + k, W_PX, H_PX, al=0.85, z=41.5):
                    self.add(a_, self.ov)
        if "cobwebs" in ov:
            for corner, sz in (((1, 1), 230), ((0, 0), 260), ((1, 0), 200)):
                for a_ in look.cobweb(corner, sz, W_PX, H_PX, al=0.38, z=41):
                    self.add(a_, self.ov)
        if "bats" in ov:
            for k in range(3):
                period = 150 + 40 * k                         # кадров на пролёт
                t = ((fi + 57 * k) % (period * 2)) / period    # пролёт, затем пауза
                if t > 1:
                    continue
                x = -0.15 + 1.3 * t if k % 2 == 0 else 1.15 - 1.3 * t
                y = (0.83, 0.07, 0.62)[k] + 0.025 * np.sin(t * 9 + k)
                flap = np.sin(fi * 0.9 + k * 2)
                for a_ in look.bat_shape(x, y, 70 - 12 * k, flap, W_PX, H_PX, al=0.9, z=41.5):
                    self.add(a_, self.ov)

    def frame_bytes(self, fi):
        self.draw(fi)
        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        if any(0 <= fi - f0 < 2 for f0 in self.D.get("invert") or []):      # манга: удар — негатив на 2 кадра
            buf = buf.copy()
            buf[..., :3] = 255 - buf[..., :3]
        L = self.D.get("loop") or 0
        tail = self.D["total"] - fi
        if L and tail <= L:                         # последние кадры перетекают в первый: ролик закольцован
            if getattr(self, "_first", None) is None:
                self.draw(0)
                self.fig.canvas.draw()
                self._first = np.asarray(self.fig.canvas.buffer_rgba()).astype(np.float32)
                self.draw(fi)
                self.fig.canvas.draw()
                buf = np.asarray(self.fig.canvas.buffer_rgba())
            w = ease_io(1 - (tail - 1) / L)
            buf = (buf.astype(np.float32) * (1 - w) + self._first * w).astype(np.uint8)
        return bytes(buf)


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


def loop_audio(wav: Path, seconds: float) -> None:
    """Конец звука перетекает в начало (как и картинка): повтор ролика в ленте звучит без шва."""
    from scipy.io import wavfile
    sr, x = wavfile.read(str(wav))
    n = min(int(seconds * sr), len(x) // 4)
    if n <= 0:
        return
    y = x.astype(np.float32)
    w = np.linspace(0, 1, n)[:, None] if y.ndim == 2 else np.linspace(0, 1, n)
    y[-n:] = y[-n:] * (1 - w) + y[:n] * w
    wavfile.write(str(wav), sr, np.clip(y, -32768, 32767).astype(np.int16))


# ------------------------------------------------------------------ точка входа для конвейера
def generate(episode: dict, out_path: Path, cache_dir: Path | None = None, workers: int | None = None,
             candidates: int = 8, preview: bool = False, frames: list[int] | None = None, log=print) -> dict:
    global EP, N
    EP = episode
    EP.setdefault("format", "royale")
    N = len(EP["slots"])
    assert N == formats.n_slots(EP["format"]), f"формат {EP['format']}: нужно {formats.n_slots(EP['format'])} пауков"
    EP.setdefault("target_len", formats.target_len(EP["format"], EP["params"].get("length")))
    out_path = Path(out_path)
    work = out_path.parent / (out_path.stem + "_build")
    work.mkdir(parents=True, exist_ok=True)

    log("режиссёр выбирает сид…")
    score, seed, S, kills, size0, D = direct(int(EP["seed"]), candidates, log)
    log(f"выбран сид {seed}: {D['total'] / FPS:.1f} с, финал на {D['final_t']:.1f} с")
    _G["S"], _G["D"], _G["cache"] = S, D, cache_dir
    D["voice"] = []
    if EP.get("jokes") is not None and not preview:      # комментатор + анекдот в паузах (src/jokes.py)
        try:
            J = EP["jokes"]
            when = datetime.fromisoformat(J["when"]) if J.get("when") else None
            D["voice"] = jokes.plan_v2(D, EP, used=J.get("used", ()), seed=seed, when=when)
            log("озвучка: " + (jokes.describe(D["voice"]) or "нет подходящего"))
        except Exception as e:                        # без озвучки ролик всё равно выходит
            log(f"озвучка: {e}")
            D["voice"] = []

    if preview:
        r = Renderer(S, D, cache_dir)
        picks = frames or sorted(set([0, 20, 60, D["rules"][0] + 30]
                                     + [c["f"] + 8 for c in D["caps"]]
                                     + [f[0] + 10 for f in D["fatal"]]
                                     + [c["f"] + 4 for c in D["comic"][:4]]
                                     + ([D["end"]["f0"] + 20, D["end"]["press"] + 10] if D.get("end") else [])
                                     + [D["total"] - 25, D["total"] - 4]))
        for fi in picks:
            if fi < D["total"]:
                buf = np.frombuffer(r.frame_bytes(fi), np.uint8).reshape(H_PX, W_PX, 4)
                plt.imsave(work / f"prev_{fi:04d}.png", buf[::2, ::2])
        log(f"превью: {work}")
    else:
        wav = work / "audio.wav"
        build_audio(D, str(wav), EP["params"])
        if D.get("loop"):
            loop_audio(wav, D["loop"] / FPS)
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
        if TH()["grade"]:
            vf += "," + TH()["grade"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-i", str(wav), "-vf", vf,
                        "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                        str(out_path)], check=True)
        shutil.rmtree(work, ignore_errors=True)

    slots = EP["slots"]
    champ, boss = D["champ"], D["boss"]
    W = D["win"]
    kills_by, eaten = {}, []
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
        "format": EP["format"], "qualifier": slots[champ]["id"],
        "survivors": [slots[i]["id"] for i in W["alive"]], "outcome": outcome_key(W),
        "win_team": W["win_team"], "fight_t": round(D["final_t"], 2),
        "guessed": (EP.get("guesses") or {}).get(outcome_key(W), []),
        "spotlight": None,
        "finishers": [TH()["finishers"][f[1]][0] for f in D["fatal"]],
        "voice": [{k: v[k] for k in ("id", "base", "kind", "slot", "t0", "dur")} for v in D.get("voice") or []],
    }


def demo_episode(seed=0, stage=1, theme=None, kind=None, season=2, joke=False, fmt_=None,
                 opening="bet", length="normal", guesses=None, gore=False) -> dict:
    """Пробный выпуск без лиги. fmt_ — duel / boss / team / royale (по умолчанию: финал — битва,
    отборы — по кругу дуэль, босс, стенка)."""
    import random as _random
    from .brand import STAGE_LOCATIONS
    from . import roster as rosters
    roster = rosters.active()                     # состав лиги с учётом всех запланированных ротаций
    by_id = {s["id"]: s for s in roster}
    names = {s["id"]: s["name"] for s in roster}
    final = stage > 4
    kind = kind or ("final" if final else "premiere" if stage == 1 else "qualifier")
    f = fmt_ or ("royale" if kind == "final" else formats.QUALIFIER_FORMATS[(stage - 1) % 3])
    r = _random.Random(seed)
    pool = [s["id"] for s in roster]
    r.shuffle(pool)
    if f == "royale":
        spec = formats.plan_final(pool[:4], {}, pool, r)
    else:
        spec = formats.plan(f, pool, set(), [], r)
    cost = themes.costume_map(theme, roster)
    teams = spec.get("teams") or [None] * len(spec["ids"])
    slots = [dict(by_id[sid], fan_bonus=0.0, like_bonus=0.0, costume=cost.get(sid), team=teams[k],
                  boss=sid == spec.get("boss"), crowned=k == 1) for k, sid in enumerate(spec["ids"])]
    nxt = formats.plan(formats.QUALIFIER_FORMATS[stage % 3], pool, set(spec["ids"]), [], r,
                       exclude=set(spec["ids"])) if not final else None
    LOCATIONS = themes.get(theme)["locations"]
    loc = STAGE_LOCATIONS[stage - 1]
    locs = [LOCATIONS[l]["name"] for l in STAGE_LOCATIONS]
    n = season
    big, small = formats.stakes(spec)
    return {"seed": seed, "slots": slots, "location": loc, "kind": kind, "season": n, "format": f,
            "team_names": spec.get("team_names"), "sides": formats.sides(spec, names),
            "stakes": (big, small), "matchup": formats.matchup(spec, names, by_id),
            "next_card": formats.next_card(nxt, names, n) if not final else formats.next_card(None, names, n),
            "guesses": guesses or {},
            "prev_champ": "Капча" if kind == "premiere" else None,
            "label": f"финал сезона {n}" if final else f"сезон {n} · отбор #{stage}",
            "intro_sub": small,
            "champ_sub": f"ЧЕМПИОН СЕЗОНА {n}" if final else f"ПЕРВЫЙ ФИНАЛИСТ СЕЗОНА {n}" if stage == 1
            else "ПРОХОДИТ В ФИНАЛ СЕЗОНА",
            "next_label": "Дальше — финал сезона" if stage == 4 else f"Дальше — отбор #{stage + 1}",
            "bracket": {"season": n, "stage": stage, "locations": locs[:4],
                        "qualified": ["Кэшбэк", "Душнила", "Нейронка", "Сигма"][:stage - 1] if not final
                        else ["Кэшбэк", "Душнила", "Нейронка", "Сигма"]},
            "params": {"hook": "bet", "pace": 1.0, "bpm": 140, "scale": "e_phrygian",
                       "jingle_timbre": "brass", "comic": "normal", "outro_cta": "next", "sub_cta": "spider",
                       "title_style": "format", "length": length, "opening": opening, "format": f},
            "theme": theme, "jokes": {"used": []} if joke else None, "gore": gore}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--out", default="out/demo.mp4")
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--theme", default=None, help="тема сезона, например halloween")
    ap.add_argument("--kind", default=None, choices=["premiere", "qualifier", "final"],
                    help="вид выпуска (по умолчанию: этап 1 — премьера, 5 — финал)")
    ap.add_argument("--season", type=int, default=2, help="номер сезона на заставке и в подписях")
    ap.add_argument("--joke", action="store_true", help="с озвучкой поверх ролика (нужны файлы в assets/jokes)")
    ap.add_argument("--format", default=None, choices=["duel", "boss", "team", "royale"])
    ap.add_argument("--opening", default="bet", choices=["bet", "versus", "stakes"])
    ap.add_argument("--length", default="normal", choices=["tight", "normal", "loose"])
    ap.add_argument("--gore", action="store_true", help="кровь и расчленёнка (как gore: true в config/channel.yaml)")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res = generate(demo_episode(args.seed, args.stage, args.theme, args.kind, args.season, args.joke, args.format,
                                args.opening, args.length, gore=args.gore), Path(args.out),
                   Path("cache"),
                   candidates=args.candidates, preview=args.preview)
    print(res)
