"""
Пауки в банке — агентная модель с анимацией (matplotlib).

Каждый паук — агент с параметрами:
    размер s, здоровье hp, голод h ∈ [0, 1], направление движения θ.
Сила паука:  F = s · (0.6 + h) · sqrt(hp)   — голодный злее, раненый слабее.

Поведение (на каждом шаге):
  * никого рядом            -> блуждание (случайное блуждание направления)
  * сосед в радиусе чувств R = R0·(1 + 2h²):
        голоден и не слабее  -> охота (бежит к соседу)
        слабее соседа        -> бегство
  * у стенки банки           -> бежит вдоль стенки (тигмотаксис)
  * контакт                  -> драка: урон ∝ доле силы противника
  * hp <= 0                  -> смерть; победитель съедает труп:
                                растёт, голод обнуляется, лечится.

Запуск:
    python spiders_in_jar.py                 # окно с анимацией
    python spiders_in_jar.py --n 15 --seed 7
    python spiders_in_jar.py --save spiders.gif
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

# ---------------- параметры модели ----------------
R_JAR = 1.0            # радиус банки
DT = 0.04              # шаг по времени, с
SENSE_R = 0.45         # радиус восприятия
V_WANDER = 0.12        # скорость блуждания
V_HUNT = 0.30          # скорость охоты
V_FLEE = 0.34          # скорость бегства
TURN_RATE = 6.0        # макс. скорость поворота при охоте/бегстве, рад/с
TURN_NOISE = 2.0       # шум направления при блуждании, рад/sqrt(с)
HUNGER_RATE = 0.07     # прирост голода в секунду
HUNT_THRESH = 0.35     # с какого голода паук начинает охоту
DAMAGE_K = 2.5         # интенсивность урона в драке
CONTACT_K = 1.7        # контакт при dist < CONTACT_K * (s_i + s_j)

WANDER, HUNT, FLEE, FIGHT = 0, 1, 2, 3
STATE_EDGE = {WANDER: "#3a2a1a", HUNT: "#ff8c00", FLEE: "#1e90ff", FIGHT: "#ff0000"}


def wrap(a):
    """Привести угол к (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class Jar:
    def __init__(self, n=12, seed=None):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.n = n
        r = 0.8 * R_JAR * np.sqrt(rng.random(n))
        a = 2 * np.pi * rng.random(n)
        self.pos = np.c_[r * np.cos(a), r * np.sin(a)]
        self.head = 2 * np.pi * rng.random(n)
        self.size = rng.uniform(0.025, 0.045, n)
        self.hp = np.ones(n)
        self.hunger = rng.uniform(0.0, 0.3, n)
        self.alive = np.ones(n, dtype=bool)
        self.state = np.zeros(n, dtype=int)
        self.speed = np.zeros(n)
        self.phase = 2 * np.pi * rng.random(n)   # фаза походки
        self.kills = np.zeros(n, dtype=int)
        self.t = 0.0
        self.history_t = [0.0]
        self.history_n = [n]
        self.events = []                          # (время, текст)

    # ---------------------------------------------------------------
    def strength(self):
        return self.size * (0.6 + self.hunger) * np.sqrt(np.clip(self.hp, 0, 1))

    def step(self):
        rng = self.rng
        alive_idx = np.flatnonzero(self.alive)
        if len(alive_idx) == 0:
            return

        self.hunger[alive_idx] = np.minimum(1.0, self.hunger[alive_idx] + HUNGER_RATE * DT)
        F = self.strength()

        diff = self.pos[None, :, :] - self.pos[:, None, :]       # [i, j] = pos_j - pos_i
        dist = np.linalg.norm(diff, axis=2)
        dist[~self.alive, :] = np.inf
        dist[:, ~self.alive] = np.inf
        np.fill_diagonal(dist, np.inf)

        self.state[:] = WANDER
        speed = np.full(self.n, V_WANDER)

        # --- выбор поведения ---
        for i in alive_idx:
            j = int(np.argmin(dist[i]))
            if dist[i, j] < SENSE_R * (1 + 2 * self.hunger[i] ** 2):   # голодный ищет дальше
                ang = np.arctan2(diff[i, j, 1], diff[i, j, 0])
                if self.hunger[i] > HUNT_THRESH and F[i] >= 0.85 * F[j]:
                    target, self.state[i] = ang, HUNT
                    speed[i] = V_HUNT * (0.5 + self.hunger[i])
                elif F[i] < F[j]:
                    target, self.state[i] = ang + np.pi, FLEE
                    speed[i] = V_FLEE
                else:
                    # сытый и сильный: осторожно ползёт мимо
                    self.head[i] += TURN_NOISE * np.sqrt(DT) * rng.standard_normal()
                    speed[i] = 0.5 * V_WANDER
                    continue
                d = wrap(target - self.head[i])
                self.head[i] += np.clip(d, -TURN_RATE * DT, TURN_RATE * DT)
                self.head[i] += 0.3 * np.sqrt(DT) * rng.standard_normal()
            else:
                self.head[i] += TURN_NOISE * np.sqrt(DT) * rng.standard_normal()
                # иногда паук замирает
                if rng.random() < 0.3:
                    speed[i] = 0.2 * V_WANDER

        # --- стенка банки: бег вдоль стенки ---
        r = np.linalg.norm(self.pos, axis=1)
        phi = np.arctan2(self.pos[:, 1], self.pos[:, 0])
        near = self.alive & (r > R_JAR - 3 * self.size)
        for i in np.flatnonzero(near):
            if np.cos(self.head[i] - phi[i]) > 0:          # движется наружу
                t1, t2 = phi[i] + np.pi / 2, phi[i] - np.pi / 2
                self.head[i] = t1 if abs(wrap(t1 - self.head[i])) < abs(wrap(t2 - self.head[i])) else t2

        # --- драки ---
        fighting = np.zeros(self.n, dtype=bool)
        for i in alive_idx:
            for j in alive_idx:
                if j <= i or not (self.alive[i] and self.alive[j]):
                    continue
                if dist[i, j] < CONTACT_K * (self.size[i] + self.size[j]):
                    fighting[[i, j]] = True
                    share_i = F[j] / (F[i] + F[j])           # доля силы противника
                    self.hp[i] -= DAMAGE_K * DT * share_i * rng.uniform(0.5, 1.5)
                    self.hp[j] -= DAMAGE_K * DT * (1 - share_i) * rng.uniform(0.5, 1.5)
                    self.head[i] = np.arctan2(diff[i, j, 1], diff[i, j, 0])
                    self.head[j] = self.head[i] + np.pi
                    self._resolve(i, j)
                    self._resolve(j, i)
        self.state[fighting & self.alive] = FIGHT
        speed[fighting] = 0.02

        # --- движение ---
        speed[~self.alive] = 0.0
        self.speed = speed
        self.pos += (speed * DT)[:, None] * np.c_[np.cos(self.head), np.sin(self.head)]
        r = np.linalg.norm(self.pos, axis=1)
        lim = R_JAR - self.size * 1.5
        out = r > lim
        self.pos[out] *= (lim[out] / r[out])[:, None]
        self.phase += speed * DT * 120

        self.t += DT
        n_alive = int(self.alive.sum())
        if n_alive != self.history_n[-1]:
            self.history_t.append(self.t)
            self.history_n.append(self.history_n[-1])
        self.history_t.append(self.t)
        self.history_n.append(n_alive)

    def _resolve(self, victim, killer):
        """Если жертва погибла — победитель её съедает."""
        if self.hp[victim] > 0 or not self.alive[victim]:
            return
        self.alive[victim] = False
        self.state[victim] = WANDER
        if self.alive[killer] and self.hp[killer] > 0:
            self.size[killer] = np.sqrt(self.size[killer] ** 2 + 0.5 * self.size[victim] ** 2)
            self.hunger[killer] = 0.0
            self.hp[killer] = min(1.0, self.hp[killer] + 0.5)
            self.kills[killer] += 1
            self.events.append((self.t, f"#{killer} съел #{victim}"))
        else:
            self.alive[killer] = False
            self.events.append((self.t, f"#{killer} и #{victim} убили друг друга"))


# -------------------- отрисовка паука --------------------
LEG_BASE = np.deg2rad([35, 70, 105, 145])        # углы ног от направления вперёд
TIBIA_BEND = np.deg2rad([-25, -10, 10, 25])      # изгиб «колена»


def spider_geometry(pos, head, size, phase, alive):
    """Вернуть центры брюшка/головогруди и 16 сегментов ног."""
    d = np.array([np.cos(head), np.sin(head)])
    abdomen = pos - d * size * 0.9
    ceph = pos + d * size * 0.6
    segs = []
    for side in (+1, -1):
        for k in range(4):
            if alive:
                offset = np.pi * ((k + (side < 0)) % 2)          # тетраподная походка
                swing = np.deg2rad(14) * np.sin(phase + offset)
                a1 = head + side * (LEG_BASE[k] + swing)
                a2 = a1 + side * TIBIA_BEND[k]
                L1, L2 = 1.4 * size, 1.8 * size
            else:                                                  # мёртвый: ноги поджаты
                a1 = head + side * LEG_BASE[k]
                a2 = a1 + side * np.deg2rad(150)
                L1, L2 = 0.9 * size, 0.7 * size
            knee = ceph + L1 * np.array([np.cos(a1), np.sin(a1)])
            foot = knee + L2 * np.array([np.cos(a2), np.sin(a2)])
            segs += [[ceph, knee], [knee, foot]]
    return abdomen, ceph, segs


# -------------------- анимация --------------------
def run(n=12, seed=3, frames=600, substeps=2, save=None, fps=30):
    jar = Jar(n, seed)
    palette = plt.cm.copper(np.linspace(0.15, 0.75, n))

    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_axes([0.02, 0.05, 0.56, 0.9])
    ax2 = fig.add_axes([0.65, 0.55, 0.32, 0.35])
    ax3 = fig.add_axes([0.65, 0.08, 0.32, 0.38])
    ax3.axis("off")

    # банка (вид сверху)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), R_JAR + 0.03, fc="none", ec="#9fb7c4", lw=8, alpha=0.6))
    ax.add_patch(Circle((0, 0), R_JAR, fc="#f3efe6", ec="#6d8796", lw=1.5))
    ax.add_patch(Circle((-0.35, 0.45), 0.25, fc="white", ec="none", alpha=0.25))   # блик стекла
    title = ax.set_title("Пауки в банке", fontsize=15)

    legs = LineCollection([], linewidths=1.2, capstyle="round", zorder=3)
    ax.add_collection(legs)
    abd_p, ceph_p = [], []
    for i in range(n):
        a = Circle((0, 0), 0.01, zorder=4, lw=1.5)
        c = Circle((0, 0), 0.01, zorder=5, lw=1.0)
        ax.add_patch(a)
        ax.add_patch(c)
        abd_p.append(a)
        ceph_p.append(c)
    timer = ax.text(-1.05, -1.05, "", fontsize=10, family="monospace")
    banner = ax.text(0, 0, "", ha="center", va="center", fontsize=18,
                     weight="bold", color="#8b0000", zorder=10,
                     bbox=dict(fc="white", ec="#8b0000", alpha=0.85, boxstyle="round"))
    banner.set_visible(False)

    # график численности
    ax2.set_title("Живых пауков", fontsize=11)
    ax2.set_xlabel("t, с")
    ax2.set_ylim(0, n + 0.5)
    ax2.grid(alpha=0.3)
    (pop_line,) = ax2.plot([], [], color="#8b4513", lw=2)

    # легенда и журнал
    for k, (lbl, st) in enumerate([("блуждает", WANDER), ("охотится", HUNT),
                                   ("убегает", FLEE), ("дерётся", FIGHT)]):
        ax3.add_patch(Circle((0.04, 0.95 - 0.09 * k), 0.025, fc="#a0522d",
                             ec=STATE_EDGE[st], lw=2.5, transform=ax3.transAxes))
        ax3.text(0.1, 0.95 - 0.09 * k, lbl, va="center", transform=ax3.transAxes, fontsize=10)
    log = ax3.text(0.0, 0.55, "", va="top", fontsize=9, family="monospace",
                   transform=ax3.transAxes)

    def update(_):
        for _ in range(substeps):
            jar.step()          # выживший продолжает бродить по банке

        segs, colors, widths = [], [], []
        for i in range(n):
            abd, ceph, s = spider_geometry(jar.pos[i], jar.head[i], jar.size[i],
                                           jar.phase[i], jar.alive[i])
            if jar.alive[i]:
                body = palette[i]
                edge = STATE_EDGE[jar.state[i]]
                leg_c = (0.18, 0.12, 0.08, 1.0)
                hp_dim = 0.4 + 0.6 * max(jar.hp[i], 0)
                body = (*(np.array(body[:3]) * hp_dim), 1.0)
                lw_e = 2.0
            else:
                body, edge, leg_c, lw_e = (0.6, 0.6, 0.6, 0.6), "#777777", (0.5, 0.5, 0.5, 0.6), 0.8
            abd_p[i].center, abd_p[i].radius = abd, jar.size[i]
            ceph_p[i].center, ceph_p[i].radius = ceph, 0.65 * jar.size[i]
            for p in (abd_p[i], ceph_p[i]):
                p.set_facecolor(body)
                p.set_edgecolor(edge)
                p.set_linewidth(lw_e)
            segs += s
            colors += [leg_c] * len(s)
            widths += [1.3 if jar.alive[i] else 0.8] * len(s)
        legs.set_segments(segs)
        legs.set_colors(colors)
        legs.set_linewidths(widths)

        n_alive = int(jar.alive.sum())
        timer.set_text(f"t = {jar.t:5.1f} с   живых: {n_alive}")
        pop_line.set_data(jar.history_t, jar.history_n)
        ax2.set_xlim(0, max(10, jar.t * 1.05))
        log.set_text("\n".join(f"{t:5.1f} с  {e}" for t, e in jar.events[-9:]))

        if n_alive == 1:
            w = int(np.flatnonzero(jar.alive)[0])
            banner.set_text(f"Остался один: #{w}\nсъел {jar.kills[w]}")
            banner.set_visible(True)
        elif n_alive == 0:
            banner.set_text("Не выжил никто")
            banner.set_visible(True)
        return [legs, *abd_p, *ceph_p, timer, pop_line, log, banner]

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    if save:
        anim.save(save, writer=PillowWriter(fps=fps), dpi=70)
        print(f"Сохранено: {save}")
    else:
        plt.show()
    return jar


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Пауки в банке")
    ap.add_argument("--n", type=int, default=12, help="число пауков")
    ap.add_argument("--seed", type=int, default=3, help="зерно генератора")
    ap.add_argument("--frames", type=int, default=600, help="число кадров")
    ap.add_argument("--save", type=str, default=None, help="сохранить в .gif")
    args = ap.parse_args()
    run(args.n, args.seed, args.frames, save=args.save)
