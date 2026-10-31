"""Превью паучих-спортсменок из сцены «ПАУКОЛИТИ!» без сборки ролика.

    python scripts/fatal_preview.py                    # лист поз всех видов спорта → out/fatal_preview/sheet.png
    python scripts/fatal_preview.py --video            # + по ролику на каждый вид спорта
    python scripts/fatal_preview.py --sport tennis --spider crush --video

Фон условный (банка и паук-жертва кружком); в настоящем ролике сцену рисует short_gen.fatality_fx.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                      # noqa: E402
import matplotlib                       # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib import font_manager     # noqa: E402
from matplotlib.patches import Circle   # noqa: E402
import matplotlib.patheffects as pe     # noqa: E402

from src import fatal_girl as fg        # noqa: E402

W_PX, H_PX = 1080, 1920
FONT = str(ROOT / "fonts" / "InterDisplay-Black.otf")
font_manager.fontManager.addfont(FONT)
FP = font_manager.FontProperties(fname=FONT)
COLORS = {"deadline": "#8b2e2e", "cashback": "#2e7d4f", "promokod": "#7a4fb0", "courier": "#d9822b",
          "neuronka": "#2a8a9a", "crush": "#c2477a", "sigma": "#2b2b33"}


class Frame:
    def __init__(self, dpi):
        self.fig = plt.figure(figsize=(W_PX / 120, H_PX / 120), dpi=dpi)
        self.fig.patch.set_facecolor("#060608")
        self.ov = self.fig.add_axes([0, 0, 1, 1])
        self.ov.axis("off")
        self.ov.set_xlim(0, 1)
        self.ov.set_ylim(0, 1)
        self.dyn = []

    def add(self, a):
        self.ov.add_artist(a)
        self.dyn.append(a)

    def text(self, x, y, s, size, color, z, rot=0):
        fp = FP.copy()
        fp.set_size(size)
        t = self.ov.text(x, y, s, fontproperties=fp, color=color, ha="center", va="center", zorder=z,
                         rotation=rot, clip_on=False)
        self.dyn.append(t)

    def clear(self):
        for a in self.dyn:
            a.remove()
        self.dyn = []

    def render(self, lk, age, victim=(0.5, 0.53)):
        self.clear()
        self.add(Circle((0.5, 0.52), 0.62, transform=self.ov.transData, fc="#3a2c22", ec="#9ab", lw=6, zorder=1))
        e = min(1.0, age / 7) * min(1.0, max(0.0, fg.SPAN - age) / 8)
        self.add(plt.Rectangle((0, 0), 1, 1, fc=(0.02, 0, 0.02), alpha=0.42 * e, zorder=35))
        if age < fg.HIT + 4:                                   # жертва (условно)
            vx, vy = victim
            for k in range(8):
                a = np.radians(20 + 45 * k)
                self.add(plt.Line2D([vx, vx + 0.08 * np.cos(a)], [vy, vy + 0.045 * np.sin(a) * 1.0],
                                    color="#3b2a20", lw=5, zorder=34))
            self.add(Circle(victim, 0.03, transform=self.ov.transData, fc="#6b5a46", ec="k", zorder=34.5))
        fg.draw(self.ov, self.add, lambda x, y, s, size, c, z, rot: self.text(x, y, s, size, c, z, rot),
                lk, age, victim)
        if age >= fg.HIT:
            pop = 1 + 0.5 * np.exp(-max(0, age - fg.HIT) / 3)
            fp = FP.copy()
            fp.set_size(78 * pop)
            t = self.ov.text(0.5, 0.74, "ПАУКОЛИТИ!", fontproperties=fp, color="#e8333a", ha="center",
                             va="center", rotation=-4, zorder=60)
            t.set_path_effects([pe.withStroke(linewidth=14, foreground="black")])
            self.dyn.append(t)

    def rgb(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", default=None, choices=fg.SPORT_IDS)
    ap.add_argument("--spider", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "out" / "fatal_preview"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sports = [a.sport] if a.sport else fg.SPORT_IDS
    spiders = list(COLORS)
    looks = []
    for k, sp in enumerate(sports):
        sid = a.spider or spiders[k % len(spiders)]
        looks.append(fg.look_for(sid, COLORS.get(sid, "#8b5a2b"), sport=sp))
    ages = [3, 8, 11, 13, 16, 24, 44]
    fr = Frame(dpi=70)
    rows = []
    for lk in looks:
        row = []
        for age in ages:
            fr.render(lk, age)
            img = fr.rgb()
            row.append(img[int(img.shape[0] * 0.55):, int(img.shape[1] * 0.0):int(img.shape[1] * 0.62)])
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    plt.imsave(out / "sheet.png", sheet)
    print(out / "sheet.png")
    if a.video:
        fr = Frame(dpi=60)
        for lk in looks:
            path = out / f"{lk['sport']}.mp4"
            h, w = fr.rgb().shape[:2]
            p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "tpad=stop_mode=clone:stop_duration=0.4",
                                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
                                 stdin=subprocess.PIPE)
            for age in range(fg.SPAN):
                fr.render(lk, age)
                p.stdin.write(fr.rgb().tobytes())
            p.stdin.close()
            p.wait()
            print(path)


if __name__ == "__main__":
    main()
