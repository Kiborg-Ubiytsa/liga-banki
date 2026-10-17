"""Превью темы сезона перед включением — всё, что увидят зрители, без публикации.

    python scripts/theme_preview.py halloween                  # → out/theme_preview/halloween/
    python scripts/theme_preview.py halloween --season 8       # номер сезона для постов (иначе — следующий)
    python scripts/theme_preview.py halloween --video          # + полный ролик отбора (≈20 мин на 2 ядрах)

Что кладёт в папку:
  frames.png      10 кадров: заставка премьеры (крышка), хук, правила, приём, три тематические банки,
                  заставка финала, чемпион финала, сетка
  costumes.png    все костюмы темы крупно
  poster_start.png, poster_cast.png — посты анонса сезона в Telegram
  poster_results.png — пост «Итоги сезона» (выходит в начале следующего сезона)
  posts.md        тексты: анонс, участники, заголовки YouTube, описание, первый комментарий, подпись Telegram
  sound.mp3       первые ~25 с звука (джингл, хук, крышка, бит с фирменной фразой)
  demo.mp4        полный ролик (только с --video)

Ничего не публикует и не меняет data/state.json и config/events.yaml.
"""
from __future__ import annotations

import argparse
import copy
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import metadata, season_posts, short_gen as g, themes, tournament   # noqa: E402
from src import roster as rosters                                             # noqa: E402
from src.audio import build_audio                                                       # noqa: E402
from src.state import CACHE_DIR, OUT_DIR, load_state, load_yaml                          # noqa: E402

PARAMS = {"hook": "hungry", "pace": 1.0, "bpm": 140, "scale": "a_minor", "jingle_timbre": "brass",
          "comic": "rich", "outro_cta": "vote", "title_style": "story"}


def montage(path: Path, images: list[Path], cols: int = 4) -> None:
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in images]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "black")
    for k, im in enumerate(ims):
        sheet.paste(im.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    sheet.save(path)


def direct(theme: str, stage: int, seed: int):
    ep = g.demo_episode(seed=seed, stage=stage, theme=theme)
    ep["params"] = dict(PARAMS)
    g.EP = ep
    _, _, S, _, _, D = g.direct(seed, 2, log=lambda *a: None)
    return ep, S, D


def frame(S, D, fi: int, path: Path) -> Path:
    """Кадр в полном разрешении с цветокором темы (как в готовом ролике), уменьшенный для листа."""
    r = g.Renderer(S, D, CACHE_DIR)
    r.draw(min(max(fi, 0), D["total"] - 1))
    full = path.with_name(path.stem + "_full.png")
    r.fig.savefig(full, dpi=g.DPI)
    g.plt.close(r.fig)
    grade = g.TH()["grade"]
    vf = (grade + "," if grade else "") + "scale=540:-1:flags=area"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(full), "-vf", vf, str(path)], check=True)
    full.unlink()
    return path


def frames_sheet(theme: str, out: Path, tmp: Path) -> Path:
    shots = []
    ep, S, D = direct(theme, 1, 4)                                                       # премьера сезона
    shots.append(frame(S, D, int(0.9 * g.FPS), tmp / "premiere.png"))                   # крышка «СЕЗОН N»
    shots.append(frame(S, D, int((D["pre_t"] + 2.4) * g.FPS), tmp / "hook.png"))        # хук интро
    shots.append(frame(S, D, D["rules"][0] + 30, tmp / "rules.png"))                     # плашка правил
    fin = D["fatal"][0][0] + 10 if D["fatal"] else D["rules"][1] + 60
    shots.append(frame(S, D, fin, tmp / "finisher.png"))                                 # фирменный приём
    for stage in (2, 3, 4):                                                              # остальные банки
        ep_k, S_k, D_k = direct(theme, stage, 10 + stage)
        shots.append(frame(S_k, D_k, 46, tmp / f"stage{stage}.png"))                    # титр с названием банки
    ep5, S5, D5 = direct(theme, 5, 7)
    shots.append(frame(S5, D5, int(1.0 * g.FPS), tmp / "final_opener.png"))              # заставка финала
    reveal = next((c["f"] for c in D5["caps"] if c["big"] and c["color"] == g.GOLD), int(D5["final_t"] * g.FPS))
    shots.append(frame(S5, D5, reveal + 30, tmp / "reveal.png"))                         # чемпион: корона, салют
    shots.append(frame(S5, D5, D5["bracket"][0] + 50, tmp / "bracket.png"))              # сетка сезона
    montage(out / "frames.png", shots, cols=5)
    build_audio(D, str(tmp / "sound.wav"), ep["params"])                                 # звук отбора #1
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp / "sound.wav"), "-t", "25",
                    "-af", "afade=t=out:st=23.5:d=1.5", "-b:a", "192k", str(out / "sound.mp3")], check=True)
    return out / "frames.png"


def costumes_sheet(theme: str, out: Path) -> Path | None:
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle
    from src import look, spider_sim as sim
    th = themes.get(theme)
    kinds = list(th["costume_kinds"])
    if not kinds:
        return None
    roster = rosters.active()
    cmap = themes.costume_map(theme, roster)
    example = {k: next((s for s in roster if cmap.get(s["id"]) == k), roster[0]) for k in kinds}
    cols = 3
    rows = (len(kinds) + cols - 1) // cols
    fig = g.plt.figure(figsize=(9, 3 * rows), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    loc = th["locations"]["pickles"]
    fig.patch.set_facecolor(loc["floor"][1])
    lwz = 900 / cols * 72 / 100
    size = 0.12
    for k, kind in enumerate(kinds):
        s = example[kind]
        pos = np.array([0.5 + k % cols, rows - 0.45 - k // cols])
        head = np.radians(90)
        abd, ceph, segs = sim.spider_geometry(pos, head, size, k * 0.7, True)
        base = np.array(g.matplotlib.colors.to_rgb(s["color"]))
        d, nrm = np.array([0.0, 1.0]), np.array([-1.0, 0.0])
        ax.add_collection(LineCollection(segs, colors=[(*base * 0.35, 1)], linewidths=0.0075 * lwz * size / 0.045,
                                         zorder=9))
        ax.add_patch(Circle(abd, size, fc=base, ec="k", lw=1, zorder=10))
        for a in look.pattern(s.get("pattern", "none"), abd, size, d, nrm, base, 1, lwz):
            ax.add_artist(a)
        ax.add_patch(Circle(ceph, size * 0.65, fc=base * 0.82, ec="k", lw=1, zorder=11))
        for sg in (-1, 1):
            ax.add_patch(Circle(ceph + d * size * 0.45 + nrm * sg * size * 0.22, size * 0.11, fc="w", zorder=12))
        for a in look.costume(kind, s["id"], ceph, size * 0.65, abd, size, d, nrm, head, 1.0, lwz, k * 0.7):
            ax.add_artist(a)
        label = f"{themes.costume_name(kind, s.get('g') == 'f')} · {s['name']}"
        ax.text(pos[0], pos[1] - 0.42, label, ha="center", fontsize=13, color="white",
                fontproperties=g.font_manager.FontProperties(fname=g.FONT_BOLD, size=13))
    fig.savefig(out / "costumes.png")
    g.plt.close(fig)
    return out / "costumes.png"


def posts(theme: str, season: int | None, out: Path) -> None:
    state = load_state()
    everyone = rosters.everyone()
    names = {s["id"]: s["name"] for s in everyone}
    by_id = {s["id"]: s for s in everyone}
    n = season or themes.next_season_number(state)
    roster = rosters.active(n, state)                  # состав этого сезона с учётом ротации
    pv = copy.deepcopy(state)                          # копия: data/state.json не трогаем
    champs = pv.get("champions", [])
    stand_in = bool(champs) and not any(c["season"] == n - 1 for c in champs)
    if stand_in:                                       # чемпион сезона n−1 ещё не известен — подставляем последнего
        champs.append({"season": n - 1, "champion": champs[-1]["champion"]})
    lg = tournament.new_season(n, roster, random.Random(n), theme)
    pv["league"] = lg
    links = {"premiere": "https://youtube.com/shorts/…", "channel": "https://www.youtube.com/@…"}
    start, cast = season_posts.texts(lg, pv, names, roster, links=links)
    a, c = season_posts.render(lg, pv, out)
    a.replace(out / "poster_start.png")
    c.replace(out / "poster_cast.png")
    # итоги этого сезона (выйдут в начале следующего): условный чемпион и статистика
    pool = lg["pool"]
    res = {"season": n, "theme": theme, "champion": pool[0], "runner_up": pool[13], "champ_kills": 4,
           "growth": 1.8, "qualified": [pool[0], pool[12], pool[24], pool[36]], "wildcards": [],
           "top_eaters": [[pool[0], 11], [pool[12], 7], [pool[24], 6]], "fans": [[pool[5], 9], [pool[17], 6]],
           "titles": 1, "final_video": None, "posted": False}
    season_posts.render_results(res, out).replace(out / "poster_results.png")
    results = season_posts.results_text(res, names, roster, dict(links, final="https://youtube.com/shorts/…"))
    lab = tournament.labels(lg, names)
    slots = tournament.episode_slots(lg, pv, roster, random.Random(1))
    spot = {"id": slots[0]["id"], "reason": "big"}
    standings = tournament.standings_lines(pv, names)
    titles = [metadata.title(st, lab, spot, by_id, False) for st in ("story", "question", "stakes")]
    desc = metadata.description(lab, slots, standings, load_yaml("channel.yaml")["channel"]["hashtags"])
    lines = [f"# Превью темы «{themes.get(theme)['name']}» · сезон {n}", "",
             *(["_Чемпион в анонсе условный: настоящий станет известен после финала сезона "
                f"{n - 1}._", ""] if stand_in else []),
             "## Анонс сезона (пост 1, Telegram)", "", start, "",
             "## Участники (пост 2, Telegram)", "", cast, "",
             "## Итоги сезона (в начале следующего сезона; чемпион и цифры условные)", "", results, "",
             "## Заголовки YouTube (стиль выбирает оптимизатор)", "", *[f"- {t}" for t in titles], "",
             "## Описание ролика (отбор #1)", "", desc, "",
             "## Первый комментарий", "", metadata.first_comment(lab, False), "",
             "## Теги", "", ", ".join(metadata.tags(slots, theme))]
    (out / "posts.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("theme")
    ap.add_argument("--season", type=int, help="номер сезона для постов (по умолчанию следующий)")
    ap.add_argument("--out", help="папка (по умолчанию out/theme_preview/<тема>)")
    ap.add_argument("--video", action="store_true", help="ещё и полный ролик отбора #1")
    args = ap.parse_args()
    if args.theme not in themes.THEMES:
        raise SystemExit(f"нет темы «{args.theme}», есть: {', '.join(themes.THEMES)}")
    out = Path(args.out) if args.out else OUT_DIR / "theme_preview" / args.theme
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    print("кадры и звук…", flush=True)
    frames_sheet(args.theme, out, tmp)
    print("костюмы…", flush=True)
    costumes_sheet(args.theme, out)
    print("посты и постеры…", flush=True)
    posts(args.theme, args.season, out)
    if args.video:
        print("полный ролик (долго)…", flush=True)
        ep = g.demo_episode(seed=4, stage=1, theme=args.theme)
        ep["params"] = dict(PARAMS)
        g.generate(ep, out / "demo.mp4", CACHE_DIR, candidates=4)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    print("готово:", out)
    for p in sorted(out.iterdir()):
        print("  ", p.name)


if __name__ == "__main__":
    main()
