"""Посты сезона в Telegram (оттуда их забирает в Дзен @zen_sync_bot). Ролики в Telegram не дублируются —
канал ведёт зрителей на YouTube.

В момент выхода первого отбора нового сезона (после загрузки на YouTube):
0. «Итоги сезона N−1»: картинка с чемпионом и текст с результатами, ссылка на финал на YouTube.
   Публикуется не сразу после финала, а следующим выпуском — чтобы не раскрыть победителя тем,
   кто ещё не посмотрел финал. Данные сохраняются в state["season_results"] в момент финала;
1. «Сезон N — старт!»: картинка с банкой (действующий чемпион в короне), правила лиги, ссылки на первый
   бой сезона и на канал, призыв голосовать в комментариях на YouTube;
2. «Участники сезона N»: постер 4 банок по 12 пауков и список участников по отборам.

В тематическом сезоне (league.theme) — свой заголовок, атмосферная строка, призыв, названия
банок, постеры в цветах темы и список «кто в каком костюме». Первый обычный сезон после
тематического получает строку-прощание с темой.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from . import roster as rosters
from . import cta, formats, themes
from .brand import STAGE_LOCATIONS
from .state import load_yaml
from .tournament import QUALIFIERS, SLOTS

ROOT = Path(__file__).resolve().parent.parent
CAPTION_MAX = 1024          # лимит подписи к фото в Telegram


def _brand_module():
    spec = importlib.util.spec_from_file_location("make_brand", ROOT / "scripts" / "make_brand.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pools(lg: dict) -> list[list[str]]:
    return [lg["pool"][k * SLOTS:(k + 1) * SLOTS] for k in range(QUALIFIERS)]


def previous_champion(state: dict, season: int) -> str | None:
    prev = [c for c in state.get("champions", []) if c["season"] == season - 1]
    return prev[-1]["champion"] if prev else None


def youtube_lines(links: dict | None, first: bool = True) -> list[str]:
    """Строки со ссылками на YouTube: первый бой сезона и канал."""
    links = links or {}
    out = []
    if first and links.get("premiere"):
        out.append(f"▶️ Первый бой сезона уже на YouTube: {links['premiere']}")
    ch = links.get("channel")
    out.append(f"📺 Все бои — на YouTube-канале «Лига Банки»{': ' + ch if ch else ''}")
    return out


def texts(lg: dict, state: dict, names: dict[str, str], roster: list[dict] | None = None,
          links: dict | None = None) -> tuple[str, str]:
    """links — {"premiere": ссылка на первый бой сезона, "channel": ссылка на канал} (что известно)."""
    n = lg["season"]
    theme = lg.get("theme")
    post = themes.get(theme)["post"]
    champ = previous_champion(state, n)
    loc = [themes.get(theme)["locations"][l]["name"] for l in STAGE_LOCATIONS]
    head = [post["announce_head"].format(n=n), ""]
    prev = state.get("season_themes", {}).get(str(n - 1))
    if prev and prev != theme and themes.get(prev)["post"]["farewell"]:
        head += [themes.get(prev)["post"]["farewell"], ""]
    if champ:
        titles = state.get("career", {}).get(champ, {}).get("titles", 1)
        crown = f"{titles}-кратный чемпион" if titles > 1 else "Действующий чемпион"
        head += [f"👑 {crown} — {names.get(champ, champ)}. Сможет защитить корону?", ""]
    left, joined = rosters.changes(n, state)        # ротация ростера раз в 5 сезонов
    if joined:
        head += ["🆕 Новички лиги: " + ", ".join(f"{s['name']} («{s['tag']}»)" for s in joined) + ".",
                 "👋 Покинули лигу: " + ", ".join(s["name"] for s in left) + ".", ""]
    flavor = post["announce_flavor"] + [""] if post["announce_flavor"] else []
    first_fight = ""
    spec1 = (lg.get("plan") or {}).get("1")
    if spec1 and spec1.get("ids"):
        first_fight = formats.matchup(spec1, names, {s["id"]: s for s in (roster or rosters.everyone())})
    body = [
        "Каждый бой — свой формат, суть видно с первой секунды:",
        "— дуэль: двое в банке, выйдет один;",
        "— босс: один огромный против десяти мелких;",
        "— стенка на стенку: команда на команду, 4 на 4;",
        f"— финал — {loc[4]}: битва двенадцати за корону.",
        "",
        *([f"🥊 Первый бой: {first_fight}. Кто победит?", ""] if first_fight else []),
        "В конце каждого ролика — следующий бой. Пиши в комментариях, кто победит, — "
        "ники угадавших покажем прямо в ролике 🎯",
        "",
        *youtube_lines(links),
        "Новые бои — каждый день в 09:00 и 13:00 по Москве. 👇",
    ]
    subs = state.get("subscribers") or []
    teaser = ["", cta.goal_text(cta.goal(subs[-1]["n"] if subs else None))]   # «1000 подписчиков → новый режим»
    first = "\n".join(head + flavor + body + teaser)
    if len(first) > CAPTION_MAX:                  # подпись к фото ≤1024: сначала жертвуем атмосферной строкой
        first = "\n".join(head + body + teaser)
    if len(first) > CAPTION_MAX:                  # затем строкой про 1000 подписчиков
        first = "\n".join(head + body)
    costumes, fem = {}, {}
    new_ids = {s["id"] for s in joined}
    if theme:
        roster = roster or rosters.everyone()
        by = {s["id"]: s for s in roster}
        costumes = themes.costume_map(theme, [by[i] for i in lg["pool"] if i in by])   # как в роликах сезона
        fem = {s["id"]: s.get("g") == "f" for s in roster}
    lines = [post["cast_head"].format(n=n), ""]
    who = ", ".join(("👑 " if sid == champ else "") + ("🆕 " if sid in new_ids else "") + names.get(sid, sid)
                    + (f" ({themes.costume_name(costumes[sid], fem.get(sid, False))})" if sid in costumes else "")
                    for sid in lg["pool"])
    lines += [who, ""]
    if first_fight:
        lines += [f"🥊 Первый бой: {first_fight}.", ""]
    lines += ["Финал — 4 победителя отборов + 8 лучших по съеденному за сезон.",
              "Пиши в комментариях на YouTube, кто победит в следующем бою 👇",
              *youtube_lines(links)]
    second = "\n".join(lines)
    return first[:CAPTION_MAX], second


def render(lg: dict, state: dict, out_dir: Path) -> tuple[Path, Path]:
    mb = _brand_module()
    n = lg["season"]
    champ = previous_champion(state, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    a = (out_dir / f"season{n}_start.png").resolve()
    c = (out_dir / f"season{n}_cast.png").resolve()
    theme = lg.get("theme")
    locs = themes.get(theme)["locations"]
    mb.announce(n, champ, str(a), theme=theme, ids=lg.get("pool"))
    k = len(lg["pool"])
    labels = [f"СОСТАВ ЛИГИ · {i * 12 + 1}–{min(k, (i + 1) * 12)}" for i in range(QUALIFIERS)]
    mb.season_cast(n, pools(lg), [locs[l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]], champ, str(c), theme=theme,
                   labels=labels, footer="кто победит в первом бою? пиши в комментах")
    return a, c


def needed(lg: dict) -> bool:
    return lg["episode"] == 1 and not lg.get("announced")


# ------------------------------------------------------------------ итоги сезона
def save_results(state: dict, lg: dict, slots: list[dict], result: dict, fans: list[list]) -> dict:
    """Снимок итогов в момент финала (после record_episode). fans — голоса за сезон, снятые ДО записи
    финала (record_episode их обнуляет). Пост публикуется следующим выпуском (post_pending)."""
    n = lg["season"]
    eaters = sorted(((sid, k) for sid, k in lg.get("season_kills", {}).items() if k > 0), key=lambda x: -x[1])
    champ = result["winner"]
    res = {"season": n, "theme": lg.get("theme"), "champion": champ, "runner_up": result.get("runner_up"),
           "champ_kills": result.get("champ_kills", 0), "growth": result.get("growth"),
           "qualified": list(lg.get("qualified", [])), "wildcards": [s["id"] for s in slots if s.get("wildcard")],
           "top_eaters": [list(x) for x in eaters[:3]], "fans": [list(x) for x in (fans or [])[:3]],
           "titles": state.get("career", {}).get(champ, {}).get("titles", 1),
           "final_video": None, "posted": False, "pool": list(lg.get("pool", []))}
    state.setdefault("season_results", {})[str(n)] = res
    return res


def top_fans(state: dict, k: int = 3) -> list[list]:
    votes = state.get("season_votes", {})
    return [[sid, v] for sid, v in sorted(votes.items(), key=lambda x: -x[1]) if v > 0][:k]


def pending_results(state: dict) -> list[dict]:
    return [r for _, r in sorted(state.get("season_results", {}).items(), key=lambda kv: int(kv[0]))
            if not r.get("posted")]


def _g(fem: bool, m: str, f: str) -> str:
    return f if fem else m


def results_text(res: dict, names: dict[str, str], roster: list[dict] | None = None,
                 links: dict | None = None, next_season: bool = True) -> str:
    """Текст поста «Итоги сезона N» (подпись к картинке, ≤1024 знаков)."""
    roster = roster or rosters.everyone()
    fem = {s["id"]: s.get("g") == "f" for s in roster}
    n, th = res["season"], themes.get(res.get("theme"))
    loc = [th["locations"][l]["name"] for l in STAGE_LOCATIONS]
    c = res["champion"]
    cf = fem.get(c, False)
    nm = lambda sid: names.get(sid, sid)                                      # noqa: E731
    head = f"🏆 ИТОГИ СЕЗОНА {n}" + (f" · {th['name'].upper()}" if th["id"] else "")
    lines = [head, "", f"👑 {_g(cf, 'Чемпион', 'Чемпионка')} сезона — {nm(c)}!"]
    g = res.get("growth")
    gs = f"{g:.1f}".replace(".", ",") if g else None
    k = res.get("champ_kills") or 0
    if k and gs:
        lines.append(f"В финале {_g(cf, 'слопал', 'слопала')} {k} и {_g(cf, 'вырос', 'выросла')} в {gs} раза.")
    elif gs:
        lines.append(f"За финал {_g(cf, 'вырос', 'выросла')} в {gs} раза.")
    if res.get("titles", 1) > 1:
        lines.append(f"Это уже {res['titles']}-й титул в Лиге Банки.")
    r = res.get("runner_up")
    if r and r != c:
        lines.append(f"🥈 До последней дуэли {_g(fem.get(r, False), 'дошёл', 'дошла')} {nm(r)}.")
    lines.append("")
    if res.get("qualified"):
        lines.append("🏁 Победители отборов: " + ", ".join(
            f"{nm(sid)} ({loc[i]})" for i, sid in enumerate(res["qualified"][:4])) + ".")
    if res.get("top_eaters"):
        sid, kk = res["top_eaters"][0]
        lines.append(f"🍽 Главный обжора сезона — {nm(sid)}: {kk} за сезон.")
    if res.get("fans"):
        lines.append("❤️ Любимцы зрителей: " + ", ".join(nm(sid) for sid, _ in res["fans"]) + ".")
    lines.append("")
    links = links or {}
    if links.get("final"):
        lines.append(f"▶️ Финал целиком — на YouTube: {links['final']}")
    lines += youtube_lines(links, first=False)
    if next_season:
        lines.append(f"Сезон {n + 1} стартует прямо сейчас — анонс ниже 👇")
    return "\n".join(lines)[:CAPTION_MAX]


def render_results(res: dict, out_dir: Path) -> Path:
    mb = _brand_module()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = (out_dir / f"season{res['season']}_results.png").resolve()
    th = themes.get(res.get("theme"))
    locs = [th["locations"][l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]]
    mb.season_results(res, locs, str(path), theme=res.get("theme"))
    return path
