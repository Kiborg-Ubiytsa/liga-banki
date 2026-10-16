"""Два поста в Telegram в начале каждого сезона (перед первым отбором):

1. «Сезон N — старт!»: картинка с банкой (действующий чемпион в короне) и правила лиги;
2. «Участники сезона N»: постер 4 банок по 12 пауков и список участников по отборам.

Из Telegram посты, как и ролики, забирает в Дзен @zen_sync_bot.

В тематическом сезоне (league.theme) — свой заголовок, атмосферная строка, призыв, названия
банок, постеры в цветах темы и список «кто в каком костюме». Первый обычный сезон после
тематического получает строку-прощание с темой.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from . import themes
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


def texts(lg: dict, state: dict, names: dict[str, str], roster: list[dict] | None = None) -> tuple[str, str]:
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
    if post["announce_flavor"]:
        head += post["announce_flavor"] + [""]
    first = "\n".join(head + [
        "48 пауков. 12 в каждой банке. Из банки выходит только один.",
        "",
        "Как это работает:",
        "— голодный паук злее, слабый удирает, кто слопал — тот вырос;",
        f"— 4 отбора в разных банках: {loc[0]}, {loc[1]}, {loc[2]}, {loc[3]};",
        f"— финал — {loc[4]}: 4 победителя отборов + 8 любимцев зрителей.",
        "",
        post["announce_call"],
        "",
        "Бои каждый день в 09:00 и 19:00 по Москве. За кого болеешь? 👇",
    ])
    costumes, fem = {}, {}
    if theme:
        roster = roster or load_yaml("roster.yaml")["spiders"]
        costumes = themes.costume_map(theme, roster)
        fem = {s["id"]: s.get("g") == "f" for s in roster}
    lines = [post["cast_head"].format(n=n), ""]
    for k, ids in enumerate(pools(lg)):
        who = ", ".join(("👑 " if sid == champ else "") + names.get(sid, sid)
                        + (f" ({themes.costume_name(costumes[sid], fem.get(sid, False))})" if sid in costumes else "")
                        for sid in ids)
        lines += [f"Отбор #{k + 1} · {loc[k]}:", who, ""]
    lines += ["Финал — 4 победителя + 8 wildcard по голосам зрителей.",
              "Пиши имя своего паука в комментариях 👇"]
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
    mb.announce(n, champ, str(a), theme=theme)
    mb.season_cast(n, pools(lg), [locs[l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]], champ, str(c), theme=theme)
    return a, c


def needed(lg: dict) -> bool:
    return lg["episode"] == 1 and not lg.get("announced")
