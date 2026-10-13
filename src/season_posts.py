"""Два поста в Telegram в начале каждого сезона (перед первым отбором):

1. «Сезон N — старт!»: картинка с банкой (действующий чемпион в короне) и правила лиги;
2. «Участники сезона N»: постер 4 банок по 12 пауков и список участников по отборам.

Из Telegram посты, как и ролики, забирает в Дзен @zen_sync_bot.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .brand import LOCATIONS, STAGE_LOCATIONS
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


def texts(lg: dict, state: dict, names: dict[str, str]) -> tuple[str, str]:
    n = lg["season"]
    champ = previous_champion(state, n)
    loc = [LOCATIONS[l]["name"] for l in STAGE_LOCATIONS]
    head = [f"🕷 ЛИГА БАНКИ — СЕЗОН {n} СТАРТУЕТ!", ""]
    if champ:
        titles = state.get("career", {}).get(champ, {}).get("titles", 1)
        crown = f"{titles}-кратный чемпион" if titles > 1 else "Действующий чемпион"
        head += [f"👑 {crown} — {names.get(champ, champ)}. Сможет защитить корону?", ""]
    first = "\n".join(head + [
        "48 пауков. 12 в каждой банке. Из банки выходит только один.",
        "",
        "Как это работает:",
        "— голодный паук злее, слабый удирает, кто слопал — тот вырос;",
        f"— 4 отбора в разных банках: {loc[0]}, {loc[1]}, {loc[2]}, {loc[3]};",
        f"— финал — {loc[4]}: 4 победителя отборов + 8 любимцев зрителей.",
        "",
        "Ты решаешь: напиши в комментариях имя паука — и он получит подкормку в следующем бою.",
        "",
        "Бои каждый день в 09:00 и 19:00 по Москве. За кого болеешь? 👇",
    ])
    lines = [f"📋 Участники сезона {n}", ""]
    for k, ids in enumerate(pools(lg)):
        who = ", ".join(("👑 " if sid == champ else "") + names.get(sid, sid) for sid in ids)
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
    mb.announce(n, champ, str(a))
    mb.season_cast(n, pools(lg), [LOCATIONS[l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]], champ, str(c))
    return a, c


def needed(lg: dict) -> bool:
    return lg["episode"] == 1 and not lg.get("announced")
