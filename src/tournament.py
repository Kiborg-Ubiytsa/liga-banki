"""Лига «Пауки в банке»: сезоны из 4 отборов и финала (5 роликов ≈ 2,5 дня).

Отбор: 12 пауков из ростера в одной банке, выживает один → проходит в финал сезона.
Финал: 4 победителя отборов + 8 wildcard — выбывшие этого сезона с наибольшим числом
голосов зрителей (при равенстве — по числу съеденных за сезон).

Голоса болельщиков («болею за Кузю» в комментариях) копятся и перед ближайшим боем
этого паука превращаются в «подкормку»: до +15% к размеру — это видно в ролике.
Лайки ролика — тоже подкормка, для его победителя в следующем бою (src/cta.py: +0,5% за лайк,
до +12%): победитель отбора получает её в финале, чемпион — в первом бою следующего сезона.

Тема сезона (Хэллоуин и т. п.) берётся из расписания config/events.yaml при старте сезона
и хранится в league.theme до его конца. Следующий сезон без записи — обычное оформление.
"""
from __future__ import annotations

import random

from . import cta, themes
from .brand import STAGE_LOCATIONS

QUALIFIERS = 4
SLOTS = 12
FAN_BONUS_MAX = 0.15


def new_season(number: int, roster: list[dict], rng: random.Random, theme: str | None = None) -> dict:
    ids = [s["id"] for s in roster]
    rng.shuffle(ids)
    return {"season": number, "episode": 1, "pool": ids, "qualified": [],
            "season_kills": {}, "eliminated": [], "champion": None, "theme": theme}


def ensure_league(state: dict, roster: list[dict], rng: random.Random,
                  schedule: dict[int, str] | None = None, roster_for=None) -> dict:
    """schedule — номер сезона → тема (из config/events.yaml); читается только при старте сезона.
    roster_for(number) — состав нового сезона с учётом ротации (src/roster.py); иначе — roster."""
    lg = state.get("league")
    if lg is None or lg.get("champion"):
        number = (lg["season"] + 1) if lg else 1
        theme = (schedule or {}).get(number)
        lg = new_season(number, roster_for(number) if roster_for else roster, rng, theme)
        state["league"] = lg
        state.setdefault("season_themes", {})[str(number)] = theme
    state.setdefault("fan_votes", {})       # голоса до ближайшего боя паука
    state.setdefault("season_votes", {})    # голоса за сезон — для wildcard
    state.setdefault("career", {})
    return lg


def is_final(lg: dict) -> bool:
    return lg["episode"] > QUALIFIERS


def _wildcards(lg: dict, state: dict, n: int) -> list[str]:
    votes = state.get("season_votes", {})
    cand = [sid for sid in lg["eliminated"] if sid not in lg["qualified"]]
    cand = list(dict.fromkeys(cand))
    cand.sort(key=lambda s: (votes.get(s, 0), lg["season_kills"].get(s, 0)), reverse=True)
    return cand[:n]


def episode_slots(lg: dict, state: dict, roster: list[dict], rng: random.Random) -> list[dict]:
    by_id = {s["id"]: s for s in roster}
    if not is_final(lg):
        k = lg["episode"] - 1
        ids = lg["pool"][k * SLOTS:(k + 1) * SLOTS]
        if len(ids) < SLOTS:                                    # ростер меньше 48 — добираем
            rest = [s for s in by_id if s not in ids]
            rng.shuffle(rest)
            ids += rest[:SLOTS - len(ids)]
        wild = set()
    else:
        wild_ids = _wildcards(lg, state, SLOTS - len(lg["qualified"]))
        ids = list(lg["qualified"]) + wild_ids
        if len(ids) < SLOTS:
            rest = [s for s in by_id if s not in ids]
            rng.shuffle(rest)
            ids += rest[:SLOTS - len(ids)]
        wild = set(wild_ids)
    rng.shuffle(ids)
    costumes = themes.costume_map(lg.get("theme"), roster)       # костюмы тематического сезона
    votes = state.get("fan_votes", {})
    total = sum(votes.get(s, 0) for s in ids)
    slots = []
    for sid in ids:
        bonus = FAN_BONUS_MAX * votes.get(sid, 0) / total if total else 0.0
        crowned = state.get("career", {}).get(sid, {}).get("titles", 0) > 0     # корона прошлых чемпионов
        slots.append(dict(by_id[sid], fan_bonus=round(bonus, 3), like_bonus=like_bonus(state, sid),
                          wildcard=sid in wild, crowned=crowned, costume=costumes.get(sid)))
    return slots


def like_bonus(state: dict, sid: str) -> float:
    """Подкормка от лайков ролика, который этот паук выиграл последним (state.like_feed: id → video_id)."""
    vid = state.get("like_feed", {}).get(sid)
    if not vid:
        return 0.0
    likes = next((v.get("metrics", {}).get("likes", 0) for v in reversed(state.get("videos", []))
                  if v.get("video_id") == vid), 0)
    return cta.like_bonus(likes)


def feed_likes(state: dict, winner: str, video_id: str | None) -> None:
    """Лайки этого ролика накормят его победителя перед следующим боем."""
    if video_id:
        state.setdefault("like_feed", {})[winner] = video_id


def episode_kind(lg: dict) -> str:
    """premiere — первый отбор сезона, final — финал, qualifier — остальные отборы.
    Премьера и финал оформлены как события: своя заставка, плашка в углу, звук, заголовки."""
    if is_final(lg):
        return "final"
    return "premiere" if lg["episode"] == 1 else "qualifier"


def labels(lg: dict, names: dict[str, str] | None = None, prev_champ: str | None = None) -> dict:
    """Подписи эпизода, локация этапа и данные для анимированной сетки.
    prev_champ — имя чемпиона прошлого сезона (для заставки премьеры; известно до боя)."""
    n, k = lg["season"], lg["episode"]
    theme = lg.get("theme")
    locs = themes.get(theme)["locations"]
    stage = min(k, QUALIFIERS + 1)
    loc = STAGE_LOCATIONS[stage - 1]
    loc_name = locs[loc]["name"]
    kind = episode_kind(lg)
    bracket = {"season": n, "stage": stage,
               "locations": [locs[l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]],
               "qualified": [(names or {}).get(s, s) for s in lg["qualified"]]}
    common = {"location": loc, "bracket": bracket, "theme": theme, "kind": kind, "season": n}
    if kind == "premiere":
        return {**common, "label": f"сезон {n} · отбор #1", "title_label": f"Сезон {n} · отбор #1",
                "intro_sub": f"{loc_name} · отбор #1 из {QUALIFIERS}",
                "champ_sub": f"ПЕРВЫЙ ФИНАЛИСТ СЕЗОНА {n}", "next_label": "Дальше — отбор #2",
                "prev_champ": prev_champ}
    if kind == "qualifier":
        nxt = f"Дальше — отбор #{k + 1}" if k < QUALIFIERS else "Дальше — финал сезона"
        return {**common, "label": f"сезон {n} · отбор #{k}", "title_label": f"Сезон {n} · отбор #{k}",
                "intro_sub": f"{loc_name} · отбор #{k}",
                "champ_sub": "ПРОХОДИТ В ФИНАЛ СЕЗОНА", "next_label": nxt}
    return {**common, "label": f"финал сезона {n}", "title_label": f"Финал сезона {n}",
            "intro_sub": f"{QUALIFIERS} победителя отборов + {SLOTS - QUALIFIERS} по голосам",
            "champ_sub": f"ЧЕМПИОН СЕЗОНА {n}", "next_label": f"Сезон {n + 1} — уже в следующем выпуске"}


def add_votes(state: dict, votes: dict[str, int]) -> None:
    for sid, v in votes.items():
        state["fan_votes"][sid] = state["fan_votes"].get(sid, 0) + int(v)
        state["season_votes"][sid] = state["season_votes"].get(sid, 0) + int(v)
        c = state.setdefault("career", {}).setdefault(sid, {"fights": 0, "wins": 0, "kills": 0, "finals": 0,
                                                            "titles": 0})
        c["votes"] = c.get("votes", 0) + int(v)       # за всё время — для ротации ростера


def record_episode(state: dict, slots: list[dict], result: dict) -> None:
    lg = state["league"]
    career = state["career"]
    for s in slots:
        c = career.setdefault(s["id"], {"fights": 0, "wins": 0, "kills": 0, "finals": 0, "titles": 0})
        c["fights"] += 1
        c["kills"] += result["kills"].get(s["id"], 0)
        lg["season_kills"][s["id"]] = lg["season_kills"].get(s["id"], 0) + result["kills"].get(s["id"], 0)
        state["fan_votes"].pop(s["id"], None)           # подкормка израсходована
        state.get("like_feed", {}).pop(s["id"], None)
    w = result["winner"]
    career[w]["wins"] += 1
    lg["eliminated"] += [sid for sid in result["eliminated"] if sid != w]
    if not is_final(lg):
        lg["qualified"].append(w)
        career[w]["finals"] += 1
    else:
        lg["champion"] = w
        career[w]["titles"] += 1
        state.setdefault("champions", []).append({"season": lg["season"], "champion": w})
        state["season_votes"] = {}
    lg["episode"] += 1


def standings_lines(state: dict, names: dict[str, str]) -> list[str]:
    lg = state["league"]
    lines = [f"Сезон {lg['season']}"]
    if lg["qualified"]:
        lines.append("В финале: " + ", ".join(names[s] for s in lg["qualified"]))
    if lg.get("champion"):
        lines.append(f"Чемпион сезона: {names[lg['champion']]}")
    top = sorted(lg["season_kills"].items(), key=lambda x: -x[1])[:3]
    if top:
        lines.append("Больше всех съели: " + ", ".join(f"{names[s]} ({k})" for s, k in top))
    sv = sorted(state.get("season_votes", {}).items(), key=lambda x: -x[1])[:3]
    if sv:
        lines.append("Любимцы зрителей: " + ", ".join(f"{names[s]} ({v})" for s, v in sv))
    return lines
