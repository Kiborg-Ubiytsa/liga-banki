"""Лига «Пауки в банке»: сезоны из 4 отборов и финала (5 роликов ≈ 2,5 дня).

Отборы идут в разных форматах (src/formats.py, формат выбирает бандит, подряд одинаковых нет):
дуэль архетипов, босс против десятерых, стенка на стенку 4×4. Из каждого отбора один паук проходит
в финал. Финал — битва двенадцати: 4 победителя отборов + 8 лучших по съеденному за сезон.

Следующий бой планируется заранее (league.plan, номер выпуска → spec) и анонсируется в конце ролика:
«Следующий бой: Бумер vs Зумер — кто победит? Пиши в комментах». Комментарии под анонсом читаются
перед боем, и ники угадавших показываются в ролике после победы.

Подкормки за голоса и лайки и wildcard по голосам больше нет: механики, которых не видно в ролике,
никто не понимал. Голоса в комментариях по-прежнему считаются — для «любимцев зрителей» в итогах.

Тема сезона (Хэллоуин и т. п.) берётся из расписания config/events.yaml при старте сезона
и хранится в league.theme до его конца. Следующий сезон без записи — обычное оформление.
"""
from __future__ import annotations

import random

from . import formats, themes
from .brand import STAGE_LOCATIONS

QUALIFIERS = 4
SLOTS = 12                     # мест в финале (битва двенадцати)
FAN_BONUS_MAX = 0.0            # подкормки за голоса больше нет


def new_season(number: int, roster: list[dict], rng: random.Random, theme: str | None = None) -> dict:
    ids = [s["id"] for s in roster]
    rng.shuffle(ids)
    return {"season": number, "episode": 1, "pool": ids, "qualified": [],
            "season_kills": {}, "eliminated": [], "champion": None, "theme": theme,
            "plan": {}, "used": []}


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
    lg.setdefault("plan", {})
    lg.setdefault("used", [])
    state.setdefault("fan_votes", {})       # голоса в комментариях — для «любимцев зрителей»
    state.setdefault("season_votes", {})
    state.setdefault("career", {})
    return lg


def is_final(lg: dict) -> bool:
    return lg["episode"] > QUALIFIERS


def _random_format(exclude: str | None, rng: random.Random) -> str:
    return rng.choice([f for f in formats.QUALIFIER_FORMATS if f != exclude])


def _prev_format(lg: dict, k: int) -> str | None:
    return (lg.get("plan", {}).get(str(k - 1)) or {}).get("format")


def _make_spec(state: dict, lg: dict, k: int, rng: random.Random, pick_format=None,
               exclude: set[str] = frozenset()) -> dict:
    """Спецификация выпуска k сезона (k ≤ 4 — отбор, 5 — финал)."""
    pool = list(lg["pool"])
    if k > QUALIFIERS:
        return formats.plan_final(lg["qualified"], lg.get("season_kills", {}), pool, rng)
    prev = _prev_format(lg, k)
    fmt = pick_format(prev) if pick_format else _random_format(prev, rng)
    used = set(lg.get("used", []))
    spec = formats.plan(fmt, pool, used, state.get("rivals_done", []), rng, exclude)
    lg["used"] = list(dict.fromkeys(lg.get("used", []) + spec["ids"]))
    if fmt == "duel":
        state.setdefault("rivals_done", []).append("|".join(sorted(spec["ids"])))
    return spec


def current_spec(state: dict, rng: random.Random, pick_format=None) -> dict:
    """Бой этого выпуска: запланированный заранее (и анонсированный) или новый."""
    lg = state["league"]
    k = lg["episode"]
    spec = lg["plan"].get(str(k))
    if not spec or not spec.get("ids"):
        announced = (spec or {}).get("announced")
        spec = _make_spec(state, lg, k, rng, pick_format)
        if announced:
            spec["announced"] = announced
        lg["plan"][str(k)] = spec
    return spec


def plan_next(state: dict, rng: random.Random, pick_format=None) -> dict | None:
    """Следующий бой сезона — до ролика, чтобы анонсировать его в концовке.
    Финал зависит от исхода четвёртого отбора, поэтому для него — заготовка без состава."""
    lg = state["league"]
    k = lg["episode"]
    if k > QUALIFIERS:                       # после финала — новый сезон (состав решит ротация)
        return None
    nk = str(k + 1)
    if lg["plan"].get(nk):
        return lg["plan"][nk]
    if k == QUALIFIERS:
        spec = {"format": "royale", "final": True, "ids": None, "teams": None, "team_names": None, "boss": None}
    else:
        cur = set((lg["plan"].get(str(k)) or {}).get("ids") or [])
        spec = _make_spec(state, lg, k + 1, rng, pick_format, exclude=cur)
    lg["plan"][nk] = spec
    return spec


def finish_planning(state: dict, rng: random.Random) -> None:
    """После записи боя: заготовка финала получает состав (победители отборов уже известны)."""
    lg = state["league"]
    spec = lg["plan"].get(str(lg["episode"]))
    if spec and spec.get("final") and not spec.get("ids") and not lg.get("champion"):
        full = formats.plan_final(lg["qualified"], lg.get("season_kills", {}), list(lg["pool"]), rng)
        full["announced"] = spec.get("announced")
        lg["plan"][str(lg["episode"])] = full


def episode_slots(lg: dict, state: dict, roster: list[dict], rng: random.Random,
                  spec: dict | None = None) -> list[dict]:
    """Слоты боя по спецификации (без spec — по плану сезона, при необходимости планирует сам)."""
    by_id = {s["id"]: s for s in roster}
    if spec is None:
        spec = current_spec(state, rng)
    ids = [s for s in spec["ids"] if s in by_id]
    n = formats.n_slots(spec["format"])
    if len(ids) < n:                                        # кого-то нет в ростере — добираем
        rest = [s for s in by_id if s not in ids]
        rng.shuffle(rest)
        ids += rest[:n - len(ids)]
    teams = spec.get("teams") or [None] * len(ids)
    costumes = themes.costume_map(lg.get("theme"), roster)       # костюмы тематического сезона
    slots = []
    for k, sid in enumerate(ids):
        crowned = state.get("career", {}).get(sid, {}).get("titles", 0) > 0     # корона прошлых чемпионов
        slots.append(dict(by_id[sid], fan_bonus=0.0, like_bonus=0.0, wildcard=False, crowned=crowned,
                          costume=costumes.get(sid), team=teams[k] if k < len(teams) else None,
                          boss=sid == spec.get("boss")))
    return slots


def like_bonus(state: dict, sid: str) -> float:
    """Подкормки от лайков больше нет (механика была не видна в ролике). Оставлено для старых записей."""
    return 0.0


def feed_likes(state: dict, winner: str, video_id: str | None) -> None:
    """Совместимость: лайки больше никого не кормят."""
    return None


def episode_kind(lg: dict) -> str:
    """premiere — первый выпуск сезона, final — финал, qualifier — остальные отборы.
    Премьера и финал оформлены как события: плашка в углу, свой заголовок, в финале — золото и корона."""
    if is_final(lg):
        return "final"
    return "premiere" if lg["episode"] == 1 else "qualifier"


def labels(lg: dict, names: dict[str, str] | None = None, prev_champ: str | None = None,
           spec: dict | None = None, next_spec: dict | None = None, by_id: dict | None = None) -> dict:
    """Подписи эпизода, локация этапа и формат боя.
    prev_champ — имя чемпиона прошлого сезона (известно до боя)."""
    names = names or {}
    n, k = lg["season"], lg["episode"]
    theme = lg.get("theme")
    locs = themes.get(theme)["locations"]
    stage = min(k, QUALIFIERS + 1)
    loc = STAGE_LOCATIONS[stage - 1]
    kind = episode_kind(lg)
    spec = spec or lg.get("plan", {}).get(str(k)) or {"format": "royale" if kind == "final" else "duel"}
    fmt = spec["format"]
    bracket = {"season": n, "stage": stage,
               "locations": [locs[l]["name"] for l in STAGE_LOCATIONS[:QUALIFIERS]],
               "qualified": [names.get(s, s) for s in lg["qualified"]]}
    match = formats.matchup(spec, names, by_id) if spec.get("ids") else ""
    card = formats.next_card(next_spec, names, n) if kind != "final" else formats.next_card(None, names, n)
    common = {"location": loc, "bracket": bracket, "theme": theme, "kind": kind, "season": n,
              "format": fmt, "matchup": match, "next_card": card, "stage": stage,
              "team_names": spec.get("team_names")}
    big, small = formats.stakes(spec)
    if kind == "final":
        return {**common, "label": f"финал сезона {n}", "title_label": f"Финал сезона {n}",
                "intro_sub": small, "stakes": big,
                "champ_sub": f"ЧЕМПИОН СЕЗОНА {n}", "next_label": f"Сезон {n + 1} — уже в следующем выпуске"}
    nxt = f"Дальше — отбор #{k + 1}" if k < QUALIFIERS else "Дальше — финал сезона"
    sub = {"duel": "ПРОХОДИТ В ФИНАЛ СЕЗОНА", "boss": "ПРОХОДИТ В ФИНАЛ СЕЗОНА",
           "team": "ЛУЧШИЙ В КОМАНДЕ — В ФИНАЛ"}[fmt] if fmt in formats.QUALIFIER_FORMATS else "ПРОХОДИТ В ФИНАЛ"
    out = {**common, "label": f"сезон {n} · отбор #{k}", "title_label": f"Сезон {n} · отбор #{k}",
           "intro_sub": small, "stakes": big, "champ_sub": sub, "next_label": nxt}
    if kind == "premiere":
        out["prev_champ"] = prev_champ
        if k == 1:
            out["champ_sub"] = f"ПЕРВЫЙ ФИНАЛИСТ СЕЗОНА {n}"
    return out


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
        state["fan_votes"].pop(s["id"], None)
    w = result["winner"]
    q = result.get("qualifier") or w
    career.setdefault(w, {"fights": 0, "wins": 0, "kills": 0, "finals": 0, "titles": 0})["wins"] += 1
    survivors = set(result.get("survivors") or [w])
    lg["eliminated"] += [sid for sid in result["eliminated"] if sid not in survivors]
    if not is_final(lg):
        if q not in lg["qualified"]:
            lg["qualified"].append(q)
        career.setdefault(q, {"fights": 0, "wins": 0, "kills": 0, "finals": 0, "titles": 0})["finals"] += 1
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
        lines.append("В финале: " + ", ".join(names.get(s, s) for s in lg["qualified"]))
    if lg.get("champion"):
        lines.append(f"Чемпион сезона: {names.get(lg['champion'], lg['champion'])}")
    top = sorted(lg["season_kills"].items(), key=lambda x: -x[1])[:3]
    if top and top[0][1] > 0:
        lines.append("Больше всех съели: " + ", ".join(f"{names.get(s, s)} ({k})" for s, k in top if k > 0))
    return lines
