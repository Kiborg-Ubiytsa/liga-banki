"""Ростер лиги и его ротация: каждые 5 сезонов три наименее актуальных паука уходят, три новых приходят.

config/roster.yaml:
  spiders    — все персонажи, когда-либо игравшие. Ушедшие остаются в файле: их имена, титулы и итоги
               прошлых сезонов должны читаться. У новичков — since: N (первый сезон в лиге).
  rotations  — N → {out: [3 id], reserve: [id…], in: [3 id], why: "…"} — замена перед стартом сезона N
               (N = 6, 11, 16… — после каждых пяти сезонов).

Кого убрать и кого добавить, решает Claude (ежедневная задача «темы сезонов»): данные канала
(`python -m src.main roster` — голоса, победы, титулы) + актуальность образа по трендам.
Ротацию готовят заранее: она вступает в силу ровно при старте сезона N, состав идущих сезонов
(league.pool) не меняется.

Действующего чемпиона не убираем: он известен только после финала, а ротацию планируют раньше.
Если уходящий паук выиграл сезон N−1, он остаётся, а вместо него уходит первый подходящий из reserve.
"""
from __future__ import annotations

from .state import load_yaml

ROTATE_EVERY = 5          # раз в сколько сезонов
FIRST_ROTATION = 6        # первая ротация — перед сезоном 6 (после сезонов 1–5)
SWAP = 3                  # сколько пауков меняется
SIZE = 48                 # 4 отбора × 12


def load() -> dict:
    return load_yaml("roster.yaml")


def everyone(data: dict | None = None) -> list[dict]:
    """Все персонажи (и ушедшие, и запланированные новички) — для имён и истории."""
    return list((data or load())["spiders"])


def by_id(data: dict | None = None) -> dict[str, dict]:
    return {s["id"]: s for s in everyone(data)}


def rotations(data: dict | None = None) -> dict[int, dict]:
    raw = (data or load()).get("rotations") or {}
    return {int(k): v for k, v in raw.items()}


def is_rotation_season(n: int) -> bool:
    return n >= FIRST_ROTATION and (n - FIRST_ROTATION) % ROTATE_EVERY == 0


def next_rotation(after: int) -> int:
    """Ближайший сезон ротации с номером ≥ after."""
    n = max(after, FIRST_ROTATION)
    while not is_rotation_season(n):
        n += 1
    return n


def champions(state: dict | None) -> dict[int, str]:
    return {int(c["season"]): c["champion"] for c in (state or {}).get("champions", [])}


def resolve_out(rot: dict, champion: str | None, current: list[str]) -> list[str]:
    """Кто реально уходит: действующий чемпион остаётся, вместо него — первый подходящий из reserve."""
    out = [s for s in rot.get("out", []) if s in current]
    if champion in out:
        sub = next((r for r in rot.get("reserve", []) if r in current and r != champion and r not in out), None)
        out = [s for s in out if s != champion] + ([sub] if sub else [])
    return out


def active(season: int | None = None, state: dict | None = None, data: dict | None = None) -> list[dict]:
    """Состав лиги на сезон season (None — с учётом всех запланированных ротаций)."""
    data = data or load()
    by = by_id(data)
    ids = [s["id"] for s in data["spiders"] if not s.get("since")]
    champs = champions(state)
    for n, rot in sorted(rotations(data).items()):
        if season is not None and n > season:
            break
        out = resolve_out(rot, champs.get(n - 1), ids)
        kept = [i for i in ids if i not in out]
        ids = kept + [i for i in rot.get("in", []) if i not in kept]
    return [by[i] for i in ids]


def changes(season: int, state: dict | None = None, data: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(ушли, пришли) перед сезоном season — для анонса. Пусто, если ротации нет."""
    data = data or load()
    if season not in rotations(data):
        return [], []
    before = {s["id"] for s in active(season - 1, state, data)}
    now = {s["id"] for s in active(season, state, data)}
    by = by_id(data)
    return ([by[i] for i in sorted(before - now)], [by[i] for i in sorted(now - before)])


def for_state(state: dict, data: dict | None = None) -> list[dict]:
    """Состав идущего сезона (из league.pool) или, между сезонами, — следующего."""
    lg = state.get("league")
    by = by_id(data)
    if lg and not lg.get("champion") and lg.get("pool"):
        return [by[i] for i in lg["pool"] if i in by]
    nxt = (lg["season"] + 1) if lg else 1
    return active(nxt, state, data)


def validate(data: dict | None = None) -> list[str]:
    """Ошибки конфигурации ротаций (пустой список — всё в порядке)."""
    data = data or load()
    by = by_id(data)
    errs = []
    if len(by) != len(data["spiders"]):
        errs.append("повторяются id в spiders")
    for n, rot in sorted(rotations(data).items()):
        if not is_rotation_season(n):
            errs.append(f"сезон {n}: ротация только перед сезонами {FIRST_ROTATION}, "
                        f"{FIRST_ROTATION + ROTATE_EVERY}, …")
        if len(rot.get("out", [])) != SWAP or len(rot.get("in", [])) != SWAP:
            errs.append(f"сезон {n}: нужно ровно {SWAP} out и {SWAP} in")
        if len(rot.get("reserve", [])) < 1:
            errs.append(f"сезон {n}: нужен хотя бы один reserve (если уходящий станет чемпионом)")
        for sid in rot.get("out", []) + rot.get("reserve", []) + rot.get("in", []):
            if sid not in by:
                errs.append(f"сезон {n}: нет паука {sid} в spiders")
        for sid in rot.get("in", []):
            if sid in by and by[sid].get("since") != n:
                errs.append(f"сезон {n}: у новичка {sid} должно быть since: {n}")
        if len(active(n, None, data)) != SIZE:
            errs.append(f"сезон {n}: в лиге должно быть {SIZE} пауков, а не {len(active(n, None, data))}")
    planned = {sid for rot in rotations(data).values() for sid in rot.get("in", [])}
    for s in data["spiders"]:
        if s.get("since") and s["id"] not in planned:
            errs.append(f"{s['id']}: since: {s['since']}, но его нет в rotations[{s['since']}].in")
    return errs


def report(state: dict, data: dict | None = None) -> str:
    """Таблица для решения «кто наименее актуален»: состав ближайшего сезона ротации и данные канала."""
    data = data or load()
    lg = state.get("league") or {}
    cur = lg.get("season", 0)
    rot_n = next_rotation(cur + 1)                # ротация вступает только на старте ещё не начатого сезона
    lines = [f"Сейчас сезон {cur or '—'}; ближайшая ротация — перед сезоном {rot_n}"
             + (" (уже запланирована)" if rot_n in rotations(data) else " (не запланирована)")]
    for n, rot in sorted(rotations(data).items()):
        by = by_id(data)
        nm = lambda ids: ", ".join(by[i]["name"] for i in ids if i in by)     # noqa: E731
        lines.append(f"  сезон {n}: уходят {nm(rot.get('out', []))} (запас: {nm(rot.get('reserve', []))}); "
                     f"приходят {nm(rot.get('in', []))}")
    career = state.get("career", {})
    sv = state.get("season_votes", {})
    champs = champions(state)
    reigning = champs.get(max(champs)) if champs else None
    fav = {}                                       # сколько раз был в топ-3 любимцев зрителей сезона
    for res in (state.get("season_results") or {}).values():
        for sid, _v in res.get("fans") or []:
            fav[sid] = fav.get(sid, 0) + 1
    base = active(rot_n - 1, state, data)
    rows = []
    for s in base:
        c = career.get(s["id"], {})
        votes = c.get("votes", 0) + sv.get(s["id"], 0)
        rows.append((votes, fav.get(s["id"], 0), c.get("titles", 0), c.get("wins", 0), c.get("kills", 0), s))
    rows.sort(key=lambda r: r[:5])
    lines.append(f"\nСостав перед ротацией ({len(base)}), от наименее заметных по данным канала:")
    lines.append("  голоса · любимец · титулы · победы · слопал · в лиге с · кто")
    for votes, fv, titles, wins, kills, s in rows:
        mark = " 👑 действующий чемпион" if s["id"] == reigning else ""
        lines.append(f"  {votes:>5} · {fv:>7} · {titles:>6} · {wins:>6} · {kills:>6} · с {s.get('since', 1):>2} · "
                     f"{s['name']} ({s['id']}) — «{s.get('tag', '')}»{mark}")
    lines.append(f"\nЧемпиона сезона {rot_n - 1} убрать нельзя — он станет известен только после финала, "
                 "поэтому в ротации нужен reserve.")
    used = sorted({s["color"] for s in everyone(data)})
    lines.append(f"Занятые цвета: {', '.join(used)}")
    return "\n".join(lines)
