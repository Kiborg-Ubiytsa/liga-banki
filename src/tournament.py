"""Турнирная сетка на 16 бойцов: 1/8 → 1/4 → полуфинал → финал (15 боёв ≈ неделя роликов).

Зрители влияют на бой: голоса «болею за X» из комментариев дают бойцу небольшой бонус
к силе в следующем бою (не больше FAN_BONUS_MAX), так что исход остаётся неопределённым.
"""
from __future__ import annotations

import random

ROUND_NAMES = {16: "1/8 финала", 8: "1/4 финала", 4: "Полуфинал", 2: "Финал"}
FAN_BONUS_MAX = 0.10


def new_tournament(roster: list[dict], number: int = 1, champion: str | None = None,
                   seed: int | None = None) -> dict:
    rng = random.Random(seed)
    ids = [s["id"] for s in roster]
    rng.shuffle(ids)
    if champion and champion in ids:           # чемпион прошлого турнира — первый посев
        ids.remove(champion)
        ids.insert(0, champion)
    ids = ids[:16]
    matches = [{"id": f"t{number}-r16-m{i // 2 + 1}", "a": ids[i], "b": ids[i + 1],
                "round": ROUND_NAMES[16], "winner": None, "video_id": None}
               for i in range(0, 16, 2)]
    return {"number": number, "rounds": [matches], "fan_votes": {}, "champion": None}


def current_round(t: dict) -> list[dict]:
    return t["rounds"][-1]


def next_match(t: dict) -> dict | None:
    """Следующий несыгранный бой; при завершении раунда строит следующий."""
    if t["champion"]:
        return None
    rnd = current_round(t)
    for m in rnd:
        if m["winner"] is None:
            return m
    winners = [m["winner"] for m in rnd]
    if len(winners) == 1:
        t["champion"] = winners[0]
        return None
    size = len(winners)
    tag = {8: "r8", 4: "r4", 2: "r2"}[size]
    new = [{"id": f"t{t['number']}-{tag}-m{i // 2 + 1}", "a": winners[i], "b": winners[i + 1],
            "round": ROUND_NAMES[size], "winner": None, "video_id": None}
           for i in range(0, size, 2)]
    t["rounds"].append(new)
    return new[0]


def upcoming_after(t: dict, match: dict) -> dict | None:
    """Бой, который будет после указанного (для призыва «пиши, за кого болеешь»)."""
    rnd = current_round(t)
    idx = next((i for i, m in enumerate(rnd) if m["id"] == match["id"]), None)
    if idx is not None and idx + 1 < len(rnd):
        return rnd[idx + 1]
    return None   # следующий раунд ещё не сформирован


def fan_bonus(t: dict, spider_id: str) -> float:
    """Бонус к силе от голосов: доля голосов бойца среди всех, масштабированная до FAN_BONUS_MAX."""
    votes = t.get("fan_votes", {})
    total = sum(votes.values())
    if not total:
        return 0.0
    return FAN_BONUS_MAX * votes.get(spider_id, 0) / total


def alive(t: dict) -> set[str]:
    """Бойцы, ещё не выбывшие из турнира."""
    out = set()
    for m in current_round(t):
        if m["winner"]:
            out.add(m["winner"])
        else:
            out.update((m["a"], m["b"]))
    return out


def add_votes(t: dict, votes: dict[str, int]) -> None:
    still_in = alive(t)
    for sid, n in votes.items():
        if sid not in still_in:
            continue
        t["fan_votes"][sid] = t["fan_votes"].get(sid, 0) + int(n)


def record_result(t: dict, match_id: str, winner: str, video_id: str | None = None) -> None:
    for m in current_round(t):
        if m["id"] == match_id:
            m["winner"] = winner
            m["video_id"] = video_id
            # голоса за выбывшего сгорают, за победителя — уменьшаются вдвое
            loser = m["b"] if winner == m["a"] else m["a"]
            t["fan_votes"].pop(loser, None)
            if winner in t["fan_votes"]:
                t["fan_votes"][winner] //= 2
            return
    raise KeyError(match_id)


def bracket_lines(t: dict, names: dict[str, str]) -> list[str]:
    """Текстовая сетка для описания ролика."""
    lines = [f"Турнир №{t['number']}"]
    for rnd in t["rounds"]:
        lines.append(f"— {rnd[0]['round']}:")
        for m in rnd:
            a, b = names[m["a"]], names[m["b"]]
            if m["winner"]:
                w = names[m["winner"]]
                lines.append(f"  {a} vs {b} → {w}")
            else:
                lines.append(f"  {a} vs {b}")
    if t["champion"]:
        lines.append(f"Чемпион: {names[t['champion']]}")
    return lines
