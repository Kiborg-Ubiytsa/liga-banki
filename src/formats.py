"""Форматы боёв: дуэль, босс, стенка на стенку и битва двенадцати (config/formats.yaml).

Спецификация выпуска (spec) — что известно до боя и что анонсируют в конце предыдущего ролика:
    {"format": "duel" | "boss" | "team" | "royale",
     "ids": [id в порядке слотов],
     "teams": [0/1 для каждого слота] (team, boss) или None,
     "team_names": [{"nom", "gen"}, {"nom", "gen"}] (team) или None,
     "boss": id (boss) или None,
     "announced": id ролика, в конце которого этот бой анонсировали (для «угадавших»)}

Исход для угадывания (outcome_key): дуэль и битва — id победителя; босс — "boss" или "crowd";
стенка — "0" или "1" (команда). Проходит в финал (qualifier): победитель дуэли/битвы; босс,
если выстоял, иначе тот, кто его добил; в стенке — лучший в победившей команде (больше всех съел).
"""
from __future__ import annotations

import random
import re
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "formats.yaml"

QUALIFIER_FORMATS = ("duel", "boss", "team")
FORMATS = {
    # n — пауков в банке; min_kills — сколько вылетов нужно, чтобы бой состоялся;
    # target — желаемая длина всего ролика (с концовкой), с, по оси бандита length
    "duel": {"n": 2, "min_kills": 1, "target": {"tight": 18, "normal": 22, "loose": 27}},
    "boss": {"n": 11, "min_kills": 4, "target": {"tight": 23, "normal": 28, "loose": 33}},
    "team": {"n": 8, "min_kills": 4, "target": {"tight": 22, "normal": 27, "loose": 32}},
    "royale": {"n": 12, "min_kills": 6, "target": {"tight": 27, "normal": 32, "loose": 38}},
}
TEAM_SIZE = 4
BOSS_SMALL = 10
CROWD = {"nom": "Сборная", "gen": "Сборной"}


@lru_cache(maxsize=1)
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}


def n_slots(fmt: str) -> int:
    return FORMATS[fmt]["n"]


def target_len(fmt: str, length: str | None) -> float:
    t = FORMATS[fmt]["target"]
    return float(t.get(length or "normal", t["normal"]))


def gen_case(s: dict) -> str:
    """Родительный падеж имени («против Нейронки»). У одушевлённых мужских он равен винительному."""
    over = (cfg().get("gen") or {}).get(s["id"])
    if over:
        return over
    acc = s.get("acc") or s["name"]
    if acc.endswith("у"):
        stem = acc[:-1]
        return stem + ("и" if stem[-1:] in "гкхжчшщ" else "ы")
    if acc.endswith("ю"):
        return acc[:-1] + "и"
    return acc


def team_of(sid: str) -> str | None:
    for key, t in (cfg().get("teams") or {}).items():
        if sid in t.get("ids", []):
            return key
    return None


# ------------------------------------------------------------------ план сезона
def _fresh(pool: list[str], used: set[str], k: int, rng: random.Random, exclude: set[str] = frozenset()) -> list[str]:
    """k пауков из пула: сначала те, кто в этом сезоне ещё не дрался."""
    a = [s for s in pool if s not in used and s not in exclude]
    b = [s for s in pool if s in used and s not in exclude]
    rng.shuffle(a)
    rng.shuffle(b)
    return (a + b)[:k]


def plan_duel(pool: list[str], used: set[str], done: list[str], rng: random.Random,
              exclude: set[str] = frozenset()) -> dict:
    inpool = set(pool) - set(exclude)
    pairs = [p for p in (cfg().get("rivals") or []) if p[0] in inpool and p[1] in inpool and p[0] != p[1]]
    key = lambda p: "|".join(sorted(p))                      # noqa: E731
    fresh = [p for p in pairs if key(p) not in set(done)] or pairs
    unused = [p for p in fresh if p[0] not in used and p[1] not in used]
    cand = unused or fresh
    if cand:
        a, b = rng.choice(cand)
    else:
        a, b = _fresh(pool, used, 2, rng, exclude)
    ids = [a, b]
    rng.shuffle(ids)
    return {"format": "duel", "ids": ids, "teams": None, "team_names": None, "boss": None}


def plan_boss(pool: list[str], used: set[str], rng: random.Random, exclude: set[str] = frozenset()) -> dict:
    ids = _fresh(pool, used, 1 + BOSS_SMALL, rng, exclude)
    boss = ids[0]
    rng.shuffle(ids)
    return {"format": "boss", "ids": ids, "teams": [0 if s == boss else 1 for s in ids],
            "team_names": [{"nom": "Босс", "gen": "Босса"}, {"nom": "Толпа", "gen": "Толпы"}], "boss": boss}


def plan_team(pool: list[str], used: set[str], rng: random.Random, exclude: set[str] = frozenset()) -> dict:
    groups = cfg().get("teams") or {}
    inpool = [s for s in pool if s not in exclude]
    members = {k: [s for s in inpool if s in t.get("ids", [])] for k, t in groups.items()}
    ok = [k for k, m in members.items() if len(m) >= TEAM_SIZE]
    if len(ok) >= 2:
        # реже бравшиеся в этом сезоне группы — вперёд
        ok.sort(key=lambda k: (sum(1 for s in members[k] if s in used), rng.random()))
        ka, kb = ok[0], ok[1]
        A = _fresh(members[ka], used, TEAM_SIZE, rng)
        B = _fresh(members[kb], used, TEAM_SIZE, rng)
        names = [{"nom": groups[ka]["nom"], "gen": groups[ka]["gen"]},
                 {"nom": groups[kb]["nom"], "gen": groups[kb]["gen"]}]
    else:                                                    # ростер не делится на группы — сборные
        ids = _fresh(inpool, used, 2 * TEAM_SIZE, rng)
        A, B = ids[:TEAM_SIZE], ids[TEAM_SIZE:]
        names = [{"nom": "Красные", "gen": "Красных"}, {"nom": "Синие", "gen": "Синих"}]
    slots = [(s, 0) for s in A] + [(s, 1) for s in B]
    rng.shuffle(slots)
    return {"format": "team", "ids": [s for s, _ in slots], "teams": [t for _, t in slots],
            "team_names": names, "boss": None}


def plan_final(qualified: list[str], season_kills: dict, pool: list[str], rng: random.Random) -> dict:
    """Финал: победители отборов + лучшие по съеденному за сезон (при равенстве — случайно)."""
    n = FORMATS["royale"]["n"]
    ids = list(dict.fromkeys(qualified))[:n]
    rest = [s for s in pool if s not in ids]
    rng.shuffle(rest)
    rest.sort(key=lambda s: -season_kills.get(s, 0))
    ids += rest[:n - len(ids)]
    rng.shuffle(ids)
    return {"format": "royale", "ids": ids, "teams": None, "team_names": None, "boss": None, "final": True}


def plan(fmt: str, pool: list[str], used: set[str], done_rivals: list[str], rng: random.Random,
         exclude: set[str] = frozenset()) -> dict:
    if fmt == "duel":
        return plan_duel(pool, used, done_rivals, rng, exclude)
    if fmt == "boss":
        return plan_boss(pool, used, rng, exclude)
    return plan_team(pool, used, rng, exclude)


# ------------------------------------------------------------------ подписи
def sides(spec: dict, names: dict[str, str]) -> tuple[str, str]:
    """Две стороны для «X vs Y» (у битвы двенадцати сторон нет)."""
    f = spec["format"]
    if f == "duel":
        return names[spec["ids"][0]], names[spec["ids"][1]]
    if f == "boss":
        return f"Босс {names[spec['boss']]}", "Толпа"
    if f == "team":
        return spec["team_names"][0]["nom"], spec["team_names"][1]["nom"]
    return "", ""


def matchup(spec: dict, names: dict[str, str], by_id: dict[str, dict] | None = None) -> str:
    """«Бумер против Зумера», «Босс Скуф против десятерых», «Айтишники против Офиса», «12 пауков…»."""
    f = spec["format"]
    if f == "duel":
        a, b = spec["ids"]
        gb = gen_case(by_id[b]) if by_id and b in by_id else names[b]
        return f"{names[a]} против {gb}"
    if f == "boss":
        return f"Босс {names[spec['boss']]} против десятерых"
    if f == "team":
        t = spec["team_names"]
        return f"{t[0]['nom']} против {t[1]['gen']}"
    return "12 пауков, одна корона"


def stakes(spec: dict) -> tuple[str, str]:
    """Ставки формата для первой секунды: (крупно, мелко)."""
    f = spec["format"]
    if f == "duel":
        return "ОДИН НА ОДИН", "выйдет только один"
    if f == "boss":
        return "БОСС ИЛИ ТОЛПА?", "один огромный против десяти мелких"
    if f == "team":
        return "СТЕНКА НА СТЕНКУ", "четыре на четыре. выживет одна команда"
    return "ВЫЖИВЕТ ОДИН", "12 пауков — одна корона"


def question(spec: dict) -> str:
    f = spec["format"]
    if f == "boss":
        return "выстоит босс или толпа?"
    if f == "team":
        return "какая команда победит?"
    if spec.get("final"):
        return "кто заберёт корону?"
    return "кто победит?"


def next_card(spec: dict | None, names: dict[str, str], season: int | None = None) -> dict:
    """Карточка «следующий бой» в конце ролика."""
    if not spec:
        nxt = f"СЕЗОН {season + 1}" if isinstance(season, int) else "НОВЫЙ СЕЗОН"
        return {"head": "ДАЛЬШЕ", "line": f"{nxt} — В СЛЕДУЮЩЕМ ВЫПУСКЕ", "q": "подпишись, чтобы не пропустить",
                "guess": False}
    if spec.get("final") or spec["format"] == "royale":
        return {"head": "ДАЛЬШЕ — ФИНАЛ СЕЗОНА", "line": "12 ЛУЧШИХ · ОДНА КОРОНА",
                "q": "кто заберёт корону? пиши в комментах", "guess": True}
    a, b = sides(spec, names)
    return {"head": "СЛЕДУЮЩИЙ БОЙ", "line": f"{a.upper()} vs {b.upper()}",
            "q": question(spec) + " пиши в комментах", "guess": True}


# ------------------------------------------------------------------ угадывания
_OBSCENE = re.compile(r"ху[йеёя]|пизд|[её]б[аеуы]|бля|сук[аи]|муда|пидор|залуп|гандон|шлюх|fuck|shit|nigg|porn|"
                      r"sex|секс|порн|http|www\.|t\.me|\.com|\.ru", re.I)


def safe_nick(author: str, limit: int = 16) -> str | None:
    """Ник для кадра: без мата и ссылок, не длиннее limit (иначе обрезается с «…»)."""
    a = (author or "").strip()
    if not a or _OBSCENE.search(a):
        return None
    a = re.sub(r"[^\w@.\-]", "", a)
    if len(a.lstrip("@")) < 2:
        return None
    if not a.startswith("@"):
        a = "@" + a
    return a if len(a) <= limit else a[:limit - 1] + "…"


def _stem(name: str) -> str:
    n = name.replace("ё", "е").replace("Ё", "Е")
    low = n.lower()
    if low[-1] in "аяьйо":
        return n[:-1]
    if low.endswith(("ок", "ек")):
        return n[:-2]
    return n


def options(spec: dict, by_id: dict[str, dict]) -> list[dict]:
    """Варианты ответа: {"key", "label", "pats": [regex…], "strict": имя только с заглавной/после «за»}."""
    f = spec["format"]

    def name_pats(sid):
        return [_stem(by_id[sid]["name"])] if sid in by_id else []

    if f == "duel":
        return [{"key": sid, "label": by_id[sid]["name"], "words": name_pats(sid), "strict": False}
                for sid in spec["ids"] if sid in by_id]
    if f == "boss":
        return [{"key": "boss", "label": "босс", "words": ["босс", "Босс"] + name_pats(spec["boss"]), "strict": False},
                {"key": "crowd", "label": "толпа", "words": ["толп", "мелк", "мелоч", "десят", "малыш"],
                 "strict": False}]
    if f == "team":
        out = []
        for t in (0, 1):
            tn = spec["team_names"][t]["nom"]
            words = [_stem(tn)[:6]] + [w for sid, tt in zip(spec["ids"], spec["teams"]) if tt == t
                                        for w in name_pats(sid)]
            out.append({"key": str(t), "label": tn, "words": words, "strict": False})
        return out
    return [{"key": sid, "label": by_id[sid]["name"], "words": name_pats(sid), "strict": True}
            for sid in spec["ids"] if sid in by_id]


def match_guesses(spec: dict, comments: list[dict], by_id: dict[str, dict]) -> dict[str, list[str]]:
    """{ключ исхода: [ники]} — один ответ на автора (первый по времени), неоднозначные не считаются."""
    opts = options(spec, by_id)
    pats = []
    for o in opts:
        rx = []
        for w in o["words"]:
            w2 = w.replace("ё", "е").replace("Ё", "Е")
            if o["strict"] and w2[:1].isupper():          # имя-слово («Лайк», «Бот»): с заглавной или после «за»
                rx.append(re.compile(r"(?<!\w)" + re.escape(w2)))
                rx.append(re.compile(r"(?<!\w)за\s+" + re.escape(w2.lower())))
            else:
                rx.append(re.compile(r"(?<!\w)" + re.escape(w2.lower()), re.I))
        pats.append((o["key"], rx))
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for c in sorted(comments, key=lambda c: c.get("at") or ""):
        author = (c.get("author") or "").strip()
        if not author or author in seen:
            continue
        txt = (c.get("text") or "").replace("ё", "е").replace("Ё", "Е")
        hit = [k for k, rx in pats if any(r.search(txt) for r in rx)]
        if len(hit) != 1:
            continue
        seen.add(author)
        out.setdefault(hit[0], []).append(author)
    return out


def outcome_key(spec: dict, winner_id: str, alive_teams: set[int] | None = None) -> str:
    f = spec["format"]
    if f == "boss":
        return "boss" if alive_teams == {0} else "crowd"
    if f == "team":
        return str(min(alive_teams)) if alive_teams else "0"
    return winner_id


def guess_line(nicks: list[str], limit: int = 3) -> str:
    shown = [n for n in (safe_nick(a) for a in nicks) if n][:limit]
    if not shown:
        return ""
    more = len(nicks) - len(shown)
    return ", ".join(shown) + (f" и ещё {more}" if more > 0 else "")
