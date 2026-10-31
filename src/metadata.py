"""Заголовок, описание, теги и первый комментарий.

Без спойлеров: всё строится только из того, что известно до боя (участники, этап, паук
из интро). Итог боя — кто победил, сколько слопал, насколько вырос — сюда не попадает.

Словарь безопасный для рекламы и модерации: «вылет», «слопал», без крови и насилия.
В тематическом сезоне (lab["theme"]) — эмодзи в заголовке, строка о теме, свои хэштеги и теги.

Премьера сезона (первый отбор) и финал — события: заголовок начинается с «🆕 СЕЗОН N СТАРТУЕТ:»
или «🏆 ФИНАЛ СЕЗОНА N:» (тема может задать свои post.premiere_prefix / post.final_prefix),
первая строка описания и первый комментарий — про событие.
"""
from __future__ import annotations

from . import cta, themes
from .brand import BRAND


EVENT_PREFIX = {"premiere": "🆕 СЕЗОН {n} СТАРТУЕТ: ", "final": "🏆 ФИНАЛ СЕЗОНА {n}: "}


def _loc(lab: dict) -> str:
    return themes.get(lab.get("theme"))["locations"][lab["location"]]["name"]


def kind(lab: dict, final: bool = False) -> str:
    """premiere / qualifier / final; для старых записей без lab["kind"] — по флагу final."""
    return lab.get("kind") or ("final" if final else "qualifier")


def season_no(lab: dict) -> int | str:
    return lab.get("season") or (lab.get("bracket") or {}).get("season") or ""


def title_prefix(lab: dict, final: bool = False) -> str:
    post = themes.get(lab.get("theme"))["post"]
    k = kind(lab, final)
    if k in EVENT_PREFIX:
        tpl = post.get(f"{k}_prefix") or (post["title_prefix"] + EVENT_PREFIX[k])
        return tpl.format(n=season_no(lab))
    return post["title_prefix"]


def _story(spot: dict | None, by_id: dict[str, dict], final: bool) -> str:
    """Название про паука из интро. Он выбран до боя и побеждает не чаще остальных."""
    if not spot or spot.get("id") not in by_id:
        return "Кто станет чемпионом Лиги Банки?" if final else "12 голодных пауков в одной банке. Кто выйдет?"
    s = by_id[spot["id"]]
    name, fem = s["name"], s.get("g") == "f"
    tail = "Станет чемпионом?" if final else "Выйдет из банки?"
    t = {
        "big": f"Самый крупный паук — {name}. {tail}",
        "small": f"Самый мелкий паук — {name}. Есть шанс?",
        "fan": f"{name} — {'любимица' if fem else 'любимец'} зрителей. {tail}",
        "wild": f"{name} {'вернулась' if fem else 'вернулся'} в финал по голосам зрителей. Зря?",
        "crown": f"{name} в короне против 11 голодных пауков. {tail}",
    }.get(spot.get("reason"))
    return t or f"{name} против 11 голодных пауков. {tail}"


FORMAT_TITLES = {
    "duel": ["{m}: кто кого?", "{m}. Выйдет только один", "{m} — на кого ставишь?"],
    "boss": ["{m}: выстоит?", "Босс или толпа? {m}", "{m}. На кого ставишь?"],
    "team": ["{m}: стенка на стенку", "{m}. Чья команда выживет?", "Стенка на стенку: {m}"],
    "royale": ["12 пауков, одна корона. Кто заберёт?", "Битва двенадцати. Кто заберёт корону?"],
}


def title(style: str, lab: dict, spot: dict | None, by_id: dict[str, dict], final: bool) -> str:
    """Название по сути боя: «Бумер против Зумера: кто кого?» (форматы — src/formats.py).
    Для старых записей без формата — прежние варианты."""
    k = kind(lab, final)
    final = k == "final"
    prefix = title_prefix(lab, final)
    fmt = lab.get("format")
    if fmt in FORMAT_TITLES and (lab.get("matchup") or fmt == "royale"):
        opts = FORMAT_TITLES[fmt]
        i = sum(map(ord, lab.get("matchup", "") + str(lab.get("season", "")))) % len(opts)
        t = opts[i].format(m=lab.get("matchup", ""))
        return (prefix + _fit(t, 91 - len(prefix)) + " #shorts")[:100]
    loc = _loc(lab)
    if style == "story":
        t = _story(spot, by_id, final)
    elif style == "question":
        t = ("Кто заберёт корону Лиги Банки?" if final
             else f"12 пауков, {loc}. Кто первым пройдёт в финал?" if k == "premiere"
             else f"12 пауков, {loc}. Кто останется?")
    elif final:
        t = "12 лучших пауков, корона одна"
    elif k == "premiere":
        t = "первый отбор, из банки выйдет один"
    else:
        t = f"{lab['title_label']}: из банки выйдет один"
    return (prefix + _fit(t, 91 - len(prefix)) + " #shorts")[:100]


def _fit(t: str, limit: int) -> str:
    """Укоротить по границе слова (YouTube: ≤100 знаков вместе с « #shorts»)."""
    if len(t) <= limit:
        return t
    cut = t[:limit - 1].rsplit(" ", 1)[0].rstrip(".,:;—- ")
    return cut + "…"


FORMAT_LINES = {
    "duel": "Дуэль: два паука, одна банка — выйдет только один.",
    "boss": "Босс: один огромный паук против десяти мелких. Выстоит — или толпа задавит?",
    "team": "Стенка на стенку: четыре на четыре, своих не трогают. Выживет одна команда.",
    "royale": "Битва двенадцати: все против всех, останется только один.",
}


def _cast(lab: dict, slots: list[dict]) -> list[str]:
    fmt = lab.get("format")
    if fmt == "team":
        tn = lab.get("team_names") or [{"nom": "Красные"}, {"nom": "Синие"}]
        out = []
        for t in (0, 1):
            who = [s["name"] for s in slots if s.get("team") == t]
            out.append(f"{tn[t]['nom']}: {', '.join(who)}.")
        return out
    if fmt == "boss":
        b = next((s["name"] for s in slots if s.get("boss")), "?")
        return [f"Босс: {b}. Толпа: {', '.join(s['name'] for s in slots if not s.get('boss'))}."]
    if fmt == "duel":
        return [f"В банке: {slots[0]['name']} ({slots[0].get('tag', '')}) и {slots[1]['name']} "
                f"({slots[1].get('tag', '')})."]
    return [f"Участники: {', '.join(s['name'] for s in slots)}."]


def description(lab: dict, slots: list[dict], standings: list[str], hashtags: list[str],
                goal: dict | None = None) -> str:
    """standings — положение в сезоне ДО этого боя: после боя в нём уже стоял бы победитель.
    goal — cta.goal(...): подписка и «1000 подписчиков → новый режим»."""
    loc = _loc(lab)
    post = themes.get(lab.get("theme"))["post"]
    k, n = kind(lab), season_no(lab)
    fmt = lab.get("format") or "royale"
    if k == "final":
        event = [f"🏆 ФИНАЛ СЕЗОНА {n} — {loc}. Победители отборов и лучшие по съеденному за сезон "
                 "в одной банке, корона — одна."]
    elif k == "premiere":
        event = [f"🆕 Сезон {n} стартует!"]
        if lab.get("prev_champ"):
            event.append(f"👑 Действующий чемпион — {lab['prev_champ']}.")
    else:
        event = []
    card = lab.get("next_card") or {}
    nxt = []
    if card.get("guess") and card.get("line") and k != "final":
        nxt = [f"⏭ {card.get('head', 'Следующий бой').capitalize()}: {card['line'].replace(' VS ', ' vs ')}. "
               "Кто победит? Пиши в комментариях — ники угадавших покажем прямо в ролике 🎯"]
    parts = [
        *event,
        f"{BRAND} · {lab['title_label']} · {lab.get('matchup') or ''} · локация: {loc}.".replace(" ·  ·", " ·"),
        *([post["desc"]] if post["desc"] else []),
        FORMAT_LINES.get(fmt, FORMAT_LINES["royale"]),
        *_cast(lab, slots),
        "",
        "Правила банки: голодный — злее, слабый удирает, слопал — вырос. "
        "Это компьютерная симуляция (агентная модель), живые животные не участвуют. "
        "Все персонажи вымышлены, совпадения случайны.",
        "",
        *nxt,
        *([""] if nxt else []),
        *cta.description_lines(goal or cta.goal(None)),
        "",
        *standings,
        "",
        lab["next_label"],
        "",
        " ".join(list(hashtags) + post["hashtags"]),
    ]
    return "\n".join(parts)[:4900]


def fallback_description(episode_label: str, hashtags: list[str]) -> str:
    """Описание для повторной загрузки старого ролика, у которого не сохранилось исходное."""
    return "\n".join([
        f"{BRAND} · {episode_label}.",
        "12 голодных пауков в одной банке — останется только один.",
        "",
        "Правила банки: голодный — злее, слабый удирает, слопал — вырос, последний — чемпион. "
        "Это компьютерная симуляция (агентная модель), живые животные не участвуют. "
        "Все персонажи вымышлены, совпадения случайны.",
        "",
        "Кто победит? Пиши в комментариях — ники угадавших показываем в роликах.",
        "",
        " ".join(hashtags),
    ])[:4900]


EVENT_TAGS = {"premiere": ["новый сезон", "старт сезона"], "final": ["финал", "финал сезона", "чемпион"]}
FORMAT_TAGS = {"duel": ["дуэль", "один на один"], "boss": ["босс", "босс против толпы"],
               "team": ["стенка на стенку", "команда на команду"], "royale": ["королевская битва"]}


def tags(slots: list[dict], theme: str | None = None, kind: str | None = None, fmt: str | None = None) -> list[str]:
    base = ["лига банки", "пауки", "пауки в банке", "битва пауков", "симуляция", "spiders",
            "spider battle", "турнир", "анимация"]
    return (base + EVENT_TAGS.get(kind, []) + FORMAT_TAGS.get(fmt, []) + themes.get(theme)["post"]["tags"]
            + [s["name"] for s in slots[:6]])


def first_comment(lab: dict, final: bool, goal: dict | None = None) -> str:
    """Первый комментарий: «кто победит в следующем бою?» (ники угадавших — в ролике) и «1000 подписчиков»."""
    return _comment(lab, final) + "\n\n" + cta.comment_line(goal or cta.goal(None))


def _comment(lab: dict, final: bool) -> str:
    pre = themes.get(lab.get("theme"))["post"]["comment_prefix"]
    k, n = kind(lab, final), season_no(lab)
    card = lab.get("next_card") or {}
    if k == "final":
        nxt = f"Сезон {n + 1}" if isinstance(n, int) else "Новый сезон"
        return pre + f"🏆 Финал сезона{' ' + str(n) if n else ''}! Угадал чемпиона? {nxt} — уже в следующем выпуске."
    if card.get("guess") and card.get("line"):
        return pre + (f"⏭ {card.get('head', 'Следующий бой').capitalize()}: {card['line'].replace(' VS ', ' vs ')}. "
                      "Кто победит? Пиши в ответ — ники угадавших покажем прямо в ролике 🎯")
    return pre + f"{lab['next_label']}. Кто победит? Пиши в комментах — угадавших покажем в ролике 🎯"
