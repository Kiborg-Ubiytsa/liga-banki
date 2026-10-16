"""Заголовок, описание, теги и первый комментарий.

Без спойлеров: всё строится только из того, что известно до боя (участники, этап, паук
из интро). Итог боя — кто победил, сколько слопал, насколько вырос — сюда не попадает.

Словарь безопасный для рекламы и модерации: «вылет», «слопал», без крови и насилия.
В тематическом сезоне (lab["theme"]) — эмодзи в заголовке, строка о теме, свои хэштеги и теги.
"""
from __future__ import annotations

from . import themes
from .brand import BRAND


def _loc(lab: dict) -> str:
    return themes.get(lab.get("theme"))["locations"][lab["location"]]["name"]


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


def title(style: str, lab: dict, spot: dict | None, by_id: dict[str, dict], final: bool) -> str:
    loc = _loc(lab)
    prefix = themes.get(lab.get("theme"))["post"]["title_prefix"]
    if style == "story":
        t = _story(spot, by_id, final)
    elif style == "question":
        t = "Кто станет чемпионом Лиги Банки?" if final else f"12 пауков, {loc}. Кто останется?"
    else:
        t = f"{lab['title_label']}: 12 лучших, останется один" if final \
            else f"{lab['title_label']}: из банки выйдет один"
    return (prefix + t[:88 - len(prefix)] + " #shorts")[:100]


def description(lab: dict, slots: list[dict], standings: list[str], hashtags: list[str]) -> str:
    """standings — положение в сезоне ДО этого боя: после боя в нём уже стоял бы победитель."""
    cast = ", ".join(s["name"] for s in slots)
    loc = _loc(lab)
    post = themes.get(lab.get("theme"))["post"]
    parts = [
        f"{BRAND} · {lab['title_label']} · локация: {loc}.",
        *([post["desc"]] if post["desc"] else []),
        "12 голодных пауков в одной банке — останется только один.",
        f"Участники: {cast}.",
        "",
        "Правила банки: голодный — злее, слабый удирает, слопал — вырос, последний — чемпион. "
        "Это компьютерная симуляция (агентная модель), живые животные не участвуют. "
        "Все персонажи вымышлены, совпадения случайны.",
        "",
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку "
        "(до +15% к размеру) в его следующем бою, а любимцы зрителей среди выбывших получают wildcard "
        "в финал сезона.",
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
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку в его следующем бою.",
        "",
        " ".join(hashtags),
    ])[:4900]


def tags(slots: list[dict], theme: str | None = None) -> list[str]:
    base = ["лига банки", "пауки", "пауки в банке", "битва пауков", "симуляция", "spiders",
            "spider battle", "турнир", "анимация"]
    return base + themes.get(theme)["post"]["tags"] + [s["name"] for s in slots[:6]]


def first_comment(lab: dict, final: bool) -> str:
    pre = themes.get(lab.get("theme"))["post"]["comment_prefix"]
    if final:
        return pre + "Новый сезон Лиги Банки скоро! За кого будешь болеть? Пиши имя — голоса дают подкормку в бою."
    return pre + (f"{lab['next_label']}. Кого из выбывших вернуть в финал сезона? "
                  "Пиши имя паука — голоса решают 8 wildcard-мест!")
