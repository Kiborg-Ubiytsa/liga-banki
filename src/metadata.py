"""Заголовок, описание, теги и первый комментарий (строятся по итогам боя).

Словарь безопасный для рекламы и модерации: «вылет», «слопал», без крови и насилия.
"""
from __future__ import annotations

from .brand import BRAND, LOCATIONS


def _times(g: float) -> str:
    return f"{g:.1f}".replace(".", ",")


def title(style: str, lab: dict, result: dict, by_id: dict[str, dict], final: bool) -> str:
    w = by_id[result["winner"]]
    name, fem = w["name"], w.get("g") == "f"
    ate = "слопала" if fem else "слопал"
    loc = LOCATIONS[lab["location"]]["name"]
    if style == "story":
        if final:
            t = f"{name} — {'чемпионка' if fem else 'чемпион'} Лиги Банки!"
        elif result["champ_rank"] <= 1:
            t = f"Самый мелкий в банке: {name} {ate} {result['champ_kills']}"
        elif result["growth"] >= 2.0:
            t = f"{name} {'выросла' if fem else 'вырос'} в {_times(result['growth'])} раза за один бой"
        else:
            t = f"{name} против 11 голодных пауков"
    elif style == "question":
        t = "Кто станет чемпионом Лиги Банки?" if final else f"12 пауков, {loc}. Кто останется?"
    else:
        t = f"{lab['title_label']}: 12 лучших, останется один" if final \
            else f"{lab['title_label']}: из банки выйдет один"
    return (t[:88] + " #shorts")[:100]


def description(lab: dict, result: dict, slots: list[dict], standings: list[str], hashtags: list[str]) -> str:
    cast = ", ".join(s["name"] for s in slots)
    loc = LOCATIONS[lab["location"]]["name"]
    parts = [
        f"{BRAND} · {lab['title_label']} · локация: {loc}.",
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
        " ".join(hashtags),
    ]
    return "\n".join(parts)[:4900]


def fallback_description(episode_label: str, winner: str, hashtags: list[str]) -> str:
    """Описание для повторной загрузки старого ролика, у которого не сохранилось исходное."""
    return "\n".join([
        f"{BRAND} · {episode_label}.",
        "12 голодных пауков в одной банке — останется только один.",
        f"Победитель: {winner}.",
        "",
        "Правила банки: голодный — злее, слабый удирает, слопал — вырос, последний — чемпион. "
        "Это компьютерная симуляция (агентная модель), живые животные не участвуют. "
        "Все персонажи вымышлены, совпадения случайны.",
        "",
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку в его следующем бою.",
        "",
        " ".join(hashtags),
    ])[:4900]


def tags(slots: list[dict]) -> list[str]:
    base = ["лига банки", "пауки", "пауки в банке", "битва пауков", "симуляция", "spiders",
            "spider battle", "турнир", "анимация"]
    return base + [s["name"] for s in slots[:6]]


def first_comment(lab: dict, final: bool) -> str:
    if final:
        return "Новый сезон Лиги Банки скоро! За кого будешь болеть? Пиши имя — голоса дают подкормку в бою."
    return (f"{lab['next_label']}. Кого из выбывших вернуть в финал сезона? "
            "Пиши имя паука — голоса решают 8 wildcard-мест!")
