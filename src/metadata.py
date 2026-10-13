"""Заголовок, описание, теги и первый комментарий ролика (строятся по итогам боя)."""
from __future__ import annotations


def _times(g: float) -> str:
    return f"{g:.1f}".replace(".", ",")


def title(style: str, lab: dict, result: dict, names: dict[str, str], final: bool) -> str:
    w = names[result["winner"]]
    if style == "story":
        if final:
            t = f"{w} — чемпион банки! Финал сезона"
        elif result["champ_rank"] <= 1:
            t = f"Самый мелкий паук в банке: {w} съел {result['champ_kills']}"
        elif result["growth"] >= 2.0:
            t = f"{w} вырос в {_times(result['growth'])} раза за один бой"
        else:
            t = f"{w} против 11 голодных пауков"
    elif style == "question":
        t = "Финал: кто станет чемпионом банки?" if final else "Кто выживет из 12 голодных пауков?"
    else:
        t = f"{lab['label']}: 12 лучших, выживет один" if final else f"{lab['label']}: из банки выйдет один"
    return (t[:88] + " #shorts")[:100]


def description(lab: dict, result: dict, names: dict[str, str], slots: list[dict],
                standings: list[str], hashtags: list[str]) -> str:
    cast = ", ".join(s["name"] for s in slots)
    parts = [
        f"{lab['label']}. 12 голодных пауков в одной банке — выживет только один.",
        f"Участники: {cast}.",
        "",
        "Это компьютерная симуляция (агентная модель: голод, охота, бегство, драка). "
        "Живые животные не участвуют.",
        "",
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку "
        "(до +15% к размеру) в его следующем бою, а самые любимые выбывшие получают wildcard в финал сезона.",
        "",
        *standings,
        "",
        lab["next_label"],
        "",
        " ".join(hashtags),
    ]
    return "\n".join(parts)[:4900]


def tags(slots: list[dict]) -> list[str]:
    base = ["пауки", "пауки в банке", "бой пауков", "битва пауков", "симуляция", "spiders",
            "spider fight", "турнир"]
    return base + [s["name"] for s in slots[:6]]


def first_comment(lab: dict, final: bool) -> str:
    if final:
        return "Новый сезон скоро! За кого будешь болеть? Пиши имя — голоса дают подкормку в бою."
    return (f"{lab['next_label']}. Кого из выбывших вернуть в финал сезона? "
            "Пиши имя паука — голоса решают wildcard!")
