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


def title(style: str, lab: dict, spot: dict | None, by_id: dict[str, dict], final: bool) -> str:
    loc = _loc(lab)
    k = kind(lab, final)
    final = k == "final"
    prefix = title_prefix(lab, final)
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


def description(lab: dict, slots: list[dict], standings: list[str], hashtags: list[str],
                goal: dict | None = None) -> str:
    """standings — положение в сезоне ДО этого боя: после боя в нём уже стоял бы победитель.
    goal — cta.goal(...): лайк = подкормка, подписка и «1000 подписчиков → новый режим»."""
    loc = _loc(lab)
    post = themes.get(lab.get("theme"))["post"]
    k, n = kind(lab), season_no(lab)
    if k == "final":
        qual = [s["name"] for s in slots if not s.get("wildcard")]
        wild = [s["name"] for s in slots if s.get("wildcard")]
        event = [f"🏆 ФИНАЛ СЕЗОНА {n} — {loc}. Победители отборов и любимцы зрителей в одной банке, "
                 "корона — одна."]
        cast = [f"Победители отборов: {', '.join(qual)}.", *([f"По голосам зрителей: {', '.join(wild)}."]
                                                              if wild else [])]
    else:
        event = []
        if k == "premiere":
            event = [f"🆕 Сезон {n} стартует! Отбор #1 из 4 — {loc}."]
            if lab.get("prev_champ"):
                event.append(f"👑 Действующий чемпион — {lab['prev_champ']}.")
        cast = [f"Участники: {', '.join(s['name'] for s in slots)}."]
    parts = [
        *event,
        f"{BRAND} · {lab['title_label']} · локация: {loc}.",
        *([post["desc"]] if post["desc"] else []),
        "12 голодных пауков в одной банке — останется только один.",
        *cast,
        "",
        "Правила банки: голодный — злее, слабый удирает, слопал — вырос, последний — чемпион. "
        "Это компьютерная симуляция (агентная модель), живые животные не участвуют. "
        "Все персонажи вымышлены, совпадения случайны.",
        "",
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку "
        "(до +15% к размеру) в его следующем бою, а любимцы зрителей среди выбывших получают wildcard "
        "в финал сезона.",
        "",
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
        "Болей за паука в комментариях — напиши его имя. Голоса превращаются в подкормку в его следующем бою.",
        "",
        " ".join(hashtags),
    ])[:4900]


EVENT_TAGS = {"premiere": ["новый сезон", "старт сезона"], "final": ["финал", "финал сезона", "чемпион"]}


def tags(slots: list[dict], theme: str | None = None, kind: str | None = None) -> list[str]:
    base = ["лига банки", "пауки", "пауки в банке", "битва пауков", "симуляция", "spiders",
            "spider battle", "турнир", "анимация"]
    return base + EVENT_TAGS.get(kind, []) + themes.get(theme)["post"]["tags"] + [s["name"] for s in slots[:6]]


def first_comment(lab: dict, final: bool, goal: dict | None = None) -> str:
    """Первый комментарий: голосование + лайк = подкормка и «1000 подписчиков → новый режим»."""
    return _comment(lab, final) + "\n\n" + cta.comment_line(goal or cta.goal(None))


def _comment(lab: dict, final: bool) -> str:
    pre = themes.get(lab.get("theme"))["post"]["comment_prefix"]
    k, n = kind(lab, final), season_no(lab)
    if k == "final":
        nxt = f"Сезон {n + 1}" if isinstance(n, int) else "Новый сезон"
        return pre + (f"🏆 Финал сезона{' ' + str(n) if n else ''}! Кто достоин короны? {nxt} — уже в следующем "
                      "выпуске: пиши, за кого будешь болеть, — голоса дают подкормку в бою.")
    if k == "premiere":
        return pre + (f"🆕 Сезон {n} стартовал! Это первый из 4 отборов. За кого болеешь? Пиши имя паука — "
                      "голоса дают ему подкормку, а любимцы зрителей получат wildcard в финал.")
    return pre + (f"{lab['next_label']}. Кого из выбывших вернуть в финал сезона? "
                  "Пиши имя паука — голоса решают 8 wildcard-мест!")
