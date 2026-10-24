"""Призыв «лайк + подписка» и цель канала «1000 подписчиков → новый режим лиги».

Лайк здесь не просьба, а игровая механика: лайки ролика становятся подкормкой его победителя
в следующем бою (+0,5% к размеру за лайк, до +12%). Победитель отбора получает её в финале сезона,
чемпион — в первом бою следующего сезона. Это видно в ролике («лайки подкормили …: +6%»),
так что призыв честный и зритель видит результат своего лайка.

В ролике (short_gen):
  * сразу после чемпиона — плашка «ЛАЙК = ПОДКОРМКА»: паук спускается на паутинке и жмёт лайк;
  * на турнирной сетке — кнопка «ПОДПИСАТЬСЯ», которую жмёт паук (фраза — ось бандита sub_cta),
    и замок «1000 ПОДПИСЧИКОВ → НОВЫЙ РЕЖИМ ЛИГИ» с числом оставшихся мест в «первой тысяче».

В описании, первом комментарии и анонсе сезона в Telegram — те же три мысли без мата.
Когда подписчиков становится 1000, замок открывается («1000 ЕСТЬ! НОВЫЙ РЕЖИМ — СКОРО»),
а админу один раз приходит уведомление в Telegram.
"""
from __future__ import annotations

SUBS_GOAL = 1000          # можно переопределить в config/channel.yaml: subscriber_goal
LIKE_STEP = 0.005         # +0,5% к размеру за каждый лайк
LIKE_BONUS_MAX = 0.12     # но не больше +12%
BAR_FROM = 0.3            # полоску прогресса показываем с 30% цели: 15 из 1000 выглядит как «никого нет»


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


# ------------------------------------------------------------------ лайк = подкормка
def like_bonus(likes: int | float | None) -> float:
    return round(min(LIKE_BONUS_MAX, LIKE_STEP * max(0, int(likes or 0))), 3)


def pct(x: float) -> str:
    """0.005 → «0,5», 0.12 → «12»."""
    v = round(x * 100, 1)
    return (f"{v:.0f}" if v == int(v) else f"{v:.1f}").replace(".", ",")


def like_lines(kind: str, name: str, fem: bool, season: int | str | None) -> tuple[str, str, str]:
    """Плашка после чемпиона: (заголовок, кому достанется подкормка, мелкая строка с цифрами)."""
    full = "сытой" if fem else "сытым"
    if kind == "final":
        nxt = f"сезон {season + 1}" if isinstance(season, int) else "новый сезон"
        who = f"{name} начнёт {nxt} {full}"
    else:
        who = f"{name} придёт в финал {full}"
    return "ЛАЙК = ПОДКОРМКА", who, f"+{pct(LIKE_STEP)}% к размеру за каждый лайк"


# ------------------------------------------------------------------ подписка
SUB_VARIANTS = ("spider", "lid", "serial")


def sub_lines(variant: str, stage: int, season: int | str | None) -> dict:
    """Фразы над кнопкой «ПОДПИСАТЬСЯ» (до и после того, как паук её нажал).
    stage — этап (1–4 отборы, 5 — финал)."""
    if variant == "lid":
        t = ("ПОДПИСКА = КРЫШКА", "без неё пауки разбегутся по ленте")
        return {"before": t, "after": t}
    if variant == "serial":
        if stage >= 5:
            nxt = f"СЕЗОН {season + 1}" if isinstance(season, int) else "НОВЫЙ СЕЗОН"
            t = (f"{nxt} — УЖЕ СКОРО", "подпишись — увидишь старт первым")
        elif stage == 4:
            t = ("КТО ЗАБЕРЁТ КОРОНУ?", "финал — следующим выпуском. подпишись")
        else:
            t = (f"КТО ВЫЙДЕТ В ОТБОРЕ #{stage + 1}?", "подпишись, чтобы не пропустить")
        return {"before": t, "after": t}
    # spider: паук нажимает первым — и стыдит зрителя
    return {"before": ("ПОДПИШИСЬ НА ЛИГУ", "пока паук не опередил…"),
            "after": ("ПАУК УЖЕ ПОДПИСАН", "а ты что, хуже паука?")}


# ------------------------------------------------------------------ 1000 подписчиков
def goal(subs: int | None, target: int = SUBS_GOAL) -> dict:
    reached = subs is not None and subs >= target
    left = None if subs is None else max(0, target - subs)
    return {"target": target, "subs": subs, "left": left, "reached": reached,
            "frac": None if subs is None else min(1.0, subs / target),
            "bar": subs is not None and not reached and subs >= BAR_FROM * target}


def goal_lines(g: dict) -> tuple[str, str]:
    """В кадр: (главная строка у замка, мелкая строка под ней)."""
    t = g["target"]
    if g["reached"]:
        return f"{t} ЕСТЬ! НОВЫЙ РЕЖИМ — СКОРО", "спасибо, что вы с лигой"
    head = f"{t} ПОДПИСЧИКОВ → НОВЫЙ РЕЖИМ ЛИГИ"
    if g["left"] is None:
        return head, "что будет — секрет"
    n = g["left"]
    return head, f"в первой тысяче осталось {n} {plural(n, 'место', 'места', 'мест')}"


def goal_text(g: dict) -> str:
    """Для описания, комментария и постов (без капса)."""
    t = g["target"]
    if g["reached"]:
        return f"🔓 {t} подписчиков есть — скоро Лига Банки перейдёт в новый режим!"
    tail = "" if g["left"] is None else f" Осталось {g['left']}."
    return f"🔒 {t} подписчиков — и Лига Банки перейдёт в новый режим.{tail}"


def description_lines(g: dict) -> list[str]:
    return [
        f"👍 Лайк = подкормка: каждый лайк этого ролика даёт его победителю +{pct(LIKE_STEP)}% к размеру "
        f"в следующем бою (до +{pct(LIKE_BONUS_MAX)}%).",
        "🔔 Подпишись, чтобы не пропустить финал сезона: новые бои каждый день в 09:00 и 19:00 по Москве.",
        goal_text(g),
    ]


def comment_line(g: dict) -> str:
    return f"👍 Лайк = подкормка победителю этого боя. {goal_text(g)}"
