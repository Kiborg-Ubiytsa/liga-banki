"""Заголовок, описание и теги ролика."""
from __future__ import annotations


def title(style: str, a: str, b: str, round_name: str, override: str | None = None) -> str:
    if override:
        t = override
    elif style == "question":
        t = f"Кто сильнее: {a} или {b}?"
    elif style == "stakes":
        t = f"{round_name}: {a} vs {b} — проигравший выбывает"
    else:
        t = f"{a.upper()} vs {b.upper()} | {round_name}"
    return (t[:90] + " #shorts")[:100]


def description(a: str, b: str, bracket: list[str], next_fight: str | None, hashtags: list[str]) -> str:
    parts = [
        f"Бой турнира пауков в банке: {a} против {b}.",
        "Это компьютерная симуляция, живые животные не участвуют.",
        "",
        "Пиши в комментариях, за кого болеешь в следующем бою — голоса дают бойцу бонус к силе!",
    ]
    if next_fight:
        parts.append(f"Следующий бой: {next_fight}")
    parts += ["", *bracket, "", " ".join(hashtags)]
    return "\n".join(parts)[:4900]


def first_comment(next_fight: str | None) -> str:
    if next_fight:
        return f"Следующий бой: {next_fight}. За кого болеешь? Пиши имя бойца — голоса дают бонус!"
    return "За кого будешь болеть в следующем раунде? Пиши имя бойца — голоса дают бонус!"
