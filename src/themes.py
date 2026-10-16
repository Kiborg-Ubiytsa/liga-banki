"""Тематические сезоны: оформление, которое включается на один сезон и потом само откатывается.

Какой сезон в какой теме — config/events.yaml (номер сезона → id темы). Тема фиксируется
в состоянии лиги в момент старта сезона (league.theme): правка конфига посреди сезона его
уже не перекрасит. Сезон без записи — обычное оформление. Чтобы снова сделать сезон
хэллоуинским, достаточно ещё одной строки в events.yaml (или `python -m src.main theme halloween`).

Тема — переопределения поверх обычного оформления из brand.py:
  locations — названия, палитры и декор банок по этапам (декор рисует short_gen.bake_location);
  costume_kinds — набор костюмов темы (рисует look.costume), costumes — костюм «по характеру» для id;
  icon      — значок темы для турнирной сетки и постеров (look.ICONS);
  text      — титры ролика; finishers — подписи, цвета и «соусы» фирменных приёмов;
  music     — аранжировка: тембры джингла, финальный аккорд, дополнительные слои;
  overlay   — что поверх кадра (луна, летучие мыши, паутина); grade — цветокор ffmpeg;
  post      — эмодзи, хэштеги, строки для описаний, анонса сезона и постеров.
Неуказанное берётся из обычного оформления.

Новая тема: словарь по образцу HALLOWEEN + запись в THEMES. Новые костюмы — ветка в look.costume и
строка в COSTUME_NAMES; новый декор банки — ветка в short_gen.bake_location; новый оверлей —
short_gen.Renderer.theme_overlay; новый звуковой слой — audio.build_audio; значок — look.ICONS.
Превью темы целиком: python scripts/theme_preview.py <id>.
"""
from __future__ import annotations

import copy
import zlib
from functools import lru_cache
from pathlib import Path

import yaml

from .brand import (CREAM, FINISHER_FLUID, FINISHERS, GOLD, HIT_WORDS, KILL_WORDS, LOCATIONS, RED,
                    VERBS)

ROOT = Path(__file__).resolve().parent.parent
EVENTS_PATH = ROOT / "config" / "events.yaml"

# ------------------------------------------------------------------ обычное оформление
DEFAULT = {
    "id": None,
    "name": "",
    "accent": GOLD,             # рамки сетки, плашка правил
    "accent2": RED,
    "locations": LOCATIONS,
    "costume_kinds": (),        # пусто — аксессуары из ростера
    "costumes": {},
    "icon": None,
    "finishers": {k: (label, col, FINISHER_FLUID[k]) for k, (label, col) in FINISHERS.items()},
    "hit_words": HIT_WORDS,
    "kill_words": KILL_WORDS,
    "verbs": VERBS,
    "text": {
        "count": "12 ПАУКОВ",
        "hooks": {"one_left": "ОСТАНЕТСЯ\nТОЛЬКО ОДИН", "hungry": "ИХ НЕ КОРМИЛИ\n3 ДНЯ",
                  "bet": "НА КОГО\nСТАВИШЬ?"},
        "start_title": ["ГОЛОД РАСТЁТ…", "ОБЕД ЧЕРЕЗ 3… 2…", "КРЫШКА ЗАКРЫТА"],
        "start_sub": ["кто сорвётся первым?", "сытых тут нет", "доставку не ждём"],
        "first_kill": ["ПЕРВЫЙ ВЫЛЕТ", "СЧЁТ ОТКРЫТ", "ПЕРВЫЙ ПЕРЕКУС"],
        "rush": ["ПОНЕСЛАСЬ", "ШВЕДСКИЙ СТОЛ ОТКРЫТ", "ЧЁРНАЯ ПЯТНИЦА"],
        "hot_sub": ["аппетит приходит во время еды", "уже двое в меню", "кто следующий в меню?"],
        "hot2_sub": ["двое в ударе", "гонка обжор началась", "кто съест больше?"],
        "chaos_sub": ["быстрее любой доставки", "без очереди", "как на распродаже"],
        "vs": ["КТО ПЕРВЫЙ?", "КТО КОГО?", "ОДИН НА ОДИН"],
        "close": ["СЕЙЧАС БУДЕТ…", "ДЕРЖИСЬ…", "ОДИН РЫВОК…"],
        "growth": ["и {grew} в {gs} раза", "рост ×{gs}. без всяких курсов", "кэшбэк ×{gs} к размеру"],
        "spot_out_any": ["а мы в тебя верили", "не судьба"],
        "champ_final": None,    # (м, ж) — подпись чемпиона в финале сезона вместо «ЧЕМПИОН СЕЗОНА N»
        "rules_title": "ПРАВИЛА БАНКИ",
        "rules_line": "голодный — злее · слопал — вырос · последний — чемпион",
        "bracket_head": "СЕЗОН {season} · ТУРНИРНАЯ СЕТКА",
        "new_season": "НОВЫЙ СЕЗОН — СКОРО",
    },
    "music": {
        "timbres": {},                          # тембр джингла из бандита → тембр темы
        "chord": (0, 7, 12, 15, 19, 26),        # финальный аккорд, полутоны от ля
        "pad": "saw",
        "layers": [],
    },
    "overlay": [],
    "grade": "",
    "post": {
        "emoji": "🕷",
        "title_prefix": "",
        "hashtags": [],
        "tags": [],
        "desc": "",
        "comment_prefix": "",
        "announce_head": "🕷 ЛИГА БАНКИ — СЕЗОН {n} СТАРТУЕТ!",
        "announce_flavor": [],
        "announce_call": "Ты решаешь: напиши в комментариях имя паука — и он получит подкормку в следующем бою.",
        "cast_head": "📋 Участники сезона {n}",
        "farewell": "",
        "poster": None,         # None — обычные постеры; иначе см. HALLOWEEN["post"]["poster"]
    },
}

# ------------------------------------------------------------------ Хэллоуин
PUMPKIN = "#ff7a1a"
WITCH = "#9b5cff"
SLIME = "#7dff5a"

COSTUME_NAMES = {                      # все костюмы, которые умеет рисовать look.costume: (м, ж) для постов
    "pumpkin": ("тыква", "тыква"),
    "witch": ("колдун", "ведьма"),
    "vampire": ("вампир", "вампирша"),
    "devil": ("чертёнок", "чертовка"),
    "skeleton": ("скелет", "скелет"),
    "mummy": ("мумия", "мумия"),
    "ghost": ("призрак", "привидение"),
    "bat": ("летучая мышь", "летучая мышь"),
    "cat": ("чёрный кот", "чёрная кошка"),
}
COSTUMES = tuple(COSTUME_NAMES)

HALLOWEEN = {
    "id": "halloween",
    "name": "Хэллоуин",
    "accent": PUMPKIN,
    "accent2": WITCH,
    "icon": "pumpkin",
    "locations": {
        "pickles": dict(name="тыквенная банка", bg=("#2a1608", "#060302"), floor=("#f2a64e", "#7a3a0c"),
                        rim=(1.0, 0.62, 0.22), deco="pumpkin_seeds"),
        "aquarium": dict(name="аквариум с призраками", bg=("#0f1a26", "#03050a"),
                         floor=("#a9c9cf", "#24384a"), rim=(0.62, 0.96, 0.86), deco="ghosts"),
        "pot": dict(name="ведьмин котёл", bg=("#1a1426", "#050407"), floor=("#7dbb55", "#12200e"),
                    rim=(0.56, 0.98, 0.42), deco="potion"),
        "jam": dict(name="банка с конфетами", bg=("#2a0f1f", "#070306"), floor=("#f6cfdf", "#7a2f55"),
                    rim=(1.0, 0.62, 0.82), deco="candy"),
        "arena": dict(name="полночная банка", bg=("#160f2a", "#040308"), floor=("#5a4890", "#130e26"),
                      rim=(1.0, 0.72, 0.30), deco="midnight"),
    },
    "costume_kinds": ("pumpkin", "witch", "vampire", "devil", "skeleton", "mummy", "ghost", "bat", "cat"),
    # Костюм по характеру персонажа; остальные — поровну по кругу
    "costumes": {
        "deadline": "skeleton", "zhdun": "skeleton",
        "autopay": "vampire", "komissiya": "vampire",
        "ipotechnik": "mummy", "podpiska": "mummy",
        "tarolog": "witch", "merkuriy": "witch",
        "neuronka": "ghost", "deepfake": "ghost",
        "toxic": "devil", "hater": "devil",
        "miner": "pumpkin", "skuf": "pumpkin",
        "shlyopa": "cat", "captcha": "cat",
        "energetik": "bat", "bug": "bat",
    },
    "finishers": {                       # подпись, цвет, брызги (слизь и конфетти — не кровь)
        "wrap": ("МУМИЯ!", "#efe6cf", [[0.94, 0.90, 0.80], [0.82, 0.76, 0.64], [1.0, 0.97, 0.88]]),
        "sauce": ("ЗЕЛЬЕ!", SLIME, [[0.49, 1.0, 0.35], [0.30, 0.80, 0.25], [0.75, 1.0, 0.55]]),
        "pancake": ("ТЫКВА!", PUMPKIN, [[1.0, 0.48, 0.10], [1.0, 0.70, 0.25], [0.85, 0.35, 0.05]]),
        "shred": ("МЕТЛА!", "#d9b26b", [[0.85, 0.70, 0.42], [0.61, 0.36, 1.0], [0.95, 0.85, 0.60]]),
        "smoothie": ("КОТЁЛ!", WITCH, [[0.61, 0.36, 1.0], [0.49, 1.0, 0.35], [0.40, 0.20, 0.70]]),
    },
    "hit_words": ["БУ!", "БАМ!", "У-У-У!", "ХЛОП!", "ВЖУХ!", "БДЫЩ!", "КАР!"],
    "kill_words": ["ХРУМ!", "ЧАВК!", "ПУФ!", "НЯМ!", "БУ!"],
    "verbs": [("слопал", "слопала"), ("заколдовал", "заколдовала"), ("напугал", "напугала"),
              ("схрумкал", "схрумкала")],
    "text": {
        "hooks": {"one_left": "ОСТАНЕТСЯ\nТОЛЬКО ОДИН", "hungry": "ГОЛОДНЫЕ,\nКАК ВАМПИРЫ",
                  "bet": "НА КОГО\nСТАВИШЬ?"},
        "start_title": ["ПОЛНОЧЬ БЛИЗКО…", "ТЫКВЫ ЗАЖГЛИСЬ", "КРЫШКА ЗАКРЫТА"],
        "start_sub": ["кто сорвётся первым?", "сладость или гадость?", "конфет на всех не хватит"],
        "first_kill": ["ПЕРВЫЙ ВЫЛЕТ", "БУ! МИНУС ОДИН", "ПЕРВОЕ ЗАКЛЯТИЕ"],
        "rush": ["ПОНЕСЛАСЬ", "НОЧЬ ОХОТЫ", "ШАБАШ НАЧАЛСЯ"],
        "hot_sub": ["аппетит приходит в полночь", "уже двое в меню", "кто следующий в котёл?"],
        "hot2_sub": ["двое в ударе", "гонка монстров началась", "кто соберёт больше конфет?"],
        "chaos_sub": ["быстрее летучей мыши", "без очереди", "страшно быстро"],
        "vs": ["КТО КОГО?", "ОДИН НА ОДИН", "ДУЭЛЬ В ПОЛНОЧЬ"],
        "close": ["СЕЙЧАС БУДЕТ…", "НЕ ОБОРАЧИВАЙСЯ…", "ОДИН РЫВОК…"],
        "growth": ["и {grew} в {gs} раза", "рост ×{gs}. колдовство?", "конфеты ×{gs} к размеру"],
        "spot_out_any": ["туман забрал", "не судьба"],
        "champ_final": ("КОРОЛЬ ХЭЛЛОУИНА", "КОРОЛЕВА ХЭЛЛОУИНА"),
        "rules_title": "ПРАВИЛА ХЭЛЛОУИНА",
        "bracket_head": "ХЭЛЛОУИН · СЕЗОН {season}",
        "new_season": "НОВЫЙ СЕЗОН — СКОРО",
    },
    "music": {
        "timbres": {"pluck": "musicbox", "brass": "organ", "marimba": "bones"},
        "chord": (0, 7, 12, 15, 20, 24),        # ля минор с малой секстой — «таинственно»
        "pad": "organ",
        "layers": ["wind", "bells", "theremin", "lullaby", "creak"],
    },
    "overlay": ["moon", "bats", "cobwebs"],
    "grade": "colorbalance=rs=0.04:bs=0.07:rm=0.03:bm=-0.02",
    "post": {
        "emoji": "🎃",
        "title_prefix": "🎃 ",
        "hashtags": ["#хэллоуин", "#halloween"],
        "tags": ["хэллоуин", "halloween", "пауки в костюмах"],
        "desc": "🎃 Хэллоуинский сезон: пауки в костюмах, банки в паутине, музыка — для храбрых.",
        "comment_prefix": "🎃 ",
        "announce_head": "🎃 ЛИГА БАНКИ — ХЭЛЛОУИНСКИЙ СЕЗОН {n}!",
        "announce_flavor": ["Пауки надели костюмы, банки затянуло паутиной, а музыка — только для храбрых."],
        "announce_call": "Сладость или гадость? Напиши в комментариях имя паука — и он получит подкормку "
                         "в следующем бою.",
        "cast_head": "🎃 Участники хэллоуинского сезона {n} — кто в каком костюме",
        "farewell": "🎃 Хэллоуин позади — пауки сняли костюмы и вернулись в обычные банки.",
        "poster": {
            "title": "ХЭЛЛОУИН",
            "bg": ("#2b1206", "#05030a"),
            "rays": (PUMPKIN, WITCH),
            "dots": PUMPKIN,
            "lid": PUMPKIN,
            "pill": WITCH,
            "sub_color": "#ffd9a8",
            "sub": "сладость или гадость? болей в комментах",   # подпись, если нет действующего чемпиона
            "burst": "БУ!",
            "decor": ["cobwebs", "bats", "icon"],
        },
    },
}

THEMES = {"halloween": HALLOWEEN}


# ------------------------------------------------------------------ доступ
def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k == "locations":
            out[k] = {lid: dict(base[k][lid], **v.get(lid, {})) for lid in base[k]}
        elif isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("costumes",):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@lru_cache(maxsize=None)
def _get(theme_id: str | None) -> dict:
    if not theme_id:
        return DEFAULT
    if theme_id not in THEMES:
        raise KeyError(f"нет темы «{theme_id}», есть: {', '.join(THEMES)}")
    return _merge(DEFAULT, THEMES[theme_id])


def get(theme_id: str | None) -> dict:
    """Оформление темы (неизвестная тема → обычное оформление, чтобы не сорвать выпуск)."""
    try:
        return _get(theme_id or None)
    except KeyError as e:
        print("тема:", e)
        return DEFAULT


def costume_map(theme_id: str | None, roster: list[dict]) -> dict[str, str]:
    """id паука → костюм. Сначала костюмы «по характеру», остальные — поровну по кругу
    в порядке, который зависит только от id (не меняется от сезона к сезону)."""
    th = get(theme_id)
    kinds = list(th.get("costume_kinds") or ())
    if not kinds:
        return {}
    ids = {s["id"] for s in roster}
    out = {sid: kind for sid, kind in (th.get("costumes") or {}).items() if sid in ids}
    rest = sorted((s["id"] for s in roster if s["id"] not in out), key=lambda sid: zlib.crc32(sid.encode()))
    counts = {k: sum(1 for v in out.values() if v == k) for k in kinds}
    for sid in rest:
        kind = min(kinds, key=lambda k: (counts[k], kinds.index(k)))
        out[sid] = kind
        counts[kind] += 1
    return out


def costume_name(kind: str, fem: bool) -> str:
    return COSTUME_NAMES.get(kind, (kind, kind))[1 if fem else 0]


# ------------------------------------------------------------------ расписание
def schedule(path: Path = EVENTS_PATH) -> dict[int, str]:
    """Номер сезона → id темы из config/events.yaml. Неизвестные темы пропускаются с предупреждением."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for k, v in (data.get("seasons") or {}).items():
        if not v:
            continue
        if v not in THEMES:
            print(f"events.yaml: сезон {k} — неизвестная тема «{v}», будет обычное оформление")
            continue
        out[int(k)] = v
    return out


EVENTS_HEADER = """\
# Тематические сезоны «Лиги Банки».
# Номер сезона → тема. Сезоны, которых здесь нет, идут в обычном оформлении.
# Тема фиксируется в момент старта сезона: правка посреди сезона подействует только на будущие сезоны.
# Доступные темы: {themes}
#
#   python -m src.main theme                    # что сейчас и что запланировано
#   python -m src.main theme halloween          # следующий сезон — Хэллоуин
#   python -m src.main theme halloween --season 9
#   python -m src.main theme off --season 9     # убрать тему с сезона
"""


def write_schedule(seasons: dict[int, str], path: Path = EVENTS_PATH) -> None:
    lines = [EVENTS_HEADER.format(themes=", ".join(THEMES)), "seasons:"]
    if not seasons:
        lines[-1] = "seasons: {}"
    for n in sorted(seasons):
        lines.append(f"  {n}: {seasons[n]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def next_season_number(state: dict) -> int:
    """Номер сезона, который начнётся следующим (текущий уже зафиксировал свою тему)."""
    lg = state.get("league")
    return (lg["season"] + 1) if lg else 1
