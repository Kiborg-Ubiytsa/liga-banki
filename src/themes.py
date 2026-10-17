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
        # премьера сезона (заставка-крышка) и финал (заставка-арена)
        "premiere_title": "НОВЫЙ СЕЗОН",
        "premiere_sub": "48 пауков · 4 банки · 1 корона",
        "premiere_badge": "НОВЫЙ СЕЗОН",
        "count_final": "12 ЛУЧШИХ",
        "final_title": "ФИНАЛ",
        "final_sub": "12 лучших · 1 корона",
        "crown_fight": "БОЙ ЗА КОРОНУ",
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
        "premiere_prefix": None,  # заголовок премьеры сезона; None — title_prefix + «🆕 СЕЗОН {n} СТАРТУЕТ: »
        "final_prefix": None,     # заголовок финала; None — title_prefix + «🏆 ФИНАЛ СЕЗОНА {n}: »
        "hashtags": [],
        "tags": [],
        "desc": "",
        "comment_prefix": "",
        "announce_head": "🕷 ЛИГА БАНКИ — СЕЗОН {n} СТАРТУЕТ!",
        "announce_flavor": [],
        "announce_call": "Ты решаешь: напиши имя паука в комментариях на YouTube — и он получит подкормку "
                         "в следующем бою.",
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
    # 8 бит — пиксельные спрайты
    "shades": ("пиксельные очки", "пиксельные очки"),
    "knight": ("рыцарь", "рыцарь"),
    "robot": ("робот", "робот"),
    "ninja": ("ниндзя", "ниндзя"),
    "jetpack": ("джетпак", "джетпак"),
    "sword": ("меч", "меч"),
    "joystick": ("джойстик", "джойстик"),
    "propeller": ("кепка-вертолёт", "кепка-вертолёт"),
    # Кинопробы — роли по жанрам (без узнаваемых персонажей)
    "cowboy": ("ковбой", "ковбойша"),
    "pirate": ("пират", "пиратка"),
    "detective": ("детектив", "сыщица"),
    "hero": ("супергерой", "супергероиня"),
    "astronaut": ("космонавт", "космонавтка"),
    "spy": ("агент", "агентесса"),
    "viking": ("викинг", "воительница"),
    "director": ("режиссёр", "режиссёрка"),
    "romeo": ("романтик", "романтичка"),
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
        "premiere_sub": "пауки в костюмах · банки в паутине",
        "count_final": "12 МОНСТРОВ",
        "final_sub": "12 монстров · 1 корона",
        "crown_fight": "БОЙ ЗА КОРОНУ",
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
        "premiere_prefix": "🎃 ХЭЛЛОУИНСКИЙ СЕЗОН {n} СТАРТУЕТ: ",
        "final_prefix": "🎃🏆 ФИНАЛ ХЭЛЛОУИНА: ",
        "hashtags": ["#хэллоуин", "#halloween"],
        "tags": ["хэллоуин", "halloween", "пауки в костюмах"],
        "desc": "🎃 Хэллоуинский сезон: пауки в костюмах, банки в паутине, музыка — для храбрых.",
        "comment_prefix": "🎃 ",
        "announce_head": "🎃 ЛИГА БАНКИ — ХЭЛЛОУИНСКИЙ СЕЗОН {n}!",
        "announce_flavor": ["Пауки надели костюмы, банки затянуло паутиной, а музыка — только для храбрых."],
        "announce_call": "Сладость или гадость? Напиши имя паука в комментариях на YouTube — и он получит "
                         "подкормку в следующем бою.",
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

# ------------------------------------------------------------------ 8 бит
CYAN = "#29e3ff"
MAGENTA = "#ff3df0"
LIME = "#7dff3a"

PIXEL = {
    "id": "pixel",
    "name": "8 бит",
    "accent": CYAN,
    "accent2": MAGENTA,
    "icon": "coin",
    "locations": {                       # «уровни» вместо банок; pixel — пол и фон без сглаживания
        "pickles": dict(name="пиксельная долина", bg=("#141a3a", "#04050c"), floor=("#5fd35a", "#1d5a2a"),
                        rim=(0.55, 1.0, 0.45), deco="grass8", pixel=True),
        "aquarium": dict(name="подводный уровень", bg=("#0d1840", "#02040c"), floor=("#3aa8ff", "#0c2f6e"),
                         rim=(0.45, 0.85, 1.0), deco="water8", pixel=True),
        "pot": dict(name="подземелье", bg=("#1a1430", "#050308"), floor=("#8a86a6", "#2a2640"),
                    rim=(0.75, 0.72, 0.95), deco="dungeon8", pixel=True),
        "jam": dict(name="лавовый замок", bg=("#2a0c10", "#070203"), floor=("#7a2a22", "#240808"),
                    rim=(1.0, 0.55, 0.2), deco="lava8", pixel=True),
        "arena": dict(name="уровень босса", bg=("#1c0a33", "#05020a"), floor=("#3a1f66", "#0c0618"),
                      rim=(1.0, 0.24, 0.94), deco="boss8", pixel=True),
    },
    "costume_kinds": ("shades", "knight", "robot", "ninja", "jetpack", "sword", "joystick", "propeller"),
    "costumes": {
        "sigma": "shades", "hype": "shades", "crush": "shades",
        "itshnik": "robot", "bot": "robot", "neuronka": "robot",
        "deadline": "jetpack", "courier": "jetpack",
        "streamer": "joystick", "vibecoder": "joystick",
        "jun": "propeller", "cringe": "propeller",
        "boomer": "knight", "timlid": "knight",
        "deepfake": "ninja", "toxic": "ninja",
        "coach": "sword", "senior": "sword",
    },
    "finishers": {                       # приёмы — игровые: брызги-пиксели ярких цветов
        "wrap": ("ЗАГРУЗКА!", "#b8f7ff", [[0.72, 0.97, 1.0], [0.16, 0.89, 1.0], [1.0, 1.0, 1.0]]),
        "sauce": ("ВОЛНА!", CYAN, [[0.16, 0.89, 1.0], [0.25, 0.45, 1.0], [0.72, 0.97, 1.0]]),
        "pancake": ("ПРЫЖОК!", "#ffd23d", [[1.0, 0.82, 0.24], [1.0, 0.55, 0.10], [1.0, 1.0, 0.6]]),
        "shred": ("ГЛИТЧ!", MAGENTA, [[1.0, 0.24, 0.94], [0.16, 0.89, 1.0], [0.49, 1.0, 0.23]]),
        "smoothie": ("ТЕЛЕПОРТ!", LIME, [[0.49, 1.0, 0.23], [1.0, 0.24, 0.94], [0.16, 0.89, 1.0]]),
    },
    "hit_words": ["БАМ!", "ПИУ!", "БИП!", "ХЛОП!", "ВЖУХ!", "БДЫЩ!", "ДЗЫНЬ!"],
    "kill_words": ["ХРУМ!", "+100!", "ПИК!", "1UP!", "ЧАВК!"],
    "verbs": [("слопал", "слопала"), ("обнулил", "обнулила"), ("выбил", "выбила"), ("схрумкал", "схрумкала")],
    "text": {
        "hooks": {"one_left": "ОСТАНЕТСЯ\nТОЛЬКО ОДИН", "hungry": "ИХ НЕ КОРМИЛИ\n3 УРОВНЯ",
                  "bet": "ВЫБЕРИ\nИГРОКА"},
        "start_title": ["PRESS START", "ИГРА НАЧАЛАСЬ", "READY?"],
        "start_sub": ["кто сорвётся первым?", "жизнь одна", "сохраниться нельзя"],
        "first_kill": ["ПЕРВЫЙ ВЫЛЕТ", "GAME OVER №1", "МИНУС ЖИЗНЬ"],
        "rush": ["ПОНЕСЛАСЬ", "КОМБО!", "ТУРБО-РЕЖИМ"],
        "hot_sub": ["комбо ×2", "уже двое в меню", "набирает очки"],
        "hot2_sub": ["двое в ударе", "битва за рекорд", "кто наберёт больше очков?"],
        "chaos_sub": ["быстрее спидрана", "без сохранений", "как на последней жизни"],
        "vs": ["БОСС-ФАЙТ", "ОДИН НА ОДИН", "ФИНАЛЬНЫЙ РАУНД"],
        "close": ["СЕЙЧАС БУДЕТ…", "ПОСЛЕДНЯЯ ЖИЗНЬ…", "ОДИН РЫВОК…"],
        "growth": ["и {grew} в {gs} раза", "левел-ап ×{gs}", "пауэр-ап ×{gs} к размеру"],
        "spot_out_any": ["game over", "не судьба"],
        "champ_final": ("НОВЫЙ РЕКОРД!", "НОВЫЙ РЕКОРД!"),
        "rules_title": "ПРАВИЛА ИГРЫ",
        "bracket_head": "КАРТА УРОВНЕЙ · СЕЗОН {season}",
        "new_season": "CONTINUE? НОВЫЙ СЕЗОН",
        "premiere_sub": "пиксельные пауки · уровни · чиптюн",
        "count_final": "12 ИГРОКОВ",
        "final_sub": "12 игроков · 1 корона",
    },
    "music": {                           # чиптюн: тембры приставки, арпеджио, «8-битный» бит, монетка
        "timbres": {"pluck": "square", "brass": "pulse", "marimba": "triangle"},
        "chord": (0, 4, 7, 12, 16, 19),         # мажорная «победная» фанфара
        "pad": "chip",
        "layers": ["arp", "bitcrush", "coin", "fanfare"],
    },
    "overlay": ["scanlines", "score"],
    # пикселизация всего кадра (блоки 4×4) и чуть более сочные цвета
    "grade": "scale=iw/4:ih/4:flags=area,scale=iw*4:ih*4:flags=neighbor,eq=saturation=1.15",
    "post": {
        "emoji": "🎮",
        "title_prefix": "🎮 ",
        "premiere_prefix": "🎮 СЕЗОН {n} В 8 БИТ СТАРТУЕТ: ",
        "final_prefix": "🎮🏆 ФИНАЛ СЕЗОНА {n}: ",
        "hashtags": ["#8бит", "#pixelart"],
        "tags": ["8 бит", "пиксель арт", "ретро игры", "чиптюн"],
        "desc": "🎮 Сезон в 8 бит: пиксельные пауки, уровни вместо банок и чиптюн вместо бита.",
        "comment_prefix": "🎮 ",
        "announce_head": "🎮 ЛИГА БАНКИ — СЕЗОН {n} В 8 БИТ!",
        "announce_flavor": ["Пауки превратились в пиксели, банки — в уровни, а музыка — в чиптюн. Жизнь у каждого одна."],
        "announce_call": "Выбери игрока: напиши имя паука в комментариях на YouTube — и он получит пауэр-ап в следующем бою.",
        "cast_head": "🎮 Игроки сезона {n} — кто в каком скине",
        "farewell": "🎮 GAME OVER для 8 бит — пауки вернулись в обычное разрешение.",
        "poster": {
            "title": "8 БИТ",
            "bg": ("#1a0f3a", "#04020a"),
            "rays": (CYAN, MAGENTA),
            "dots": CYAN,
            "lid": MAGENTA,
            "pill": "#6a2cff",
            "sub_color": "#b8f7ff",
            "sub": "выбери игрока — пиши имя в комментах",
            "burst": "ПИУ!",
            "decor": ["pixels", "icon"],
            "pixelate": 3,               # постер «в пикселях»
        },
    },
}

# ------------------------------------------------------------------ Кинопробы
# Осенний тренд «актёрские пробы на роль»: каждый паук пробуется на роль, банки — съёмочные павильоны,
# финал — красная дорожка. Жанры обобщённые: ни реальных фильмов, ни узнаваемых героев.
VELVET = "#ff5a6e"
SPOT = "#ffd27a"
TEAL = "#3fd6e0"

CASTING = {
    "id": "casting",
    "name": "Кинопробы",
    "accent": VELVET,
    "accent2": SPOT,
    "icon": "clapper",
    "locations": {
        "pickles": dict(name="павильон вестерна", bg=("#2a1a0c", "#070403"), floor=("#f2c98a", "#9a5a22"),
                        rim=(1.0, 0.78, 0.45), deco="desert"),
        "aquarium": dict(name="подводные съёмки", bg=("#0b2230", "#02060a"), floor=("#7fe3ea", "#0d3b5c"),
                         rim=(0.55, 0.95, 1.0), deco="seaset"),
        "pot": dict(name="нуарный павильон", bg=("#1b1b1e", "#050505"), floor=("#b4b4b8", "#1d1d21"),
                    rim=(0.88, 0.88, 0.92), deco="noir"),
        "jam": dict(name="космическая декорация", bg=("#0f1024", "#020208"), floor=("#d2d3e0", "#3a3b55"),
                    rim=(0.70, 0.78, 1.0), deco="moonset"),
        "arena": dict(name="красная дорожка", bg=("#2a0610", "#060103"), floor=("#e0263f", "#4a0610"),
                      rim=(1.0, 0.82, 0.42), deco="redcarpet"),
    },
    "costume_kinds": ("cowboy", "pirate", "detective", "hero", "astronaut", "spy", "viking", "director", "romeo"),
    # Роль «по характеру»: остальные пауки получают роли поровну
    "costumes": {
        "boomer": "cowboy", "deadline": "cowboy", "courier": "cowboy",
        "kriptan": "pirate", "komissiya": "pirate", "hater": "pirate",
        "dushnila": "detective", "numerolog": "detective", "captcha": "detective",
        "hype": "hero", "coach": "hero",
        "neuronka": "astronaut", "itshnik": "astronaut",
        "sigma": "spy", "deepfake": "spy",
        "skuf": "viking", "shlyopa": "viking", "toxic": "viking",
        "timlid": "director", "streamer": "director",
        "crush": "romeo", "like": "romeo",
    },
    "finishers": {                       # киношные приёмы: брызги — грим, попкорн и конфетти
        "wrap": ("СНЯТО!", "#f5f1e6", [[0.96, 0.95, 0.90], [1.0, 0.82, 0.48], [0.80, 0.80, 0.84]]),
        "sauce": ("ГРИМ!", "#ff8fb1", [[1.0, 0.56, 0.69], [0.98, 0.78, 0.66], [0.72, 0.42, 0.95]]),
        "pancake": ("КАСКАДЁР!", "#ffb238", [[1.0, 0.70, 0.22], [1.0, 0.90, 0.45], [1.0, 0.45, 0.15]]),
        "shred": ("МОНТАЖ!", TEAL, [[0.25, 0.84, 0.88], [0.96, 0.95, 0.90], [0.20, 0.55, 0.95]]),
        "smoothie": ("ПОПКОРН!", "#fff1b8", [[1.0, 0.97, 0.82], [1.0, 0.86, 0.40], [1.0, 1.0, 1.0]]),
    },
    "hit_words": ["БАМ!", "ЭКШН!", "ХЛОП!", "ВЖУХ!", "БДЫЩ!", "МОТОР!", "КАДР!"],
    "kill_words": ["СНЯТО!", "СТОП!", "КОНЕЦ!", "ХРУМ!", "ЧАВК!"],
    "verbs": [("слопал", "слопала"), ("переиграл", "переиграла"), ("затмил", "затмила"),
              ("схрумкал", "схрумкала")],
    "text": {
        "count": "12 АКТЁРОВ",
        "hooks": {"one_left": "РОЛЬ ПОЛУЧИТ\nТОЛЬКО ОДИН", "hungry": "ГОЛОДНЫЕ\nДО РОЛИ",
                  "bet": "КТО ПОЛУЧИТ\nРОЛЬ?"},
        "start_title": ["МОТОР!", "КАМЕРА… МОТОР!", "ДУБЛЬ ПЕРВЫЙ"],
        "start_sub": ["кто сорвётся первым?", "роль одна — актёров 12", "без каскадёров"],
        "first_kill": ["ПЕРВЫЙ ВЫЛЕТ", "МИНУС ОДИН АКТЁР", "КАСТИНГ: МИНУС 1"],
        "rush": ["ПОНЕСЛАСЬ", "ЭКШН!", "СЦЕНА ДРАКИ"],
        "hot_sub": ["в образе", "уже двое в меню", "звезда рождается"],
        "hot2_sub": ["двое в ударе", "битва за главную роль", "кто сыграет лучше?"],
        "chaos_sub": ["быстрее монтажа", "без репетиций", "снимаем с одного дубля"],
        "vs": ["ДУЭЛЬ", "ОДИН НА ОДИН", "КУЛЬМИНАЦИЯ"],
        "close": ["СЕЙЧАС БУДЕТ…", "ТИШИНА НА ПЛОЩАДКЕ…", "ОДИН РЫВОК…"],
        "growth": ["и {grew} в {gs} раза", "гонорар ×{gs}", "крупный план ×{gs}"],
        "spot_out_any": ["вырезан при монтаже", "не судьба"],
        "champ_final": ("ЗВЕЗДА СЕЗОНА", "ЗВЕЗДА СЕЗОНА"),
        "rules_title": "ПРАВИЛА КАСТИНГА",
        "rules_line": "голодный — злее · слопал — вырос · последний — звезда",
        "bracket_head": "КИНОПРОБЫ · СЕЗОН {season}",
        "new_season": "ПРОДОЛЖЕНИЕ СЛЕДУЕТ…",
        "premiere_sub": "48 актёров · 4 павильона · 1 главная роль",
        "premiere_badge": "ПРЕМЬЕРА",
        "count_final": "12 ЗВЁЗД",
        "final_sub": "12 звёзд · 1 главная роль",
        "crown_fight": "БОЙ ЗА ГЛАВНУЮ РОЛЬ",
    },
    "music": {                           # как в трейлере: пиццикато, валторны, остинато струнных, «браам»
        "timbres": {"pluck": "pizz", "brass": "horn", "marimba": "celesta"},
        "chord": (0, 7, 12, 16, 19, 24),        # хэппи-энд: большой мажор
        "pad": "strings",
        "layers": ["projector", "ostinato", "braam", "clapper", "shutter"],
    },
    "overlay": ["filmstrip", "rec"],
    # «блокбастерный» цветокор: тени в бирюзу, света в янтарь
    "grade": "colorbalance=rs=-0.05:bs=0.06:rh=0.06:gh=0.015:bh=-0.05,eq=contrast=1.04",
    "post": {
        "emoji": "🎬",
        "title_prefix": "🎬 ",
        "premiere_prefix": "🎬 КИНОПРОБЫ · СЕЗОН {n} СТАРТУЕТ: ",
        "final_prefix": "🎬🏆 ФИНАЛ КИНОПРОБ: ",
        "hashtags": ["#кинопробы", "#пробынароль"],
        "tags": ["кинопробы", "актерские пробы", "пробы на роль", "пауки в костюмах", "кино"],
        "desc": "🎬 Сезон кинопроб: пауки пробуются на роли — ковбой, пират, детектив, супергерой и не только. "
                "Главная роль достанется одному.",
        "comment_prefix": "🎬 ",
        "announce_head": "🎬 ЛИГА БАНКИ — СЕЗОН {n}: КИНОПРОБЫ!",
        "announce_flavor": ["48 пауков пришли на пробы: ковбои, пираты, детективы, супергерои и даже космонавты. "
                            "Павильоны готовы, камера, мотор — главная роль достанется только одному."],
        "announce_call": "Ты в жюри кастинга: напиши имя паука в комментариях на YouTube — и он получит "
                         "подкормку в следующем бою.",
        "cast_head": "🎬 Актёры сезона {n} — кто на какую роль",
        "farewell": "🎬 Снято! Кинопробы позади — пауки сняли грим и вернулись в обычные банки.",
        "poster": {
            "title": "КИНОПРОБЫ",
            "bg": ("#3a0814", "#070205"),
            "rays": (SPOT, VELVET),
            "dots": SPOT,
            "lid": "#c8102e",
            "pill": "#b3122e",
            "sub_color": "#ffe1a8",
            "sub": "кто получит главную роль? пиши в комментах",
            "burst": "МОТОР!",
            "decor": ["filmstrip", "spotlights", "icon"],
        },
    },
}

THEMES = {"halloween": HALLOWEEN, "pixel": PIXEL, "casting": CASTING}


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
