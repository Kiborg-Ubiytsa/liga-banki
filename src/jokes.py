"""Озвучка поверх ролика — «программа» на весь выпуск: тизер с первой секунды, длинный кусок
(анекдот, гороскоп, предсказание, новости банки, факты, аффирмации, погода, реклама, лайфхак),
второй кусок, если бой длинный, и упоротые призывы в концовке — синхронно с кнопками на экране.

Тексты — config/jokes.yaml; озвученные файлы — assets/jokes/<id>.ogg и assets/jokes/index.json
(их делает scripts/voice_jokes.py в workflow jokes-voice: Piper, без эффектов; конвейер TTS не запускает).

Раскладка выпуска (plan), t — секунды ролика, o — момент финального вылета:
  t ≈ 0.25 (у премьеры и финала — сразу после заставки)
      тизер-петля «досмотри до конца — узнаешь…» (loop.tease) — держит до концовки,
      затем основной кусок 10–25 с (перед анекдотом — короткая заставка «Анекдот!»);
  если до финального вылета осталось место — второй кусок другого вида (туда, где меньше ударов);
  концовка, после имени чемпиона:
      o+1.9  «лайк» — пока паук жмёт лайк;
      o+4.5  ответ на тизер (loop.payoff) или «напиши в комментах» (плашка «кого вернуть / угадал?»);
      o+9.8  «подпишись» — на турнирной сетке, к колокольчику подписки (кнопка нажимается на o+10.8).
Не звучит: последние 0.8 с перед финальным вылетом и до o+1.9 (вылет, стоп-кадр, имя чемпиона).

Повторы: контент и тизеры звучат один раз (state.jokes_used); призывы и заставки — по кругу,
давно не звучавшие первыми. Контент подбирается к выпуску (need/fit: паук в банке, тема сезона,
премьера/финал, банка этапа, утро/вечер, день недели) и чередует виды (гороскоп → анекдот → новости…).
Мат — только «пипом» и не раньше 10-й секунды ролика (lexicon.PEAK_MIN_T), как и в титрах.
Победителя озвучка не знает — спойлеров нет.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import lexicon

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "jokes.yaml"
ASSETS = ROOT / "assets" / "jokes"
INDEX = ASSETS / "index.json"
MSK = dt.timezone(dt.timedelta(hours=3))
FPS = 30

# Роли голосов (диктор и темп — scripts/voice_jokes.py, без эффектов) и звуки после панчлайна
VOICES = ("диктор", "рассказчик", "ведущая", "белка", "найткор", "демон", "робот", "бабка", "пьяный",
          "призрак", "ведьма", "телефон", "мегафон", "эхо", "замедленный",
          "пережарка", "заика", "хор", "шёпот", "вокодер", "комментатор")
SPECIAL = ("пауза", "звук")
STINGS = ("бадумтсс", "сверчки", "тромбон", "бум", "сирена", "нет")
NEED_KEYS = ("spider", "theme", "kind", "loc", "part", "weekday", "format", "g")
WEIGHTS = {"spider": 3.0, "theme": 3.0, "kind": 2.5, "loc": 1.5, "part": 1.5, "weekday": 1.5, "format": 3.0,
           "g": 0.0}

CONTENT = ("joke", "horoscope", "prediction", "news", "fact", "affirmation", "weather", "ad", "lifehack")
RECYCLE = ("cta_like", "cta_comment", "cta_sub", "hook")         # звучат по кругу
COMM = ("comm", "comm_name")                                    # комментатор: реплики и имена
KINDS = CONTENT + RECYCLE + COMM + ("loop",)
KIND_NAMES = {"joke": "анекдот", "horoscope": "гороскоп", "prediction": "предсказание", "news": "новости",
              "fact": "факт", "affirmation": "аффирмации", "weather": "погода", "ad": "реклама",
              "lifehack": "лайфхак", "tease": "тизер", "payoff": "ответ", "cta_like": "лайк",
              "cta_comment": "коммент", "cta_sub": "подписка", "hook": "заставка", "comm": "комментатор",
              "comm_name": "имя"}

FX_VERSION = 2                 # поменять — workflow jokes-voice переозвучит всё (2 — голоса без эффектов)
# Версии отдельных голосов: правка голоса → +1 здесь, переозвучатся только реплики с ним
VOICE_REV: dict[str, int] = {}
CENSOR = re.compile(r"[A-Za-zА-Яа-яЁё]*\*+[A-Za-zА-Яа-яЁё]*")
LOW_STOCK = 20                 # меньше стольких единиц контента в запасе — напомнить админу

# Громкие события боя: вес «перекрытия» голоса (под панчлайном — вдвое)
LOUD = {"slam_big": 0.6, "drop": 0.8, "vs": 2.0, "reveal": 4.0, "fanfare": 2.5, "lid_pop": 1.0,
        "slowin": 0.25, "finisher": 0.4}

TEASE_MAX = 4.8                # тизер в начале, с
GAP = 0.3                      # пауза между кусками, с


# ------------------------------------------------------------------ тексты и файлы
@lru_cache(maxsize=1)
def load() -> tuple:
    """Все озвучиваемые единицы. Петля (loop) раскрывается в две: <id>.tease и <id>.payoff."""
    out = []
    for j in raw_items():
        base = {"need": dict(j.get("need") or {}), "fit": dict(j.get("fit") or {}), "base": str(j["id"]),
                "event": j.get("event"), "named": bool(j.get("named")), "spider": j.get("spider")}
        kind = j.get("kind") or "joke"
        if kind == "loop":
            out.append(dict(base, id=f"{j['id']}.tease", kind="tease",
                            lines=[tuple(x) for x in j["tease"]], end="нет"))
            out.append(dict(base, id=f"{j['id']}.payoff", kind="payoff",
                            lines=[tuple(x) for x in j["payoff"]], end=j.get("end") or "нет"))
        else:
            out.append(dict(base, id=str(j["id"]), kind=kind,
                            lines=[tuple(x) for x in j["lines"]], end=j.get("end") or "нет"))
    return tuple(out)


def raw_items() -> list[dict]:
    return (yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}).get("jokes") or []


def by_id() -> dict:
    return {j["id"]: j for j in load()}


def joke_hash(j: dict) -> str:
    data = {"lines": [list(x) for x in j["lines"]], "end": j["end"], "fx": FX_VERSION}
    rev = {v: VOICE_REV[v] for v, _ in j["lines"] if VOICE_REV.get(v, 1) > 1}
    if rev:
        data["rev"] = rev
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def has_bleep(j: dict) -> bool:
    return any(CENSOR.search(t) for v, t in j["lines"] if v not in SPECIAL)


def spoken_text(j: dict) -> str:
    return " ".join(t for v, t in j["lines"] if v not in SPECIAL)


def read_index() -> dict:
    try:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def voiced(j: dict, idx: dict) -> dict | None:
    """Запись озвучки, если файл есть и озвучен по текущему тексту (правка текста = нужна переозвучка)."""
    e = idx.get(j["id"])
    if e and e.get("hash") == joke_hash(j) and (ASSETS / e["file"]).exists():
        return e
    return None


def read_audio(path, sr: int = 44100) -> np.ndarray:
    """Файл озвучки → float32 (n, 2) с частотой sr (через ffmpeg: ogg/opus scipy не читает)."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).reshape(-1, 2).copy()


# ------------------------------------------------------------------ условия и актуальность
def context(episode: dict, when: dt.datetime | None = None) -> dict:
    """Что известно о выпуске до боя (победитель — нет: озвучка не спойлерит)."""
    when = (when or dt.datetime.now(MSK)).astimezone(MSK)
    return {"theme": episode.get("theme") or "none", "kind": episode.get("kind") or "qualifier",
            "loc": episode.get("location") or "pickles", "spiders": {s["id"] for s in episode["slots"]},
            "weekday": when.weekday(), "part": "morning" if when.hour < 12 else "evening",
            "format": episode.get("format") or "royale", "g": None}


def _as_list(v):
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def _match(key: str, want, ctx: dict) -> bool:
    if key == "spider":
        return all(s in ctx["spiders"] for s in _as_list(want))
    if key == "g" and ctx.get("g") is None:               # род важен только в реплике про конкретного паука
        return True
    return ctx.get(key) in _as_list(want)


def allowed(j: dict, ctx: dict) -> bool:
    return all(_match(k, v, ctx) for k, v in j["need"].items())


def score(j: dict, ctx: dict) -> float:
    s = sum(WEIGHTS.get(k, 1.0) for k in j["need"])
    s += sum(0.7 * WEIGHTS.get(k, 1.0) for k, v in j["fit"].items() if _match(k, v, ctx))
    return s


def stock(used, idx: dict | None = None) -> int:
    """Сколько озвученного контента без условий ещё не звучало (хватит на любой выпуск)."""
    idx = read_index() if idx is None else idx
    used = set(used or ())
    return sum(1 for j in load() if j["kind"] in CONTENT and not j["need"] and j["base"] not in used
               and voiced(j, idx))


# ------------------------------------------------------------------ место в бою
def _loud_events(D: dict) -> list[tuple[float, float]]:
    out = []
    for t, kind, kw in D["ev"]:
        if kind == "hit":
            w = 4.0 if kw.get("final") else 1.0 if kw.get("big") else 0.3
        else:
            w = LOUD.get(kind, 0.0)
        if w:
            out.append((t, w))
    return out


def window(D: dict, bleep: bool = False) -> tuple[float, float]:
    """Бой: после сброса пауков и до финального вылета (для одиночного куска)."""
    lo = D["intro_t"] + 1.2
    if bleep:
        lo = max(lo, lexicon.PEAK_MIN_T)
    return lo, D["final_t"] - 0.8


def place(D: dict, dur: float, bleep: bool = False, lo: float | None = None,
          hi: float | None = None) -> float | None:
    """Начало куска в окне [lo, hi]: меньше громкого под голосом (особенно под панчлайном),
    лучше закончить до дуэли, при прочих равных — пораньше."""
    w_lo, w_hi = window(D, bleep)
    lo = w_lo if lo is None else lo
    hi = w_hi if hi is None else hi
    if hi - lo < dur:
        return None
    ev = _loud_events(D)
    vs_t = next((t for t, k, _ in D["ev"] if k == "vs"), None)
    best, best_t = None, lo
    for t0 in np.arange(lo, hi - dur + 1e-6, 0.1):
        cost = 0.0
        for t, w in ev:
            if t0 - 0.1 <= t <= t0 + dur:
                cost += w * (2.0 if (t - t0) / dur > 0.65 else 1.0)
        if vs_t is not None and t0 + dur > vs_t:
            cost += 1.5 + 0.3 * (t0 + dur - vs_t)
        cost += 0.4 * (t0 - lo)                      # пауз в озвучке поменьше
        if best is None or cost < best:
            best, best_t = cost, float(t0)
    return best_t


# ------------------------------------------------------------------ выбор
class _Picker:
    def __init__(self, ctx, used, idx, rng):
        self.ctx, self.idx, self.rng = ctx, idx, rng
        self.used = list(used or ())
        self.used_set = set(self.used)
        self.last = {u: k for k, u in enumerate(self.used)}       # когда звучало в последний раз
        self.taken: set[str] = set()                               # уже в этом выпуске
        B = by_id()
        self.kind_last = {}
        for k, u in enumerate(self.used):
            j = B.get(u)
            if j:
                self.kind_last[j["kind"]] = k

    def ok(self, j, max_dur, t0=None):
        e = voiced(j, self.idx)
        if not e or float(e["dur"]) > max_dur or j["id"] in self.taken or not allowed(j, self.ctx):
            return None
        if t0 is not None and has_bleep(j) and t0 + float(e.get("bleep_at") or 0.0) < lexicon.PEAK_MIN_T:
            return None
        return e

    def content(self, max_dur, t0=None, kinds=CONTENT):
        """Самый уместный непрозвучавший кусок; виды чередуются (давно не звучавший вид — с бонусом)."""
        kinds = [k for k in CONTENT if k in kinds]
        order = sorted(kinds, key=lambda k: self.kind_last.get(k, -1))
        stale = {k: 2.0 * (1 - r / max(1, len(order) - 1)) for r, k in enumerate(order)}
        best = None
        for j in load():
            if j["kind"] not in stale or j["base"] in self.used_set:
                continue
            e = self.ok(j, max_dur, t0)
            if not e:
                continue
            sc = score(j, self.ctx) + stale[j["kind"]] + self.rng.uniform(0, 1.2)
            if best is None or sc > best[0]:
                best = (sc, j, e)
        return best[1:] if best else None

    def loop(self, max_tease, max_payoff):
        B = by_id()
        best = None
        for j in load():
            if j["kind"] != "tease" or j["base"] in self.used_set:
                continue
            e = self.ok(j, max_tease)
            p = B[f"{j['base']}.payoff"]
            ep = self.ok(p, max_payoff)
            if not e or not ep:
                continue
            sc = score(j, self.ctx) + self.rng.uniform(0, 1.2)
            if best is None or sc > best[0]:
                best = (sc, (j, e), (p, ep))
        return best[1:] if best else None

    def recycled(self, kind, max_dur, t0=None):
        """Призыв / заставка: давно не звучавшие первыми, среди равных — случайно."""
        cands = []
        for j in load():
            if j["kind"] != kind:
                continue
            e = self.ok(j, max_dur, t0)
            if e:
                cands.append((self.last.get(j["id"], -1), self.rng.random(), j, e))
        if not cands:
            return None
        cands.sort(key=lambda c: (c[0], c[1]))
        return cands[0][2], cands[0][3]


def _seg(j, e, t0, slot):
    return {"id": j["id"], "base": j["base"], "kind": j["kind"], "slot": slot, "t0": float(t0),
            "dur": float(e["dur"]), "file": str(ASSETS / e["file"]), "bleep": has_bleep(j)}


def plan(D: dict, episode: dict, used=(), when: dt.datetime | None = None, seed: int = 0,
         idx: dict | None = None) -> list[dict]:
    """Озвучка выпуска: список кусков {id, base, kind, slot, t0, dur, file} без наложений."""
    idx = read_index() if idx is None else idx
    P = _Picker(context(episode, when), used, idx, random.Random(seed))
    segs: list[dict] = []
    final_t = D["final_t"]
    total_t = D["total"] / FPS
    pre = D.get("pre_t", 0.0) or 0.0
    vs_t = next((t for t, k, _ in D["ev"] if k == "vs"), None)
    hard_end = final_t - 0.8
    t = pre + 0.15 if pre else 0.25

    o = final_t                                   # концовка: лайк → ответ на тизер / коммент → подписка
    has_bk = bool(D.get("bk"))
    out_end = total_t - 0.4
    like_end = o + 4.3
    mid_start = o + 4.5
    mid_end = min(o + (9.6 if has_bk else 7.0), out_end)
    sub_start = o + 9.8

    def take(j, e, t0, slot):
        P.taken.add(j["id"])
        segs.append(_seg(j, e, t0, slot))
        return t0 + float(e["dur"])

    # 1) тизер-петля с первой секунды
    lp = P.loop(TEASE_MAX, mid_end - (like_end + 0.2))       # ответ влезет, даже если лайк длинный
    payoff = None
    if lp:
        (tj, te), payoff = lp
        t = take(tj, te, t, "tease") + GAP

    # 2) основной кусок — сразу за тизером; лучше закончить до дуэли
    soft_end = vs_t - 0.3 if vs_t is not None and vs_t - 0.3 - t >= 12 else hard_end
    main = None
    for end in dict.fromkeys((soft_end, hard_end)):
        hook = P.recycled("hook", 2.6, t)
        options = []
        other = P.content(end - t, t0=t, kinds=[k for k in CONTENT if k != "joke"])
        if other:
            options.append(("other", other))
        if hook:
            h_end = t + float(hook[1]["dur"]) + 0.15
            joke = P.content(end - h_end, t0=h_end, kinds=("joke",))
            if joke:
                options.append(("joke", joke))
        if options:
            what, (j, e) = options[0] if len(options) == 1 else \
                (options[1] if P.rng.random() < 0.45 else options[0])
            if what == "joke":
                t = take(hook[0], hook[1], t, "hook") + 0.15
            main = j
            t = take(j, e, t, "main")
            break

    # 3) второй кусок — если до финального вылета ещё есть место
    lo2 = t + 1.2
    if hard_end - lo2 >= 6.0:
        kinds = [k for k in CONTENT if not main or k != main["kind"]]
        sec = P.content(hard_end - lo2, kinds=kinds)
        if sec:
            j, e = sec
            t0 = place(D, float(e["dur"]), False, lo=lo2, hi=hard_end)
            if t0 is not None and (not has_bleep(j)
                                   or t0 + float(e.get("bleep_at") or 0.0) >= lexicon.PEAK_MIN_T):
                take(j, e, t0, "second")

    # 4) концовка: лайк (пока паук жмёт лайк) → ответ на тизер или «напиши в комментах» → подписка
    cur = o + 1.9
    like = P.recycled("cta_like", like_end - cur)
    if like:
        cur = take(like[0], like[1], cur, "like") + 0.2
    st = max(cur, mid_start)
    if payoff and float(payoff[1]["dur"]) <= mid_end - st:
        take(payoff[0], payoff[1], st, "payoff")
    else:
        if payoff:                                               # ответ не влез — тизер тоже убираем
            segs[:] = [x for x in segs if x["slot"] != "tease"]
        com = P.recycled("cta_comment", mid_end - st)
        if com:
            take(com[0], com[1], st, "comment")
    if has_bk:
        sub = P.recycled("cta_sub", out_end - sub_start)
        if sub:
            take(sub[0], sub[1], sub_start, "sub")
    segs.sort(key=lambda s: s["t0"])
    return segs


def used_ids(segs: list[dict]) -> list[str]:
    """Что записать в state.jokes_used: у контента и петель — базовый id, у призывов — свой."""
    out = []
    for s in segs:
        k = s["base"] if s["kind"] in CONTENT + ("tease", "payoff") else s["id"]
        if k not in out:
            out.append(k)
    return out


def describe(segs: list[dict]) -> str:
    return " → ".join(f"{KIND_NAMES.get(s['kind'], s['kind'])} {s['base']}" for s in segs
                      if s["kind"] != "payoff")


# ------------------------------------------------------------------ короткий формат: комментатор (2026-11-01)
# Подпивасный комментатор говорит по событиям боя (D["calls"] из short_gen: старт, первый вылет, серия,
# «двое осталось», победа, следующий бой…). Перед репликой «named» звучит имя паука (comm_name).
# Важные события — первыми; в самую большую паузу боя встаёт короткий анекдот или другой кусок контента;
# остальные реплики — в оставшиеся места. Наложений нет; на финальном вылете и стоп-кадре — тишина.
COMM_PRI = {"start": 9, "winner": 9, "next": 7, "first_kill": 6, "two_left": 6, "last_one": 6,
            "boss_low": 5, "close": 5, "contact": 4, "three_left": 4, "multi": 3, "boost": 3, "finisher": 2}
JOKE_AFTER_PRI = 5            # анекдот ставится после реплик с таким приоритетом и выше
NAME_GAP = 0.05
MARGIN = 0.15


def _comm_pick(P: _Picker, event: str, max_dur: float, g: str | None = None):
    ctx = dict(P.ctx, g=g)
    cands = []
    for j in load():
        if j["kind"] != "comm" or j.get("event") != event or j["id"] in P.taken or not allowed(j, ctx):
            continue
        e = voiced(j, P.idx)
        if not e or float(e["dur"]) > max_dur:
            continue
        cands.append((P.last.get(j["id"], -1), P.rng.random(), j, e))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1]))
    return cands[0][2], cands[0][3]


def _name_clip(P: _Picker, sid: str):
    for j in load():
        if j["kind"] == "comm_name" and j.get("spider") == sid:
            e = voiced(j, P.idx)
            return (j, e) if e else None
    return None


def _resolve_event(ev: str, kw: dict, fmt: str) -> tuple[str, bool]:
    """Реплика победы зависит от формата: босс выстоял / толпа задавила / команда."""
    if ev == "winner":
        if fmt == "boss":
            return ("win_boss" if kw.get("team") == 0 else "win_crowd"), False
        if fmt == "team":
            return "win_team", False
        return "winner", True
    return ev, ev in ("first_kill", "multi", "last_one")


def plan_v2(D: dict, episode: dict, used=(), when: dt.datetime | None = None, seed: int = 0,
            idx: dict | None = None) -> list[dict]:
    idx = read_index() if idx is None else idx
    ctx = context(episode, when)
    P = _Picker(ctx, used, idx, random.Random(seed))
    segs: list[dict] = []
    slots = episode["slots"]
    fmt = episode.get("format") or "royale"
    final_t = D["final_t"]
    total_t = D["total"] / FPS
    quiet = (final_t - 0.6, final_t + 0.4)          # вылет и стоп-кадр — без голоса
    end_lim = total_t - 0.25

    def window(t0: float, winner: bool = False) -> float:
        """Сколько секунд свободно с t0 (до следующего куска, тишины на вылете или конца ролика)."""
        lim = end_lim
        if not winner and t0 < quiet[1]:
            lim = min(lim, quiet[0])
        for sg in segs:
            if sg["t0"] >= t0 - 1e-6:
                lim = min(lim, sg["t0"] - MARGIN)
            elif sg["t0"] + sg["dur"] + MARGIN > t0:
                return 0.0
        return lim - t0

    def shift(t0: float) -> float:
        """Если момент занят — сдвинуть сразу за занятый кусок (не дальше 0.8 с)."""
        for sg in segs:
            if sg["t0"] - MARGIN < t0 < sg["t0"] + sg["dur"] + MARGIN:
                t1 = sg["t0"] + sg["dur"] + MARGIN
                return t1 if t1 - t0 <= 0.8 else -1.0
        return t0

    def take(j, e, t0, slot):
        P.taken.add(j["id"])
        segs.append(_seg(j, e, t0, slot))
        segs.sort(key=lambda x: x["t0"])

    def place_comm(t, ev, kw) -> None:
        ev2, named = _resolve_event(ev, kw, fmt)
        who = kw.get("who")
        sid = slots[who]["id"] if isinstance(who, int) and 0 <= who < len(slots) else None
        g = slots[who].get("g", "m") if sid else None
        t0 = shift(t + 0.1)
        if t0 < 0:
            return
        win = window(t0, winner=ev == "winner")
        name = _name_clip(P, sid) if named and sid else None
        n_dur = float(name[1]["dur"]) + NAME_GAP if name else 0.0
        ph = _comm_pick(P, ev2, win - n_dur, g)
        if not ph and name:                       # имя с репликой не влезло — реплика без имени, если есть такая
            return
        if not ph:
            return
        if name:
            take(name[0], name[1], t0, "name")
            t0 += n_dur
        take(ph[0], ph[1], t0, "comm")

    calls = [(t, ev, kw) for t, ev, kw in D.get("calls", []) if ev in COMM_PRI]
    calls.sort(key=lambda c: (-COMM_PRI[c[1]], c[0]))
    for t, ev, kw in calls:
        if COMM_PRI[ev] >= JOKE_AFTER_PRI:
            place_comm(t, ev, kw)

    # анекдот (или другой короткий кусок) — в самую большую паузу боя
    lo, hi = 2.0, quiet[0]
    edges = [lo] + [x for sg in segs for x in (sg["t0"] - MARGIN, sg["t0"] + sg["dur"] + MARGIN)
                    if lo < x < hi] + [hi]
    gaps = []
    for sg_t0 in [lo] + [sg["t0"] + sg["dur"] + MARGIN for sg in segs]:
        if not lo <= sg_t0 < hi:
            continue
        w = window(sg_t0)
        if w > 0:
            gaps.append((w, sg_t0))
    del edges
    if gaps:
        w, g0 = max(gaps)
        pick_ = P.content(w - 0.1, t0=g0 + 0.1, kinds=("joke",)) or P.content(w - 0.1, t0=g0 + 0.1)
        if pick_:
            take(pick_[0], pick_[1], g0 + 0.1, "main")

    for t, ev, kw in calls:
        if COMM_PRI[ev] < JOKE_AFTER_PRI:
            place_comm(t, ev, kw)
    return segs
