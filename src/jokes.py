"""Анекдоты-озвучка поверх боя: один анекдот на ролик, к выпуску — самый подходящий, без повторов.

Тексты — config/jokes.yaml; озвученные файлы — assets/jokes/<id>.ogg и assets/jokes/index.json
(их делает scripts/voice_jokes.py в workflow jokes-voice: Piper + эффекты; конвейер TTS не запускает).

Как выбирается анекдот (pick):
  * только неозвученные пропускаются, а уже звучавшие не повторяются никогда (state.jokes_used);
  * need — жёсткие условия: паук в выпуске, тема сезона, вид выпуска, банка этапа, утро/вечер, день недели;
  * чем больше условий совпало (need и мягкие fit), тем анекдот «актуальнее» — он и выигрывает;
    анекдоты темы (Хэллоуин) звучат только в её сезоне, про паука — только когда он в банке;
  * анекдот должен поместиться в бой: от сброса пауков до финального вылета.

Куда ставится (place): в окно боя, туда, где меньше громких ударов и особенно — под панчлайн;
по возможности до дуэли («VS»), где своё напряжение. Анекдот с «пипом» — не раньше 10-й секунды
(lexicon.PEAK_MIN_T): начало ролика остаётся «чистым», как и титры.

Микс — audio.build_audio: голос поверх, музыка и бит приседают, пока звучит речь, удары — чуть меньше.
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

# Голоса (подробно — scripts/voice_jokes.py) и звуки после панчлайна
VOICES = ("диктор", "рассказчик", "ведущая", "белка", "найткор", "демон", "робот", "бабка", "пьяный",
          "призрак", "ведьма", "телефон", "мегафон", "эхо", "замедленный",
          "пережарка", "заика", "хор", "шёпот", "вокодер")
SPECIAL = ("пауза", "звук")
STINGS = ("бадумтсс", "сверчки", "тромбон", "бум", "сирена", "нет")
NEED_KEYS = ("spider", "theme", "kind", "loc", "part", "weekday")
WEIGHTS = {"spider": 3.0, "theme": 3.0, "kind": 2.5, "loc": 1.5, "part": 1.5, "weekday": 1.5}
FX_VERSION = 1                 # поменять — workflow jokes-voice переозвучит всё
# Версии отдельных голосов: правка эффекта голоса → +1 здесь, переозвучатся только анекдоты с ним
VOICE_REV = {"демон": 2, "призрак": 2, "замедленный": 2, "эхо": 2, "хор": 2, "заика": 2, "вокодер": 2,
             "пережарка": 2, "ведьма": 2}
CENSOR = re.compile(r"[A-Za-zА-Яа-яЁё]*\*+[A-Za-zА-Яа-яЁё]*")
LOW_STOCK = 10                 # меньше стольких «общих» анекдотов в запасе — предупредить админа

# Громкие события боя: вес «перекрытия» голоса (под панчлайном — вдвое)
LOUD = {"slam_big": 0.6, "drop": 0.8, "vs": 2.0, "reveal": 4.0, "fanfare": 2.5, "lid_pop": 1.0,
        "slowin": 0.25, "finisher": 0.4}


# ------------------------------------------------------------------ тексты и файлы
@lru_cache(maxsize=1)
def load() -> tuple:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    out = []
    for j in raw.get("jokes") or []:
        out.append({"id": str(j["id"]), "need": dict(j.get("need") or {}), "fit": dict(j.get("fit") or {}),
                    "lines": [tuple(x) for x in j["lines"]], "end": j.get("end") or "нет"})
    return tuple(out)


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


# ------------------------------------------------------------------ выбор
def context(episode: dict, when: dt.datetime | None = None) -> dict:
    """Что известно о выпуске до боя (победитель — нет: анекдоты не спойлерят)."""
    when = (when or dt.datetime.now(MSK)).astimezone(MSK)
    return {"theme": episode.get("theme") or "none", "kind": episode.get("kind") or "qualifier",
            "loc": episode.get("location") or "pickles", "spiders": {s["id"] for s in episode["slots"]},
            "weekday": when.weekday(), "part": "morning" if when.hour < 14 else "evening"}


def _as_list(v):
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def _match(key: str, want, ctx: dict) -> bool:
    if key == "spider":
        return all(s in ctx["spiders"] for s in _as_list(want))
    return ctx.get(key) in _as_list(want)


def allowed(j: dict, ctx: dict) -> bool:
    return all(_match(k, v, ctx) for k, v in j["need"].items())


def score(j: dict, ctx: dict) -> float:
    s = sum(WEIGHTS.get(k, 1.0) for k in j["need"])
    s += sum(0.7 * WEIGHTS.get(k, 1.0) for k, v in j["fit"].items() if _match(k, v, ctx))
    return s


def candidates(ctx: dict, used, idx: dict | None = None) -> list[tuple[float, dict, dict]]:
    idx = read_index() if idx is None else idx
    used = set(used or ())
    out = []
    for j in load():
        if j["id"] in used or not allowed(j, ctx):
            continue
        e = voiced(j, idx)
        if e:
            out.append((score(j, ctx), j, e))
    return out


def stock(used, idx: dict | None = None) -> int:
    """Сколько озвученных анекдотов без условий ещё не звучало (их хватает на любой выпуск)."""
    idx = read_index() if idx is None else idx
    used = set(used or ())
    return sum(1 for j in load() if not j["need"] and j["id"] not in used and voiced(j, idx))


def window(D: dict, bleep: bool = False) -> tuple[float, float]:
    """Где может звучать анекдот: после сброса пауков и до финального вылета."""
    lo = D["intro_t"] + 1.2
    if bleep:
        lo = max(lo, lexicon.PEAK_MIN_T)
    return lo, D["final_t"] - 0.8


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


def place(D: dict, dur: float, bleep: bool = False) -> float | None:
    """Время начала анекдота: меньше всего громкого под голосом (особенно под панчлайном),
    лучше закончить до дуэли, при прочих равных — пораньше в бою."""
    lo, hi = window(D, bleep)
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
        cost += 0.03 * (t0 - lo)
        if best is None or cost < best:
            best, best_t = cost, float(t0)
    return best_t


def pick(D: dict, episode: dict, used=(), when: dt.datetime | None = None, seed: int = 0,
         idx: dict | None = None) -> dict | None:
    """Анекдот для выпуска: самый актуальный из тех, что помещаются в бой. None — нечего ставить."""
    ctx = context(episode, when)
    cands = []
    for sc, j, e in candidates(ctx, used, idx):
        lo, hi = window(D, has_bleep(j))
        if float(e["dur"]) <= hi - lo:
            cands.append((sc, j, e))
    if not cands:
        return None
    rng = random.Random(seed)
    sc, j, e = max(cands, key=lambda c: (c[0] + rng.uniform(0, 0.9), c[1]["id"]))
    bleep = has_bleep(j)
    t0 = place(D, float(e["dur"]), bleep)
    if t0 is None:
        return None
    return {"id": j["id"], "file": str(ASSETS / e["file"]), "t0": t0, "dur": float(e["dur"]), "bleep": bleep,
            "score": round(sc, 2)}
