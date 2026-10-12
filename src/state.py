"""Хранение состояния конвейера в data/state.json (коммитится в репозиторий после каждого запуска)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
STATE_PATH = DATA_DIR / "state.json"
CACHE_DIR = ROOT / "cache"      # неизменяемые заготовки (фоны, звуки)
OUT_DIR = ROOT / "out"          # готовые ролики (не коммитятся)


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "tournament": None,      # создаётся tournament.new_tournament
        "videos": [],            # история опубликованных роликов и их метрик
        "bandit": {},            # счётчики Beta(a, b) по осям параметров
        "insights": [],          # заметки Claude после анализа
    }


def save_state(state: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)
