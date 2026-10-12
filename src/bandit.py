"""Выбор параметров ролика: Thompson sampling с Beta-приорами по каждой оси param_space.yaml.

Награда ролика r ∈ [0, 1] — процентиль его качества среди прошлых роликов
(половина — сводный score, половина — просмотры за 24 ч). Обновление: a += r, b += 1 − r.
"""
from __future__ import annotations

import random


def _ensure(bandit: dict, space: dict) -> None:
    for axis, options in space.items():
        bandit.setdefault(axis, {})
        for opt in options:
            bandit[axis].setdefault(str(opt), [1.0, 1.0])   # Beta(1, 1)


def choose(bandit: dict, space: dict, exploration_rate: float, rng: random.Random) -> tuple[dict, bool]:
    _ensure(bandit, space)
    explore = rng.random() < exploration_rate
    params = {}
    for axis, options in space.items():
        if explore:
            params[axis] = rng.choice(options)
            continue
        best, best_val = None, -1.0
        for opt in options:
            a, b = bandit[axis][str(opt)]
            val = rng.betavariate(a, b)
            if val > best_val:
                best, best_val = opt, val
        params[axis] = best
    return params, explore


def raw_score(m: dict) -> float:
    """Сводный score: досмотр, конверсия в подписки, вовлечённость."""
    views = max(m.get("views", 0), 1)
    retention = min(m.get("averageViewPercentage", 0) / 100.0, 1.5) / 1.5   # в Shorts бывает >100% из-за повторов
    sub_rate = m.get("subscribersGained", 0) / views
    eng_rate = (m.get("likes", 0) + m.get("comments", 0)) / views
    return 0.5 * retention + 0.3 * min(sub_rate * 100, 1.0) + 0.2 * min(eng_rate * 10, 1.0)


def _percentile(value: float, history: list[float]) -> float:
    if not history:
        return 0.5
    below = sum(1 for h in history if h < value)
    equal = sum(1 for h in history if h == value)
    return (below + 0.5 * equal) / len(history)


def reward(video: dict, past_videos: list[dict]) -> float:
    m = video["metrics"]
    hist_scores = [raw_score(v["metrics"]) for v in past_videos if v.get("metrics")]
    hist_views = [v["metrics"].get("views", 0) for v in past_videos if v.get("metrics")]
    return 0.5 * _percentile(raw_score(m), hist_scores) + 0.5 * _percentile(m.get("views", 0), hist_views)


def update(bandit: dict, space: dict, params: dict, r: float) -> None:
    _ensure(bandit, space)
    for axis, opt in params.items():
        if axis in bandit and str(opt) in bandit[axis]:
            bandit[axis][str(opt)][0] += r
            bandit[axis][str(opt)][1] += 1.0 - r


def apply_bias(bandit: dict, space: dict, bias: dict) -> None:
    """Мягкая поправка от анализа комментариев Claude: ±0.5 псевдонаблюдения максимум."""
    _ensure(bandit, space)
    for axis, opts in (bias or {}).items():
        for opt, delta in (opts or {}).items():
            if axis in bandit and str(opt) in bandit[axis]:
                d = max(-0.5, min(0.5, float(delta)))
                if d > 0:
                    bandit[axis][str(opt)][0] += d
                else:
                    bandit[axis][str(opt)][1] += -d


def summary(bandit: dict) -> dict:
    """Средние оценки по каждому варианту — для отчёта."""
    return {axis: {opt: round(a / (a + b), 3) for opt, (a, b) in opts.items()}
            for axis, opts in bandit.items()}
