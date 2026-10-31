"""Выбор параметров ролика: Thompson sampling с Beta-приорами по осям config/param_space.yaml.

Оси (axes) бандит выбирает сам; наблюдаемые оси (observed, например слот выхода) задаёт расписание —
бандит их не выбирает, но копит по ним оценки для отчёта; остальное зафиксировано (fixed).

Награда ролика r ∈ [0, 1] считается, когда метрики окончательные (через 72+ ч: досмотр из Analytics
приходит через 2–3 суток) — это процентиль среди прошлых роликов, в основном по досмотру:
    0.6 · досмотр (средний % просмотра) + 0.2 · просмотры + 0.2 · вовлечённость (лайки, комменты, подписки).
Просмотры одного ролика бимодальны (≈200 или ≈1000: прошёл ли он пробную раздачу YouTube), поэтому
на них бандит смотрит меньше. Обновление: a += r, b += 1 − r.
"""
from __future__ import annotations

import random

W_RET, W_VIEWS, W_ENG = 0.6, 0.2, 0.2
V2_MIN = 5                      # с стольких роликов нового формата сравниваем только с ними


def axes(space: dict) -> dict:
    """Оси, которые выбирает бандит (старый формат файла — все ключи верхнего уровня)."""
    if "axes" in space:
        return space["axes"] or {}
    return {k: v for k, v in space.items() if isinstance(v, list)}


def observed(space: dict) -> dict:
    return space.get("observed") or {}


def fixed(space: dict) -> dict:
    return dict(space.get("fixed") or {})


def _ensure(bandit: dict, space: dict) -> None:
    for axis, options in {**axes(space), **observed(space)}.items():
        bandit.setdefault(axis, {})
        for opt in options:
            bandit[axis].setdefault(str(opt), [1.0, 1.0])   # Beta(1, 1)


def sample(bandit: dict, axis: str, options: list, rng: random.Random, explore: bool = False):
    """Один вариант оси: Thompson sampling (или случайно, если explore)."""
    if explore:
        return rng.choice(list(options))
    best, best_val = None, -1.0
    for opt in options:
        a, b = bandit.get(axis, {}).get(str(opt), [1.0, 1.0])
        val = rng.betavariate(a, b)
        if val > best_val:
            best, best_val = opt, val
    return best


def choose(bandit: dict, space: dict, exploration_rate: float, rng: random.Random) -> tuple[dict, bool]:
    """Параметры ролика: зафиксированные + выбранные по осям. Наблюдаемые оси задаёт вызывающий."""
    _ensure(bandit, space)
    explore = rng.random() < exploration_rate
    params = fixed(space)
    for axis, options in axes(space).items():
        params[axis] = sample(bandit, axis, options, rng, explore)
    return params, explore


def choose_format(bandit: dict, space: dict, exploration_rate: float, rng: random.Random,
                  exclude: str | None = None) -> str:
    """Формат следующего отборочного боя; подряд один и тот же формат не ставим."""
    _ensure(bandit, space)
    opts = [o for o in axes(space).get("format", ["duel"]) if o != exclude] or ["duel"]
    return sample(bandit, "format", opts, rng, rng.random() < exploration_rate)


def engagement(m: dict) -> float:
    views = max(m.get("views", 0) or 0, 1)
    return ((m.get("likes", 0) or 0) + (m.get("comments", 0) or 0) + 3 * (m.get("subscribersGained", 0) or 0)) / views


def raw_score(m: dict) -> float:
    """Сводный score для отчётов: досмотр, конверсия в подписки, вовлечённость."""
    views = max(m.get("views", 0), 1)
    retention = min((m.get("averageViewPercentage") or 0) / 100.0, 1.5) / 1.5   # в Shorts бывает >100% из-за повторов
    sub_rate = (m.get("subscribersGained") or 0) / views
    eng_rate = ((m.get("likes") or 0) + (m.get("comments") or 0)) / views
    return 0.5 * retention + 0.3 * min(sub_rate * 100, 1.0) + 0.2 * min(eng_rate * 10, 1.0)


def _percentile(value: float, history: list[float]) -> float:
    if not history:
        return 0.5
    below = sum(1 for h in history if h < value)
    equal = sum(1 for h in history if h == value)
    return (below + 0.5 * equal) / len(history)


def reward(video: dict, past_videos: list[dict]) -> float:
    m = video["metrics"]
    hist = [v for v in past_videos if v.get("metrics")]
    v2 = [v for v in hist if v.get("v2")]
    if len(v2) >= V2_MIN:                        # короткий формат сравниваем с коротким
        hist = v2
    views = [v["metrics"].get("views", 0) or 0 for v in hist]
    eng = [engagement(v["metrics"]) for v in hist]
    p_views = _percentile(m.get("views", 0) or 0, views)
    p_eng = _percentile(engagement(m), eng)
    ret = m.get("averageViewPercentage")
    if ret is None:                              # досмотр так и не пришёл — по тому, что есть
        return round(0.6 * p_views + 0.4 * p_eng, 4)
    rets = [v["metrics"]["averageViewPercentage"] for v in hist
            if v["metrics"].get("averageViewPercentage") is not None]
    return round(W_RET * _percentile(float(ret), rets) + W_VIEWS * p_views + W_ENG * p_eng, 4)


def update(bandit: dict, space: dict, params: dict, r: float) -> None:
    _ensure(bandit, space)
    known = {**axes(space), **observed(space)}
    for axis, opt in params.items():
        if axis in known and axis in bandit and str(opt) in bandit[axis]:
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


def summary(bandit: dict, space: dict | None = None) -> dict:
    """Средние оценки по каждому варианту — для отчёта (с space — только действующие оси)."""
    keep = set({**axes(space), **observed(space)}) if space else None
    return {axis: {opt: round(a / (a + b), 3) for opt, (a, b) in opts.items()}
            for axis, opts in bandit.items() if keep is None or axis in keep}
