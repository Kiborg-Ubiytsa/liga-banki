"""Решает, публиковать ли ролик в этом запуске по расписанию.

GitHub запускает расписание с опозданием от минут до нескольких часов, иногда пропускает.
Поэтому в каждом окне выпуска стоит несколько запусков, а этот скрипт пропускает лишние:
  * публикуем только внутри окна (утро 08:45–12:00 МСК, вечер 18:45–22:00 МСК);
  * в окне выходит не больше одного ролика;
  * между роликами не меньше 4 часов.
Ручной запуск (workflow_dispatch) не ограничивается.

Только стандартная библиотека: работает до установки зависимостей и тратит секунды.
Печатает go=true|false и пишет его в $GITHUB_OUTPUT.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

MSK = dt.timezone(dt.timedelta(hours=3))
WINDOWS = [((8, 45), (12, 0)), ((18, 45), (22, 0))]     # МСК
MIN_GAP_H = 4


def window_start(now: dt.datetime) -> dt.datetime | None:
    local = now.astimezone(MSK)
    for (h1, m1), (h2, m2) in WINDOWS:
        start = local.replace(hour=h1, minute=m1, second=0, microsecond=0)
        end = local.replace(hour=h2, minute=m2, second=0, microsecond=0)
        if start <= local < end:
            return start
    return None


def decide(state: dict, now: dt.datetime, event: str) -> tuple[bool, str]:
    if event != "schedule":
        return True, "ручной запуск"
    start = window_start(now)
    if start is None:
        return False, "вне окна выпуска (запуск по расписанию сильно опоздал)"
    published = [dt.datetime.fromisoformat(v["published"]) for v in state.get("videos", [])
                 if v.get("published") and not str(v.get("video_id") or "").startswith("dry")]
    if any(p >= start for p in published):
        return False, "в этом окне ролик уже вышел"
    if published and (now - max(published)).total_seconds() < MIN_GAP_H * 3600:
        return False, f"прошлый ролик вышел меньше {MIN_GAP_H} ч назад"
    return True, "окно открыто, ролика ещё нет"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/state.json")
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    go, why = decide(state, dt.datetime.now(dt.timezone.utc), os.environ.get("GITHUB_EVENT_NAME", "manual"))
    print(f"go={'true' if go else 'false'}: {why}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"go={'true' if go else 'false'}\n")


if __name__ == "__main__":
    main()
