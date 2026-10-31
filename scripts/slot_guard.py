"""Решает, публиковать ли ролик в этом запуске по расписанию.

GitHub запускает cron с опозданием от минут до 5–7 часов и часто пропускает запуски.
Поэтому основной будильник — внешний (cron-job.org), он вызывает workflow_dispatch с
trigger=schedule точно по времени, а cron GitHub остаётся запасным. Этот скрипт пропускает лишние запуски:
  * публикуем только внутри окна: утро 08:45–12:40, день 12:45–21:30 МСК
    (окна длинные, чтобы опоздавший cron GitHub всё же выпустил ролик, пусть и позже;
    дневное окно тянется до вечера, чтобы старый будильник 18:50 тоже выпускал дневной ролик);
  * в окне выходит не больше одного ролика;
  * между роликами не меньше 3 часов.
Ручной запуск (workflow_dispatch без trigger=schedule) не ограничивается.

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
# (начало по МСК, длительность в минутах); вечернее окно переходит через полночь
WINDOWS = [((8, 45), 235), ((12, 45), 525)]     # 08:45–12:40 и 12:45–21:30 МСК
MIN_GAP_H = 3


def window_start(now: dt.datetime) -> dt.datetime | None:
    local = now.astimezone(MSK)
    for day in (0, -1):                               # окно могло начаться вчера (после полуночи)
        base = local + dt.timedelta(days=day)
        for (h, m), minutes in WINDOWS:
            start = base.replace(hour=h, minute=m, second=0, microsecond=0)
            if start <= local < start + dt.timedelta(minutes=minutes):
                return start
    return None


def decide(state: dict, now: dt.datetime, event: str) -> tuple[bool, str]:
    if event != "schedule":
        return True, "ручной запуск"
    start = window_start(now)
    if start is None:
        return False, "вне окна выпуска"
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
    # Внешний будильник шлёт workflow_dispatch с trigger=schedule — для него те же правила, что для cron
    event = os.environ.get("SLOT_EVENT") or os.environ.get("GITHUB_EVENT_NAME", "manual")
    go, why = decide(state, dt.datetime.now(dt.timezone.utc), event)
    print(f"go={'true' if go else 'false'}: {why}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"go={'true' if go else 'false'}\n")


if __name__ == "__main__":
    main()
