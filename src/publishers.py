"""Публикация на площадки, кроме YouTube (он в youtube_client.py).

  * Telegram — посты сезона (sendPhoto: анонс, участники, итоги), их забирает в Дзен @zen_sync_bot.
    Видеопост ролика (sendVideo, облегчённая копия ≤19 МБ) — только при platforms.telegram_videos.
  * VK — video.save в сообщество с публикацией на стене. Нужен пользовательский токен с правом
    video (VK выдаёт его по заявке в devsupport@corp.vk.com), поэтому по умолчанию выключено.
  * Служебные уведомления — личные сообщения админу через того же Telegram-бота.

Каждая площадка независима: ошибка одной не мешает остальным.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import requests

TG_API = "https://api.telegram.org/bot{token}/{method}"
VK_API = "https://api.vk.com/method/{method}"
VK_V = "5.199"
DZEN_LIMIT = 19 * 1024 * 1024


# ------------------------------------------------------------------ облегчённая копия
def light_copy(src: Path, limit: int = DZEN_LIMIT) -> Path:
    """720×1280, битрейт подбирается по длительности, чтобы уложиться в лимит Дзена."""
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout)
    dst = src.with_name(src.stem + "_tg.mp4")
    budget_kbit = limit * 8 / 1024 * 0.92 / dur          # с запасом на контейнер
    v_kbit = int(max(900, min(3500, budget_kbit - 128)))
    for attempt in range(3):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", "scale=720:1280",
                        "-c:v", "libx264", "-preset", "slow", "-b:v", f"{v_kbit}k", "-maxrate", f"{int(v_kbit * 1.3)}k",
                        "-bufsize", f"{v_kbit * 2}k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", str(dst)], check=True)
        if dst.stat().st_size <= limit:
            return dst
        v_kbit = int(v_kbit * 0.8)
    return dst


# ------------------------------------------------------------------ Telegram
def _tg(method: str, **kw):
    token = os.environ["TG_BOT_TOKEN"]
    r = requests.post(TG_API.format(token=token, method=method), timeout=300, **kw)
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method}: {data.get('description')}")
    return data["result"]


def telegram_caption(title: str, lab: dict, standings: list[str]) -> str:
    """Первая строка ≤140 знаков — Дзен делает из неё заголовок."""
    head = title.replace("#shorts", "").strip()[:138]
    body = [head, "", f"{lab['title_label']}. Болей в комментариях: напиши имя паука — "
            "голоса дают ему подкормку в следующем бою.", *standings[:3], "", lab["next_label"]]
    return "\n".join(body)[:1000]


def publish_telegram(video: Path, caption: str) -> dict:
    light = light_copy(video)
    with open(light, "rb") as f:
        res = _tg("sendVideo", data={"chat_id": os.environ["TG_CHANNEL"], "caption": caption,
                                     "supports_streaming": "true", "width": 720, "height": 1280},
                  files={"video": (light.name, f, "video/mp4")})
    return {"message_id": res["message_id"], "size_mb": round(light.stat().st_size / 2 ** 20, 1)}


def publish_photo(image: Path, caption: str) -> dict:
    """Пост-картинка в канал. Подпись длиннее лимита фото уходит следующим сообщением."""
    short = caption if len(caption) <= 1024 else caption.split("\n")[0]
    with open(image, "rb") as f:
        res = _tg("sendPhoto", data={"chat_id": os.environ["TG_CHANNEL"], "caption": short},
                  files={"photo": (Path(image).name, f, "image/png")})
    if short != caption:
        _tg("sendMessage", data={"chat_id": os.environ["TG_CHANNEL"], "text": caption[:4000],
                                 "disable_web_page_preview": "true"})
    return {"message_id": res["message_id"]}


def publish_text(text: str) -> dict:
    res = _tg("sendMessage", data={"chat_id": os.environ["TG_CHANNEL"], "text": text[:4000],
                                   "disable_web_page_preview": "true"})
    return {"message_id": res["message_id"]}


def notify_admin(text: str) -> None:
    chat = os.environ.get("TG_ADMIN_CHAT_ID")
    if not (chat and os.environ.get("TG_BOT_TOKEN")):
        return
    try:
        _tg("sendMessage", data={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": "true"})
    except Exception as e:                       # уведомление не должно ронять запуск
        print("notify:", e)


# ------------------------------------------------------------------ VK
def _vk(method: str, **params):
    params.update(access_token=os.environ["VK_USER_TOKEN"], v=VK_V)
    r = requests.post(VK_API.format(method=method), data=params, timeout=60).json()
    if "error" in r:
        raise RuntimeError(f"VK {method}: {r['error'].get('error_msg')}")
    return r["response"]


def publish_vk(video: Path, title: str, description: str) -> dict:
    gid = os.environ["VK_GROUP_ID"].lstrip("-")
    save = _vk("video.save", name=title[:128], description=description[:5000], group_id=gid,
               wallpost=1, repeat=1)
    with open(video, "rb") as f:
        up = requests.post(save["upload_url"], files={"video_file": (video.name, f, "video/mp4")},
                           timeout=600).json()
    if "error" in up:
        raise RuntimeError(f"VK upload: {up}")
    return {"video_id": save.get("video_id"), "owner_id": save.get("owner_id")}


# ------------------------------------------------------------------ проверка доступа
def check() -> dict:
    out = {}
    if os.environ.get("TG_BOT_TOKEN"):
        try:
            me = _tg("getMe")
            ch = _tg("getChat", data={"chat_id": os.environ.get("TG_CHANNEL", "")})
            out["telegram"] = f"ok: бот @{me['username']}, канал «{ch.get('title')}»"
        except Exception as e:
            out["telegram"] = f"ОШИБКА: {e}"
    else:
        out["telegram"] = "нет TG_BOT_TOKEN"
    if os.environ.get("VK_USER_TOKEN"):
        try:
            g = _vk("groups.getById", group_id=os.environ.get("VK_GROUP_ID", "").lstrip("-"))
            out["vk"] = "ok: " + json.dumps(g, ensure_ascii=False)[:120]
        except Exception as e:
            out["vk"] = f"ОШИБКА: {e}"
    else:
        out["vk"] = "выключено (нет VK_USER_TOKEN)"
    return out
