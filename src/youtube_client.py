"""YouTube Data API v3 + YouTube Analytics API v2.

Авторизация — OAuth refresh token из переменных окружения:
YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN (получить: python -m scripts.get_refresh_token).
"""
from __future__ import annotations

import datetime as dt
import os
import time

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def _creds() -> Credentials:
    return Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=SCOPES,
    )


class YouTube:
    def __init__(self):
        c = _creds()
        self.yt = build("youtube", "v3", credentials=c, cache_discovery=False)
        self.ya = build("youtubeAnalytics", "v2", credentials=c, cache_discovery=False)

    def upload(self, path: str, title: str, description: str, tags: list[str], category_id: str,
               made_for_kids: bool, synthetic: bool) -> str:
        status = {"privacyStatus": "public", "selfDeclaredMadeForKids": made_for_kids,
                  "containsSyntheticMedia": synthetic}
        body = {"snippet": {"title": title, "description": description, "tags": tags,
                            "categoryId": category_id, "defaultLanguage": "ru"},
                "status": status}
        media = MediaFileUpload(path, mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
        req = self.yt.videos().insert(part="snippet,status", body=body, media_body=media)
        resp = None
        retries = 0
        while resp is None:
            try:
                _, resp = req.next_chunk()
            except HttpError as e:
                if e.resp.status == 400 and "containsSyntheticMedia" in status:
                    status.pop("containsSyntheticMedia")    # если поле не поддерживается — без него
                    media = MediaFileUpload(path, mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
                    req = self.yt.videos().insert(part="snippet,status", body=body, media_body=media)
                    continue
                if e.resp.status in (500, 502, 503, 504) and retries < 5:
                    retries += 1
                    time.sleep(2 ** retries)
                    continue
                raise
        return resp["id"]

    def post_comment(self, video_id: str, text: str) -> None:
        # Закрепить комментарий через API нельзя — только вручную в YouTube Studio.
        self.yt.commentThreads().insert(part="snippet", body={
            "snippet": {"videoId": video_id, "topLevelComment": {"snippet": {"textOriginal": text}}}
        }).execute()

    def comments(self, video_id: str, limit: int = 300) -> list[str]:
        out, token = [], None
        while len(out) < limit:
            try:
                r = self.yt.commentThreads().list(part="snippet", videoId=video_id, maxResults=100,
                                                  pageToken=token, textFormat="plainText",
                                                  order="relevance").execute()
            except HttpError as e:
                if e.resp.status == 403:      # комментарии отключены
                    return out
                raise
            for it in r.get("items", []):
                out.append(it["snippet"]["topLevelComment"]["snippet"]["textDisplay"])
            token = r.get("nextPageToken")
            if not token:
                break
        return out[:limit]

    def stats(self, video_ids: list[str]) -> dict[str, dict]:
        """Быстрые счётчики Data API (доступны сразу после публикации)."""
        res = {}
        for i in range(0, len(video_ids), 50):
            r = self.yt.videos().list(part="statistics", id=",".join(video_ids[i:i + 50])).execute()
            for it in r.get("items", []):
                s = it["statistics"]
                res[it["id"]] = {"views": int(s.get("viewCount", 0)), "likes": int(s.get("likeCount", 0)),
                                 "comments": int(s.get("commentCount", 0))}
        return res

    def analytics(self, video_id: str, published: str) -> dict:
        """Удержание и подписки из Analytics API (данные приходят с задержкой до 1–2 суток)."""
        start = published[:10]
        end = dt.date.today().isoformat()
        r = self.ya.reports().query(
            ids="channel==MINE", startDate=start, endDate=end,
            metrics="views,likes,comments,averageViewDuration,averageViewPercentage,subscribersGained",
            dimensions="video", filters=f"video=={video_id}",
        ).execute()
        rows = r.get("rows") or []
        if not rows:
            return {}
        names = [h["name"] for h in r["columnHeaders"]]
        return {k: v for k, v in zip(names, rows[0]) if k != "video"}

    def channel_subscribers(self) -> int:
        r = self.yt.channels().list(part="statistics", mine=True).execute()
        return int(r["items"][0]["statistics"].get("subscriberCount", 0))
