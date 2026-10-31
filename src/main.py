"""Один запуск конвейера: собрать метрики → обучиться → сгенерировать бой → загрузить.

    python -m src.main run              # боевой режим (нужны секреты YouTube и Claude)
    python -m src.main run --dry-run    # без YouTube: метрики подделываются, ролик кладётся в out/
    python -m src.main report           # сезон, карьеры, оценки параметров, выводы Claude
    python -m src.main reupload         # догрузить на YouTube последний ролик, который туда не попал
    python -m src.main theme [halloween|off] [--season N]   # тема сезона (см. config/events.yaml)
    python -m src.main post posts/<папка>   # разовый пост в Telegram (текст + картинка)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random

from . import analyst, bandit, cta, formats, jokes, metadata, publishers, season_posts, themes, tournament
from . import roster as rosters
from .state import CACHE_DIR, OUT_DIR, load_state, load_yaml, save_state


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def age_h(v: dict) -> float:
    return (now() - dt.datetime.fromisoformat(v["published"])).total_seconds() / 3600


# ---------- посты сезона в Telegram (оттуда — в Дзен) ----------
# Ролики в Telegram не дублируются (platforms.telegram_videos): канал ведёт на YouTube.
def channel_link(state: dict, cfg: dict, yt) -> str | None:
    """Ссылка на YouTube-канал: из настроек, из кэша в state или из YouTube API."""
    if cfg.get("youtube_url"):
        return cfg["youtube_url"]
    if state.get("youtube_channel_url"):
        return state["youtube_channel_url"]
    if yt is not None:
        try:
            state["youtube_channel_url"] = yt.channel_url()
            return state["youtube_channel_url"]
        except Exception as e:
            print("ссылка на канал:", e)
    return None


def post_results(state: dict, names: dict, roster: list[dict], platforms: dict, dry: bool,
                 links: dict) -> list[str]:
    """«Итоги сезона» — следующим выпуском после финала (не сразу: пост раскрыл бы победителя).
    Возвращает, что опубликовано (для отчёта админу)."""
    done = []
    for res in season_posts.pending_results(state):
        try:
            final_url = f"https://youtube.com/shorts/{res['final_video']}" if res.get("final_video") else None
            img = season_posts.render_results(res, OUT_DIR)
            txt = season_posts.results_text(res, names, roster, dict(links, final=final_url))
            if dry:
                (OUT_DIR / f"season{res['season']}_results.txt").write_text(txt, encoding="utf-8")
                print(f"итоги сезона {res['season']}: картинка и текст в {OUT_DIR}")
                continue
            if platforms.get("telegram"):
                publishers.publish_photo(img, txt)
                done.append(f"итоги сезона {res['season']}")
        except Exception as e:                   # итоги не должны мешать выпуску боя
            print("итоги сезона:", e)
            publishers.notify_admin(f"⚠️ Лига Банки: не удалось опубликовать итоги сезона {res['season']}.\n{e}")
        res["posted"] = True                     # не повторять в каждом выпуске
    return done


def announce_season(state: dict, lg: dict, names: dict, platforms: dict, dry: bool,
                    links: dict | None = None) -> list[str]:
    """В первом отборе сезона, после загрузки на YouTube — два поста в Telegram: «старт сезона»
    (со ссылками на первый бой и на канал) и «участники»."""
    try:
        img_start, img_cast = season_posts.render(lg, state, OUT_DIR)
        t_start, t_cast = season_posts.texts(lg, state, names, links=links)
        if dry:
            (OUT_DIR / f"season{lg['season']}_posts.txt").write_text(t_start + "\n\n-----\n\n" + t_cast,
                                                                    encoding="utf-8")
            print(f"анонс сезона {lg['season']}: картинки и тексты в {OUT_DIR}")
            return []
        done = []
        if platforms.get("telegram"):
            publishers.publish_photo(img_start, t_start)
            done.append(f"анонс сезона {lg['season']}")
            publishers.publish_photo(img_cast, t_cast)
            done.append("участники")
        lg["announced"] = True
        return done
    except Exception as e:                       # анонс не должен мешать выпуску боя
        print("анонс сезона:", e)
        publishers.notify_admin(f"⚠️ Лига Банки: не удалось опубликовать анонс сезона {lg['season']}.\n{e}")
        lg["announced"] = True                   # не повторять в каждом отборе
        return []


# ---------- 1. сбор метрик ----------
def collect(state: dict, yt, dry: bool, rng: random.Random, roster: list[dict]) -> list[str]:
    fresh = [v for v in state["videos"] if not v.get("final") and v.get("video_id")]
    new_comments: list[str] = []
    if not fresh:
        return new_comments
    quick = {} if dry else yt.stats([v["video_id"] for v in fresh])
    for v in fresh:
        m = dict(v.get("metrics", {}))
        if dry:
            views = int(rng.lognormvariate(6, 1.2) * min(1.0, age_h(v) / 24 + 0.2))
            m.update(views=views, likes=int(views * rng.uniform(0.02, 0.08)),
                     comments=int(views * rng.uniform(0.002, 0.02)),
                     averageViewPercentage=rng.uniform(50, 110),
                     subscribersGained=int(views * rng.uniform(0.0, 0.01)))
        else:
            m.update(quick.get(v["video_id"], {}))
            try:
                # Просмотры, лайки и комменты — только из счётчика: Analytics отстаёт на 1–2 суток
                # и раньше затирал свежие числа старыми (у отбора 4·2 было 103 → записалось 5).
                m.update({k: x for k, x in yt.analytics(v["video_id"], v["published"]).items()
                          if k not in COUNTER_FIELDS})
            except Exception as e:                 # Analytics иногда отстаёт — не валим запуск
                print("analytics:", e)
        v["metrics"] = m
        v.setdefault("snapshots", []).append({"at": now().isoformat(), **m})
        if not v.get("votes_counted") and age_h(v) >= 8:
            if dry:
                comments = [f"болею за {rng.choice(roster)['name']}" for _ in range(rng.randint(0, 15))]
            else:
                comments = yt.comments(v["video_id"])
            v["comments_sample"] = comments[:50]
            new_comments += comments
            v["votes_counted"] = True
        if age_h(v) >= FINAL_H:
            v["final"] = True
    return new_comments


COUNTER_FIELDS = ("views", "likes", "comments")
FINAL_H = 96             # досмотр из Analytics приходит через 57–72 ч — снимаем метрики до 4 суток
REWARD_FALLBACK_H = 120  # если досмотр так и не пришёл — награда по просмотрам и вовлечённости


def reward_ready(v: dict) -> bool:
    """Награда — по окончательным метрикам: досмотр есть и ролик снят последний раз (или ждать уже нечего)."""
    m = v.get("metrics") or {}
    if not m or v.get("reward") is not None:
        return False
    if m.get("averageViewPercentage") is not None and (v.get("final") or age_h(v) >= 72):
        return True
    return age_h(v) >= REWARD_FALLBACK_H


# ---------- 2. обучение ----------
def repair_views(state: dict) -> None:
    """Старые записи, где Analytics затёр просмотры отстающим числом: берём максимум по снимкам."""
    for v in state["videos"]:
        m = v.get("metrics") or {}
        best = max((s.get("views") or 0 for s in v.get("snapshots") or []), default=0)
        if m and best > (m.get("views") or 0):
            m["views"] = best


def learn(state: dict, space: dict, cfg: dict, roster: list[dict], new_comments: list[str]) -> None:
    repair_views(state)
    done = [v for v in state["videos"] if v.get("reward") is not None]
    for v in state["videos"]:
        if reward_ready(v):
            v["reward"] = round(bandit.reward(v, done), 4)
            bandit.update(state["bandit"], space, v["params"], v["reward"])
            done.append(v)
    if new_comments:
        votes = analyst.extract_votes(new_comments, roster, cfg["claude_model"])
        tournament.add_votes(state, votes)
        print("голоса:", votes)
    last = state["insights"][-1]["at"] if state["insights"] else None
    if last is None or (now() - dt.datetime.fromisoformat(last)).total_seconds() > 20 * 3600:
        comments = [c for v in state["videos"][-6:] for c in v.get("comments_sample", [])]
        res = analyst.analyze(state["videos"], bandit.summary(state["bandit"], space), comments, space,
                              cfg["claude_model"])
        if res:
            bandit.apply_bias(state["bandit"], space, res.get("param_bias"))
            state["insights"].append({"at": now().isoformat(), **res})
            state["insights"] = state["insights"][-30:]


# ---------- 3–4. генерация и загрузка ----------
def last_subscribers(state: dict) -> int | None:
    subs = state.get("subscribers") or []
    return subs[-1]["n"] if subs else None


def slot_name(t: dt.datetime | None = None) -> str:
    """Слот выхода для бандита (наблюдаемая ось): утро 09:00 или день 13:00 по Москве."""
    t = (t or now()).astimezone(dt.timezone(dt.timedelta(hours=3)))
    return "morning" if t.hour < 12 or (t.hour == 12 and t.minute < 40) else "midday"


def read_guesses(spec: dict, by_id: dict, yt, dry: bool, rng: random.Random) -> dict[str, list[str]]:
    """Ответы зрителей под роликом, где этот бой анонсировали: {исход: [ники]}."""
    vid = spec.get("announced")
    if not vid:
        return {}
    try:
        if dry:
            opts = formats.options(spec, by_id)
            comments = [{"author": f"@зритель{k}", "text": f"за {rng.choice(opts)['label']}", "at": f"{k:03d}"}
                        for k in range(rng.randint(0, 6))] if opts else []
        else:
            comments = yt.comments_full(vid)
        return formats.match_guesses(spec, comments, by_id)
    except Exception as e:                           # без угадавших ролик всё равно выходит
        print("угадавшие:", e)
        return {}


def produce(state: dict, space: dict, cfg: dict, chan: dict, roster: list[dict], yt, dry: bool,
            rng: random.Random, candidates: int) -> dict:
    """roster — все персонажи (и ушедшие: их имена нужны в итогах). Состав сезона — league.pool.
    Число подписчиков для призыва «1000 → новый режим» — последнее известное (cmd_run берёт свежее)."""
    from .short_gen import generate                    # тяжёлый импорт (matplotlib) — только тут
    names = {s["id"]: s["name"] for s in roster}
    lg = tournament.ensure_league(state, roster, rng, themes.schedule(),
                                  roster_for=lambda n: rosters.active(n, state))   # ротация — на старте сезона
    by_id = {s["id"]: s for s in roster}
    announce = season_posts.needed(lg)                 # первый отбор нового сезона
    final = tournament.is_final(lg)
    prev = season_posts.previous_champion(state, lg["season"]) if lg["episode"] == 1 else None

    def pick_format(prev_fmt):
        return bandit.choose_format(state["bandit"], space, cfg["exploration_rate"], rng, exclude=prev_fmt)

    spec = tournament.current_spec(state, rng, pick_format)          # бой этого выпуска (анонсирован заранее)
    nxt = tournament.plan_next(state, rng, pick_format)              # следующий — для анонса в концовке
    lab = tournament.labels(lg, names, prev_champ=names.get(prev) if prev else None, spec=spec,
                            next_spec=nxt, by_id=by_id)
    slots = tournament.episode_slots(lg, state, roster, rng, spec)
    params, explored = bandit.choose(state["bandit"], space, cfg["exploration_rate"], rng)
    params["format"] = spec["format"]
    params["slot"] = slot_name()
    guesses = read_guesses(spec, by_id, yt, dry, rng)
    target = int(cfg.get("subscriber_goal") or cta.SUBS_GOAL)
    goal = cta.goal(last_subscribers(state), target)
    episode = {"seed": rng.randrange(10 ** 6), "slots": slots, "params": params, **lab,   # lab несёт тему
               "subs": goal["subs"], "subs_goal": target, "format": spec["format"],
               "team_names": spec.get("team_names"), "sides": formats.sides(spec, names),
               "stakes": (lab["stakes"], lab["intro_sub"]), "guesses": guesses,
               "target_len": formats.target_len(spec["format"], params.get("length")),
               "gore": bool(cfg.get("gore"))}
    if (cfg.get("jokes") or {}).get("enabled", True):     # комментатор и анекдот в паузах (src/jokes.py)
        episode["jokes"] = {"used": list(state.get("jokes_used", []))}
    standings = tournament.standings_lines(state, names)   # до боя: иначе в «В финале» уже победитель
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"s{lg['season']}e{lg['episode']}.mp4"
    result = generate(episode, out, CACHE_DIR, candidates=candidates)
    voice = result.get("voice") or []
    if voice:
        state.setdefault("jokes_used", []).extend(jokes.used_ids(voice))
    fans = season_posts.top_fans(state) if final else None     # record_episode обнулит голоса сезона
    tournament.record_episode(state, slots, result)
    tournament.finish_planning(state, rng)                     # финал получает состав
    season_res = season_posts.save_results(state, lg, slots, result, fans) if final else None
    # название и описание — только из того, что известно до боя
    title = metadata.title(params.get("title_style", "format"), lab, None, by_id, final)
    desc = metadata.description(lab, slots, standings, chan["hashtags"], goal)
    platforms = cfg.get("platforms", {})
    pub: dict[str, dict] = {}

    def attempt(name, fn):
        try:
            pub[name] = {"ok": True, **(fn() or {})}
        except Exception as e:                      # площадки независимы
            pub[name] = {"ok": False, "error": str(e)[:300]}
            print(f"{name}: ОШИБКА {e}")

    vid = None
    upload = {"description": desc, "tags": metadata.tags(slots, lab.get("theme"), lab.get("kind"), lab.get("format")),
              "comment": metadata.first_comment(lab, final, goal)}
    if dry:
        vid = f"dry-s{lg['season']}e{lg['episode'] - 1}"
    else:
        if platforms.get("youtube", True):
            def yt_pub():
                v = yt.upload(str(out), title, desc, upload["tags"], chan["category_id"],
                              chan["made_for_kids"], chan["contains_synthetic_media"])
                try:
                    yt.post_comment(v, upload["comment"])
                except Exception as e:
                    print("comment:", e)
                return {"id": v, "url": f"https://youtube.com/shorts/{v}"}
            attempt("youtube", yt_pub)
            vid = pub["youtube"].get("id")
        if platforms.get("telegram") and platforms.get("telegram_videos"):   # по умолчанию выключено
            cap = publishers.telegram_caption(title, lab, standings)
            attempt("telegram", lambda: publishers.publish_telegram(out, cap))
        if platforms.get("vk"):
            attempt("vk", lambda: publishers.publish_vk(out, title.replace(" #shorts", ""), desc))
    yt_url = pub.get("youtube", {}).get("url") if pub.get("youtube", {}).get("ok") else None
    nplan = state["league"]["plan"].get(str(state["league"]["episode"]))
    if nplan is not None and vid and not state["league"].get("champion"):
        nplan["announced"] = vid                  # под этим роликом ждём ответы «кто победит в следующем»
    if season_res is not None and yt_url:
        season_res["final_video"] = vid
    tg_posts = []
    if announce:                                   # итоги прошлого сезона, затем анонс — со ссылками
        links = {"premiere": yt_url, "channel": channel_link(state, cfg, yt)}
        tg_posts += post_results(state, names, roster, platforms, dry, links)
        tg_posts += announce_season(state, lg, names, platforms, dry, links)
    rec = {"video_id": vid, "episode": lab["title_label"], "title": title, "params": params,
           "explored": explored, "result": result, "published": now().isoformat(), "file": str(out),
           "platforms": pub, "upload": upload, "v2": True, "format": spec["format"],
           "matchup": lab.get("matchup"), "guesses": {k: len(v) for k, v in guesses.items()}}
    if lab.get("theme"):
        rec["theme"] = lab["theme"]
    rec["kind"] = lab["kind"]                      # premiere / qualifier / final — для разборов
    if "jokes" in episode:
        rec["voice"] = {"plan": jokes.describe(voice), "ids": jokes.used_ids(voice),
                        "stock": jokes.stock(state.get("jokes_used", []))}
    if tg_posts:
        rec["season_posts"] = tg_posts
    state["videos"].append(rec)
    return rec


def cmd_run(dry: bool, candidates: int) -> None:
    cfg = load_yaml("channel.yaml")
    chan = cfg["channel"]
    space = load_yaml("param_space.yaml")
    state = load_state()
    everyone = rosters.everyone()                  # все персонажи, включая ушедших
    roster = rosters.for_state(state)              # состав идущего (или следующего) сезона
    rng = random.Random()
    yt = None
    if not dry:
        from .youtube_client import YouTube
        yt = YouTube()
    try:
        new_comments = collect(state, yt, dry, rng, roster)
        learn(state, space, cfg, roster, new_comments)
    except Exception as e:                    # аналитика не должна блокировать выпуск ролика
        print("сбор/обучение:", e)
        if not dry:
            publishers.notify_admin(f"⚠️ Лига Банки: сбор метрик упал, ролик всё равно выходит.\n{e}")
    if yt:                                    # до ролика: число подписчиков нужно для «1000 → новый режим»
        try:
            state.setdefault("subscribers", []).append({"at": now().isoformat(), "n": yt.channel_subscribers()})
        except Exception as e:
            print("subscribers:", e)
    save_state(state)
    rec = produce(state, space, cfg, chan, everyone, yt, dry, rng, candidates)
    goal_msg = check_goal(state, cfg)
    save_state(state)
    print(json.dumps(rec, ensure_ascii=False, indent=2, default=str))
    if not dry:
        publishers.notify_admin(run_summary(state, rec))
        if goal_msg:
            publishers.notify_admin(goal_msg)
        if not any(p.get("ok") for p in rec["platforms"].values()):
            raise SystemExit("ни одна площадка не приняла ролик")


def check_goal(state: dict, cfg: dict) -> str | None:
    """Один раз, когда подписчиков стало ≥ цели: замок в роликах уже открылся, пора включать новый режим."""
    target = int(cfg.get("subscriber_goal") or cta.SUBS_GOAL)
    n = last_subscribers(state)
    if n is None or n < target or state.get("subs_goal_reached"):
        return None
    state["subs_goal_reached"] = {"at": now().isoformat(), "n": n, "goal": target}
    return (f"🎉 Лига Банки: {n} подписчиков на YouTube — цель {target} взята! В роликах замок уже открыт: "
            "«НОВЫЙ РЕЖИМ — СКОРО». Пора включать новый режим — напиши Claude, каким он будет.")


def run_summary(state: dict, rec: dict) -> str:
    lines = [f"{themes.get(rec.get('theme'))['post']['emoji']} {rec['episode']}: {rec['title']}"]
    for name, p in rec["platforms"].items():
        lines.append(f"{'✅' if p.get('ok') else '❌'} {name}: {p.get('url') or p.get('error') or 'ok'}")
    if rec.get("season_posts"):
        lines.append("📣 Telegram: " + ", ".join(rec["season_posts"]))
    elif rec.get("kind") == "final":
        lines.append("📣 Telegram: итоги сезона выйдут следующим выпуском, перед анонсом")
    r = rec["result"]
    lines.append(f"{rec.get('matchup') or r.get('format', '')}: проходит {r['winner']}, слопал {r['champ_kills']}, "
                 f"{r['duration']:.0f} с" + (f", угадали {len(r['guessed'])}" if r.get("guessed") else ""))
    if rec.get("voice"):
        v, left = rec["voice"], rec["voice"]["stock"]
        if not v["ids"]:
            lines.append("🎙 Озвучки нет: всё прозвучало или ещё не озвучено (workflow jokes-voice)")
        else:
            lines.append(f"🎙 {v['plan']} · контента в запасе {left}"
                         + (" — пора дописать config/jokes.yaml" if left < jokes.LOW_STOCK else ""))
    subs = state.get("subscribers", [])
    if subs:
        g = cta.goal(subs[-1]["n"])
        lines.append(f"Подписчиков YouTube: {subs[-1]['n']}"
                     + ("" if g["reached"] else f" (до {g['target']} — {g['left']})"))
    if state.get("insights"):
        lines.append("Claude: " + str(state["insights"][-1].get("notes", ""))[:600])
    return "\n".join(lines)


def cmd_check() -> None:
    """Проверка доступов перед запуском: YouTube, Claude, Telegram, VK."""
    import os
    ok = True
    try:
        from .youtube_client import YouTube
        n = YouTube().channel_subscribers()
        print(f"youtube: ok, подписчиков {n}")
    except Exception as e:
        ok = False
        print(f"youtube: ОШИБКА {e}")
    print("claude:", "ok" if os.environ.get("ANTHROPIC_API_KEY") else "нет ключа (голоса по ключевым словам, без разборов)")
    for k, v in publishers.check().items():
        print(f"{k}: {v}")
        ok = ok and not v.startswith("ОШИБКА")
    publishers.notify_admin("✅ Лига Банки: проверка доступов пройдена" if ok else "❌ Лига Банки: проверка доступов — есть ошибки")
    if not ok:
        raise SystemExit(1)


def cmd_reupload() -> None:
    """Догрузить на YouTube последний ролик, который туда не попал (файл — из артефакта запуска)."""
    from pathlib import Path
    from .youtube_client import YouTube
    cfg = load_yaml("channel.yaml")
    chan = cfg["channel"]
    state = load_state()
    todo = [v for v in state["videos"] if not v.get("platforms", {}).get("youtube", {}).get("ok")
            and not str(v.get("video_id") or "").startswith("dry")]
    if not todo:
        print("все ролики уже на YouTube")
        return
    rec = todo[-1]
    path = Path(rec["file"])
    if not path.exists():
        cand = sorted(OUT_DIR.rglob(path.name))
        if not cand:
            raise SystemExit(f"нет файла {path.name}: артефакт запуска не скачан или удалён (хранится 7 дней)")
        path = cand[0]
    up = rec.get("upload") or {}
    desc = up.get("description") or metadata.fallback_description(rec["episode"], chan["hashtags"])
    tags = up.get("tags") or metadata.tags([])
    yt = YouTube()
    v = yt.upload(str(path), rec["title"], desc, tags, chan["category_id"],
                  chan["made_for_kids"], chan["contains_synthetic_media"])
    try:
        yt.post_comment(v, up.get("comment") or
                        "Пиши имя паука, за которого болеешь, — голоса дают ему подкормку в следующем бою!")
    except Exception as e:
        print("comment:", e)
    rec["video_id"] = v
    rec["platforms"]["youtube"] = {"ok": True, "id": v, "url": f"https://youtube.com/shorts/{v}",
                                   "reuploaded": True}
    rec["published"] = now().isoformat()          # метрики отсчитываются от появления на YouTube
    save_state(state)
    msg = f"🔁 {rec['episode']}: догружен на YouTube https://youtube.com/shorts/{v}"
    print(msg)
    publishers.notify_admin(msg)


def cmd_theme(theme: str | None, season: int | None) -> None:
    """Показать или задать тему сезона. Без season — следующий сезон (текущий уже зафиксирован)."""
    state = load_state()
    sched = themes.schedule()
    lg = state.get("league") or {}
    nxt = themes.next_season_number(state)
    if theme is None:
        cur = themes.get(lg.get("theme"))["name"] or "обычное оформление"
        if lg:
            print(f"Сейчас: сезон {lg['season']} ({cur}), этап {min(lg['episode'], 5)} из 5"
                  + (", завершён" if lg.get("champion") else ""))
        print(f"Следующий сезон: {nxt}")
        planned = ", ".join(f"сезон {n} — {themes.get(t)['name']}" for n, t in sorted(sched.items()))
        print("Запланировано:", planned or "ничего (все сезоны в обычном оформлении)")
        print("Темы:", ", ".join(themes.THEMES))
        return
    n = season or nxt
    if lg and n <= lg["season"] and not lg.get("champion"):
        raise SystemExit(f"сезон {n} уже идёт или прошёл — тему можно задать с сезона {nxt}")
    if theme in ("off", "none", "-"):
        sched.pop(n, None)
        msg = f"сезон {n} — обычное оформление"
    else:
        if theme not in themes.THEMES:
            raise SystemExit(f"нет темы «{theme}», есть: {', '.join(themes.THEMES)}")
        sched[n] = theme
        msg = f"сезон {n} — {themes.get(theme)['name']}"
    themes.write_schedule(sched)
    print(msg)


def cmd_post(folder: str, dry: bool) -> None:
    """Разовый пост в Telegram-канал (анонсы, обновления): posts/<папка>/telegram.txt + image.png.
    Из Telegram пост, как и ролики, забирает в Дзен @zen_sync_bot. Запуск — workflow «post»."""
    from pathlib import Path
    d = Path(folder)
    text = (d / "telegram.txt").read_text(encoding="utf-8").strip()
    img = next((d / n for n in ("image.png", "image.jpg") if (d / n).exists()), None)
    if len(text) > 1024 and img:
        raise SystemExit(f"подпись к картинке длиннее 1024 знаков ({len(text)}) — сократи текст")
    print(f"пост {d.name}: {len(text)} знаков, картинка: {img.name if img else 'нет'}")
    if dry:
        print(text)
        return
    res = publishers.publish_photo(img, text) if img else publishers.publish_text(text)
    print("опубликовано:", res)
    publishers.notify_admin(f"📣 Лига Банки: пост «{d.name}» опубликован в Telegram")


def cmd_report() -> None:
    state = load_state()
    names = {s["id"]: s["name"] for s in rosters.everyone()}
    if state.get("league"):
        print("\n".join(tournament.standings_lines(state, names)))
    career = state.get("career", {})
    if career:
        top = sorted(career.items(), key=lambda x: (-x[1]["titles"], -x[1]["wins"], -x[1]["kills"]))[:8]
        print("\nКарьеры:")
        for sid, c in top:
            print(f"  {names[sid]}: титулов {c['titles']}, побед {c['wins']}, слопал {c['kills']}, боёв {c['fights']}")
    print("\nОценки параметров:", json.dumps(bandit.summary(state["bandit"], load_yaml("param_space.yaml")),
                                           ensure_ascii=False, indent=1))
    if state["insights"]:
        print("\nПоследний разбор Claude:", json.dumps(state["insights"][-1], ensure_ascii=False, indent=1))
    if state.get("subscribers"):
        print("\nПодписчики:", state["subscribers"][-1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report", "check", "reupload", "theme", "post", "roster"])
    p.add_argument("arg", nargs="?", help="для theme: id темы или off; для post: папка поста")
    p.add_argument("--season", type=int, help="для theme: номер сезона (по умолчанию следующий)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--candidates", type=int, default=8, help="сколько вариантов боя перебирает режиссёр")
    args = p.parse_args()
    if args.command == "run":
        cmd_run(args.dry_run, args.candidates)
    elif args.command == "check":
        cmd_check()
    elif args.command == "reupload":
        cmd_reupload()
    elif args.command == "theme":
        cmd_theme(args.arg, args.season)
    elif args.command == "roster":
        print(rosters.report(load_state()))
        errs = rosters.validate()
        print("\nКонфиг ротаций: " + ("ок" if not errs else "ОШИБКИ:\n  " + "\n  ".join(errs)))
        if errs:
            raise SystemExit(1)
    elif args.command == "post":
        if not args.arg:
            p.error("post: укажи папку поста, например posts/2026-10-16-bez-spoilerov")
        cmd_post(args.arg, args.dry_run)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
