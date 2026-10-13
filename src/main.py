"""Один запуск конвейера: собрать метрики → обучиться → сгенерировать бой → загрузить.

    python -m src.main run              # боевой режим (нужны секреты YouTube и Claude)
    python -m src.main run --dry-run    # без YouTube: метрики подделываются, ролик кладётся в out/
    python -m src.main report           # сезон, карьеры, оценки параметров, выводы Claude
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random

from . import analyst, bandit, metadata, tournament
from .state import CACHE_DIR, OUT_DIR, load_state, load_yaml, save_state


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def age_h(v: dict) -> float:
    return (now() - dt.datetime.fromisoformat(v["published"])).total_seconds() / 3600


# ---------- 1. сбор метрик ----------
def collect(state: dict, yt, dry: bool, rng: random.Random, roster: list[dict]) -> list[str]:
    fresh = [v for v in state["videos"] if not v.get("final")]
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
                m.update(yt.analytics(v["video_id"], v["published"]))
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
        if age_h(v) >= 72:
            v["final"] = True
    return new_comments


# ---------- 2. обучение ----------
def learn(state: dict, space: dict, cfg: dict, roster: list[dict], new_comments: list[str]) -> None:
    done = [v for v in state["videos"] if v.get("reward") is not None]
    for v in state["videos"]:
        if v.get("reward") is None and age_h(v) >= 24 and v.get("metrics"):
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
        res = analyst.analyze(state["videos"], bandit.summary(state["bandit"]), comments, space,
                              cfg["claude_model"])
        if res:
            bandit.apply_bias(state["bandit"], space, res.get("param_bias"))
            state["insights"].append({"at": now().isoformat(), **res})
            state["insights"] = state["insights"][-30:]


# ---------- 3–4. генерация и загрузка ----------
def produce(state: dict, space: dict, cfg: dict, chan: dict, roster: list[dict], yt, dry: bool,
            rng: random.Random, candidates: int) -> dict:
    from .short_gen import generate                    # тяжёлый импорт (matplotlib) — только тут
    names = {s["id"]: s["name"] for s in roster}
    lg = tournament.ensure_league(state, roster, rng)
    final = tournament.is_final(lg)
    lab = tournament.labels(lg, names)
    slots = tournament.episode_slots(lg, state, roster, rng)
    params, explored = bandit.choose(state["bandit"], space, cfg["exploration_rate"], rng)
    episode = {"seed": rng.randrange(10 ** 6), "slots": slots, "params": params, **lab}
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"s{lg['season']}e{lg['episode']}.mp4"
    result = generate(episode, out, CACHE_DIR, candidates=candidates)
    tournament.record_episode(state, slots, result)
    standings = tournament.standings_lines(state, names)
    by_id = {s["id"]: s for s in roster}
    title = metadata.title(params["title_style"], lab, result, by_id, final)
    desc = metadata.description(lab, result, slots, standings, chan["hashtags"])
    if dry:
        vid = f"dry-s{lg['season']}e{lg['episode'] - 1}"
    else:
        vid = yt.upload(str(out), title, desc, metadata.tags(slots), chan["category_id"],
                        chan["made_for_kids"], chan["contains_synthetic_media"])
        try:
            yt.post_comment(vid, metadata.first_comment(lab, final))
        except Exception as e:
            print("comment:", e)
    rec = {"video_id": vid, "episode": lab["title_label"], "title": title, "params": params,
           "explored": explored, "result": result, "published": now().isoformat(), "file": str(out)}
    state["videos"].append(rec)
    return rec


def cmd_run(dry: bool, candidates: int) -> None:
    cfg = load_yaml("channel.yaml")
    chan = cfg["channel"]
    space = load_yaml("param_space.yaml")
    roster = load_yaml("roster.yaml")["spiders"]
    state = load_state()
    rng = random.Random()
    yt = None
    if not dry:
        from .youtube_client import YouTube
        yt = YouTube()
    new_comments = collect(state, yt, dry, rng, roster)
    learn(state, space, cfg, roster, new_comments)
    save_state(state)                         # метрики сохраняем даже если рендер упадёт
    rec = produce(state, space, cfg, chan, roster, yt, dry, rng, candidates)
    if yt:
        state.setdefault("subscribers", []).append({"at": now().isoformat(), "n": yt.channel_subscribers()})
    save_state(state)
    print(json.dumps(rec, ensure_ascii=False, indent=2))


def cmd_report() -> None:
    state = load_state()
    roster = load_yaml("roster.yaml")["spiders"]
    names = {s["id"]: s["name"] for s in roster}
    if state.get("league"):
        print("\n".join(tournament.standings_lines(state, names)))
    career = state.get("career", {})
    if career:
        top = sorted(career.items(), key=lambda x: (-x[1]["titles"], -x[1]["wins"], -x[1]["kills"]))[:8]
        print("\nКарьеры:")
        for sid, c in top:
            print(f"  {names[sid]}: титулов {c['titles']}, побед {c['wins']}, съел {c['kills']}, боёв {c['fights']}")
    print("\nОценки параметров:", json.dumps(bandit.summary(state["bandit"]), ensure_ascii=False, indent=1))
    if state["insights"]:
        print("\nПоследний разбор Claude:", json.dumps(state["insights"][-1], ensure_ascii=False, indent=1))
    if state.get("subscribers"):
        print("\nПодписчики:", state["subscribers"][-1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--candidates", type=int, default=8, help="сколько вариантов боя перебирает режиссёр")
    args = p.parse_args()
    cmd_run(args.dry_run, args.candidates) if args.command == "run" else cmd_report()


if __name__ == "__main__":
    main()
