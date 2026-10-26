"""Быстрые тесты: лига, оптимизатор, голоса, метаданные, генератор (без рендера видео)."""
import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

import pytest
import yaml

from src import bandit, metadata, tournament
from src.analyst import keyword_votes
from src.brand import FINISHERS, LOCATIONS, STAGE_LOCATIONS

ROOT = Path(__file__).resolve().parent.parent
ALL = yaml.safe_load((ROOT / "config/roster.yaml").read_text(encoding="utf-8"))["spiders"]   # и ушедшие
ROSTER = __import__("src.roster", fromlist=["active"]).active()          # состав лиги после всех ротаций
SPACE = yaml.safe_load((ROOT / "config/param_space.yaml").read_text(encoding="utf-8"))
BY_ID = {s["id"]: s for s in ROSTER}
NAMES = {s["id"]: s["name"] for s in ROSTER}


def test_roster_valid():
    ids = [s["id"] for s in ALL]
    assert len(ids) == len(set(ids)) >= 48 and len(ROSTER) == 48
    for s in ALL:
        assert s["g"] in ("m", "f")
        assert s["finisher"] in FINISHERS
        assert s["pattern"] in ("none", "stripes", "dots", "cross", "hourglass", "zigzag")
        assert s["gear"] in ("none", "glasses", "cap", "tophat", "headband", "bow", "chain",
                             "headphones", "mustache", "mohawk")
        assert s["tag"] and s["acc"]


def run_league(episodes, seed=1):
    rng = random.Random(seed)
    state = {}
    seen = []
    for _ in range(episodes):
        lg = tournament.ensure_league(state, ROSTER, rng)
        tournament.add_votes(state, {rng.choice(ROSTER)["id"]: rng.randint(1, 5)})
        lab = tournament.labels(lg, NAMES)
        slots = tournament.episode_slots(lg, state, ROSTER, rng)
        ids = [s["id"] for s in slots]
        assert len(ids) == 12 and len(set(ids)) == 12
        assert lab["location"] in LOCATIONS
        w = rng.choice(ids)
        res = {"winner": w, "kills": {w: 3}, "eliminated": [i for i in ids if i != w]}
        seen.append((lab["title_label"], tournament.is_final(lg), sum(s["wildcard"] for s in slots)))
        tournament.record_episode(state, slots, res)
    return state, seen


def test_season_structure():
    state, seen = run_league(11)
    finals = [s for s in seen if s[1]]
    assert len(finals) == 2 and all(f[2] == 8 for f in finals)       # 8 wildcard в каждом финале
    assert len(state["champions"]) == 2
    assert state["league"]["season"] == 3


def test_champion_gets_crown():
    state, _ = run_league(6)
    champ = state["champions"][0]["champion"]
    lg = state["league"]
    rng = random.Random(0)
    rest = [s for s in lg["pool"] if s != champ]
    k = (lg["episode"] - 1) * 12                      # ставим чемпиона в текущий отбор
    lg["pool"] = rest[:k] + [champ] + rest[k:]
    slots = tournament.episode_slots(lg, state, ROSTER, rng)
    assert any(s["crowned"] for s in slots if s["id"] == champ)


def test_stage_locations():
    assert len(STAGE_LOCATIONS) == 5 and STAGE_LOCATIONS[-1] == "arena"


def test_bandit_learns():
    rng = random.Random(0)
    b = {}
    for _ in range(300):
        p, _ = bandit.choose(b, SPACE, 0.2, rng)
        bandit.update(b, SPACE, p, 0.9 if p["hook"] == "hungry" else 0.2)
    s = bandit.summary(b)["hook"]
    assert s["hungry"] == max(s.values())


def test_votes_ignore_common_words():
    v = keyword_votes(["болею за Нейронку", "какой кринж", "лайк за видео", "за кринжа!", "Пункт Выдачи топ",
                       "Малыш и Кэшбэк"], ROSTER)
    assert v == {"neuronka": 1, "cringe": 1, "pvz": 1, "cashback": 1}


@pytest.mark.parametrize("style", ["story", "question", "stakes"])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("reason", ["big", "small", "fan", "wild", "crown", "any", None])
def test_metadata_limits(style, final, reason):
    lab = {"title_label": "Финал сезона 1" if final else "Сезон 1 · отбор #2", "location": "aquarium",
           "next_label": "Дальше — отбор #3"}
    spot = {"id": "pvz", "reason": reason} if reason else None
    t = metadata.title(style, lab, spot, BY_ID, final)
    assert len(t) <= 100 and t.endswith("#shorts")
    slots = [dict(s) for s in ROSTER[:12]]
    d = metadata.description(lab, slots, ["Сезон 1"] * 3, ["#shorts"])
    assert len(d) <= 5000
    for bad in ("кровь", "труп", "убил", "смерть", "чемпион лиги банки!", "слопал", "вырос"):
        assert bad not in t.lower()
    for bad in ("кровь", "труп", "убил", "смерть"):
        assert bad not in d.lower()


def test_standings_for_description_are_pre_fight():
    """Описание и пост в Telegram берут таблицу до боя — победителя отбора там ещё нет."""
    state = {}
    lg = tournament.ensure_league(state, ROSTER, random.Random(1))
    slots = tournament.episode_slots(lg, state, ROSTER, random.Random(2))
    before = tournament.standings_lines(state, NAMES)
    w = slots[0]["id"]
    tournament.record_episode(state, slots, {"winner": w, "kills": {w: 3},
                                             "eliminated": [s["id"] for s in slots if s["id"] != w]})
    assert NAMES[w] not in "\n".join(before)
    assert NAMES[w] in "\n".join(tournament.standings_lines(state, NAMES))


def test_timeline_has_no_spoilers():
    """До финального вылета ролик не выделяет победителя ничем: интро, подписи, лента, VS."""
    from src import short_gen as g
    for k, stage in enumerate((1, 2, 3, 5)):              # премьера, отборы, финал сезона
        ep = g.demo_episode(seed=10 + k, stage=stage, theme="halloween" if k == 1 else None)
        g.EP = ep
        res = None
        for d in range(12):
            res = g.simulate(ep["seed"] * 31 + d)
            if res:
                break
        S, kills, size0, strikes = res
        D = g.build_timeline(S, kills, size0, strikes, cap_seed=k)
        # паук из интро выбирается до боя — по правилу, которое не знает победителя
        reason = g.spotlight_reason(ep["slots"], ep["seed"])
        assert D["spot"] == g.spotlight_index(ep["slots"], size0, reason, ep["seed"])
        end = D["final_t"] * g.FPS
        champ = D["names"][D["champ"]].upper()
        for c in D["caps"]:
            if c["f"] < end:
                assert c["color"] != g.GOLD
        assert all(not f[2] for f in D["feed"])                 # лента без подсветки
        assert D["crown_drop"] is None or D["crown_drop"] >= end   # корона чемпиону — только после вылета
        assert all(f[0] >= end for f in D["fireworks"])          # салют — только на церемонии
        assert set(D["vs_pair"]) == {D["champ"], D["boss"]}
        early = [c for c in D["caps"] if c["f"] < end and champ in c["text"]]
        if D["spot"] != D["champ"]:                              # имя победителя — только по общим правилам
            assert all(("В УДАРЕ" in c["text"] or "НЕ ОТСТАЁТ" in c["text"]) for c in early)


def test_target_rank_uniform():
    """Размер победителя на старте не должен подсказывать исход: цель режиссёра равновероятна."""
    from src import short_gen as g
    counts = [0] * g.N
    for s in range(2400):
        counts[g.target_rank(s)] += 1
    assert min(counts) > 140 and max(counts) < 260


def test_generator_preview(tmp_path):
    """Режиссёр + один кадр превью: проверка, что генератор и все модули стыкуются."""
    from src import short_gen
    ep = short_gen.demo_episode(seed=3, stage=5)
    res = short_gen.generate(ep, tmp_path / "t.mp4", tmp_path / "cache", candidates=1, preview=True,
                             frames=[0, 200], log=lambda *a: None)
    assert res["winner"] in BY_ID
    assert 30 < res["duration"] < 80
    assert list((tmp_path / "t_build").glob("prev_*.png"))


def test_slot_guard():
    import datetime as dt
    import importlib.util
    spec = importlib.util.spec_from_file_location("slot_guard", "scripts/slot_guard.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    utc = dt.timezone.utc
    t = lambda h, m: dt.datetime(2026, 10, 14, h, m, tzinfo=utc)       # UTC; МСК = +3
    empty = {"videos": []}
    assert g.decide(empty, t(5, 50), "schedule")[0]                      # 08:50 МСК — выпуск
    assert g.decide(empty, t(10, 38), "schedule")[0]                     # 13:38 МСК — опоздавший cron, ещё утро
    assert not g.decide(empty, t(12, 58), "schedule")[0]                 # 15:58 МСК — вне окна
    assert not g.decide(empty, t(5, 30), "schedule")[0]                  # 08:30 МСК — рано
    assert g.decide(empty, t(20, 50), "schedule")[0]                     # 23:50 МСК — опоздавший вечерний
    assert g.decide(empty, t(21, 50), "schedule")[0]                     # 00:50 МСК — вечернее окно со вчера
    assert not g.decide(empty, t(22, 10), "schedule")[0]                 # 01:10 МСК — вне окна
    assert g.decide(empty, t(22, 10), "workflow_dispatch")[0]            # ручной — всегда
    done = {"videos": [{"published": t(5, 55).isoformat(), "video_id": "x"}]}
    assert not g.decide(done, t(6, 20), "schedule")[0]                   # окно уже закрыто роликом
    assert g.decide(done, t(15, 50), "schedule")[0]                      # вечер — новый ролик
    late = {"videos": [{"published": t(12, 0).isoformat(), "video_id": "x"}]}
    assert not g.decide(late, t(15, 50), "schedule")[0]                  # меньше 4 ч после прошлого
    assert g.decide(late, t(16, 5), "schedule")[0]                       # а через 4 ч — можно
    night = {"videos": [{"published": t(21, 30).isoformat(), "video_id": "x"}]}
    assert not g.decide(night, t(21, 50), "schedule")[0]                 # после полуночи окно уже закрыто
    dry = {"videos": [{"published": t(5, 55).isoformat(), "video_id": "dry-s1e1"}]}
    assert g.decide(dry, t(6, 20), "schedule")[0]                        # пробные не считаются


def test_fallback_description():
    from src import metadata
    d = metadata.fallback_description("Сезон 1 · отбор #3", ["#shorts", "#лигабанки"])
    assert "отбор #3" in d and "Победитель" not in d and len(d) < 5000


def test_season_posts(tmp_path):
    import random
    from src import season_posts
    roster = yaml.safe_load(open("config/roster.yaml"))["spiders"]
    names = {s["id"]: s["name"] for s in roster}
    state = {"champions": [{"season": 1, "champion": "sozvon"}], "career": {"sozvon": {"titles": 2}}}
    lg = tournament.new_season(2, roster, random.Random(1))
    assert season_posts.needed(lg)
    start, cast = season_posts.texts(lg, state, names)
    assert "СЕЗОН 2" in start and "2-кратный чемпион — Созвон" in start and len(start) <= 1024
    assert all(names[s] in cast for s in lg["pool"]) and "Отбор #4" in cast
    a, c = season_posts.render(lg, state, tmp_path)
    assert a.exists() and c.exists()
    lg["announced"] = True
    assert not season_posts.needed(lg)


# ------------------------------------------------------------------ тематические сезоны
def test_themes_complete():
    """Каждая тема описывает все локации, приёмы, хуки бандита и даёт костюм каждому пауку."""
    from src import themes
    for tid in themes.THEMES:
        th = themes.get(tid)
        assert set(th["locations"]) == set(LOCATIONS)
        assert all(th["locations"][l]["name"] != LOCATIONS[l]["name"] for l in LOCATIONS)
        assert set(th["finishers"]) == set(FINISHERS)
        assert set(SPACE["hook"]) <= set(th["text"]["hooks"])
        assert set(SPACE["jingle_timbre"]) <= set(th["music"]["timbres"]) or not th["music"]["timbres"]
        kinds = th["costume_kinds"]
        assert kinds and set(kinds) <= set(themes.COSTUMES)
        cost = themes.costume_map(tid, ROSTER)
        assert set(cost) == set(BY_ID) and set(cost.values()) <= set(kinds)
        fair = -(-len(ROSTER) // len(kinds)) + 2
        assert max(list(cost.values()).count(k) for k in kinds) <= fair               # поровну, без перекоса
        assert all(sid in {s["id"] for s in ALL} for sid in th["costumes"]) and set(th["costumes"].values()) <= set(kinds)
        for key in ("title", "bg", "rays", "dots", "lid", "pill", "sub_color", "sub", "burst", "decor"):
            assert key in th["post"]["poster"], key
        assert all(l in ("cobwebs", "bats", "pixels", "filmstrip", "spotlights", "petals", "icon")
                   for l in th["post"]["poster"]["decor"])
    assert themes.costume_map(None, ROSTER) == {}
    assert themes.get("нет-такой") is themes.DEFAULT                                 # не срывать выпуск
    assert all(t in themes.THEMES for t in themes.schedule().values())              # config/events.yaml валиден


def test_all_costumes_drawable():
    """Каждый костюм из реестра рисуется (у новой темы не должно быть костюма без ветки в look.costume)."""
    import numpy as np
    from src import look, themes
    d, n = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for kind in themes.COSTUMES:
        arts = look.costume(kind, "x", np.zeros(2), 0.03, -d * 0.04, 0.045, d, n, 0.0, 1.0, 300.0, 0.5)
        assert arts, kind
    for tid in themes.THEMES:
        icon = themes.get(tid)["icon"]
        assert icon is None or icon in look.ICONS


def test_theme_schedule_roundtrip(tmp_path):
    from src import themes
    path = tmp_path / "events.yaml"
    themes.write_schedule({7: "halloween", 3: "halloween"}, path)
    assert themes.schedule(path) == {3: "halloween", 7: "halloween"}
    themes.write_schedule({}, path)
    assert themes.schedule(path) == {}
    path.write_text("seasons:\n  5: lunar\n", encoding="utf-8")
    assert themes.schedule(path) == {}                                                # неизвестная тема — пропуск


def test_theme_lasts_one_season_and_rolls_back():
    """Тема включается на свой сезон, фиксируется при старте и сама откатывается."""
    rng = random.Random(3)
    state, sched, seen = {}, {2: "halloween"}, []
    for ep in range(15):
        lg = tournament.ensure_league(state, ROSTER, rng, sched)
        if lg["season"] == 2 and lg["episode"] == 3:
            sched = {}                            # правка посреди сезона не перекрашивает идущий сезон
        lab = tournament.labels(lg, NAMES)
        slots = tournament.episode_slots(lg, state, ROSTER, rng)
        seen.append((lg["season"], lab["theme"], lab["intro_sub"], {s["costume"] for s in slots}))
        w = slots[0]["id"]
        tournament.record_episode(state, slots, {"winner": w, "kills": {w: 2},
                                                 "eliminated": [s["id"] for s in slots if s["id"] != w]})
    by_season = {}
    for season, theme, sub, cost in seen:
        by_season.setdefault(season, []).append((theme, sub, cost))
    assert all(t is None and c == {None} for t, _, c in by_season[1])
    assert all(t == "halloween" and None not in c for t, _, c in by_season[2])
    assert by_season[2][0][1].startswith("тыквенная банка")
    assert all(t is None and c == {None} for t, _, c in by_season[3])                # откат
    assert state["season_themes"] == {"1": None, "2": "halloween", "3": None}


def test_theme_metadata():
    lab = {"title_label": "Сезон 3 · отбор #1", "location": "pickles", "next_label": "Дальше — отбор #2",
           "theme": "halloween"}
    slots = [dict(s) for s in ROSTER[:12]]
    for style in ("story", "question", "stakes"):
        t = metadata.title(style, lab, {"id": "pvz", "reason": "big"}, BY_ID, False)
        assert t.startswith("🎃") and len(t) <= 100 and t.endswith("#shorts")
    d = metadata.description(lab, slots, ["Сезон 3"], ["#shorts"])
    assert "тыквенная банка" in d and "#хэллоуин" in d and "Хэллоуинский сезон" in d
    assert "хэллоуин" in metadata.tags(slots, "halloween")
    assert metadata.first_comment(lab, False).startswith("🎃")
    plain = dict(lab, theme=None)
    assert not metadata.title("question", plain, None, BY_ID, False).startswith("🎃")
    assert "#хэллоуин" not in metadata.description(plain, slots, [], ["#shorts"])


def test_theme_season_posts(tmp_path):
    from src import season_posts
    state = {"champions": [{"season": 2, "champion": "sozvon"}], "career": {"sozvon": {"titles": 1}},
             "season_themes": {"2": None}}
    lg = tournament.new_season(3, ROSTER, random.Random(1), "halloween")
    start, cast = season_posts.texts(lg, state, NAMES, ROSTER)
    assert "ХЭЛЛОУИНСКИЙ СЕЗОН 3" in start and "тыквенная банка" in start and len(start) <= 1024
    assert "Тарол" not in cast or "Таролог (колдун)" in cast
    assert "Нейронка (привидение)" in cast and "Комиссия (вампирша)" in cast
    a, c = season_posts.render(lg, state, tmp_path)
    assert a.exists() and c.exists()
    # первый обычный сезон после Хэллоуина прощается с темой
    state["season_themes"]["3"] = "halloween"
    lg4 = tournament.new_season(4, ROSTER, random.Random(2))
    start4, cast4 = season_posts.texts(lg4, state, NAMES, ROSTER)
    assert "Хэллоуин позади" in start4 and "🎃" not in cast4 and "(" not in cast4


def test_theme_generator_preview(tmp_path):
    from src import short_gen
    ep = short_gen.demo_episode(seed=5, stage=3, theme="halloween")
    assert all(s["costume"] for s in ep["slots"]) and ep["intro_sub"].startswith("ведьмин котёл")
    res = short_gen.generate(ep, tmp_path / "t.mp4", tmp_path / "cache", candidates=1, preview=True,
                             frames=[0, 200], log=lambda *a: None)
    assert set(res["finishers"]) <= {f[0] for f in short_gen.themes.get("halloween")["finishers"].values()}
    assert (tmp_path / "cache" / "loc_halloween_pot.npz").exists()


def test_theme_audio(tmp_path):
    """Хэллоуинская аранжировка собирается без ошибок и не тише обычной."""
    import numpy as np
    from scipy.io import wavfile
    from src import audio, short_gen as g
    ep = g.demo_episode(seed=2, stage=1, theme="halloween")
    g.EP = ep
    res = None
    for d in range(12):
        res = g.simulate(31 + d)
        if res:
            break
    D = g.build_timeline(*res, cap_seed=1)
    assert D["theme"] == "halloween"
    audio.build_audio(D, str(tmp_path / "a.wav"), ep["params"])
    sr, x = wavfile.read(tmp_path / "a.wav")
    assert sr == audio.SR and x.shape[1] == 2 and np.abs(x).max() > 20000


# ------------------------------------------------------------------ премьера и финал сезона
def test_episode_kinds_over_season():
    """Первый отбор — премьера, пятый выпуск — финал; в премьеру передаётся чемпион прошлого сезона."""
    rng = random.Random(5)
    state, kinds = {}, []
    for ep in range(11):
        lg = tournament.ensure_league(state, ROSTER, rng)
        lab = tournament.labels(lg, NAMES, prev_champ="Капча" if lg["episode"] == 1 else None)
        kinds.append((lab["season"], lab["kind"], lab.get("prev_champ")))
        slots = tournament.episode_slots(lg, state, ROSTER, rng)
        w = slots[0]["id"]
        tournament.record_episode(state, slots, {"winner": w, "kills": {w: 1},
                                                 "eliminated": [s["id"] for s in slots if s["id"] != w]})
    assert [k for _, k, _ in kinds] == ["premiere", "qualifier", "qualifier", "qualifier", "final"] * 2 + ["premiere"]
    assert kinds[5] == (2, "premiere", "Капча") and kinds[4][0] == 1
    assert tournament.labels({"season": 3, "episode": 5, "qualified": [], "theme": None}, NAMES)["champ_sub"] \
        == "ЧЕМПИОН СЕЗОНА 3"


@pytest.mark.parametrize("theme", [None, "halloween"])
def test_event_titles(theme):
    """Финал и премьера узнаются по заголовку с первого слова; обычные отборы — без пометки."""
    spot = {"id": "pvz", "reason": "big"}
    base = {"location": "pickles", "next_label": "Дальше — отбор #2", "theme": theme, "season": 7}
    prem = dict(base, kind="premiere", title_label="Сезон 7 · отбор #1")
    fin = dict(base, kind="final", title_label="Финал сезона 7", location="arena")
    qual = dict(base, kind="qualifier", title_label="Сезон 7 · отбор #2", location="aquarium")
    for style in ("story", "question", "stakes"):
        tp = metadata.title(style, prem, spot, BY_ID, False)
        tf = metadata.title(style, fin, spot, BY_ID, True)
        tq = metadata.title(style, qual, spot, BY_ID, False)
        for t in (tp, tf, tq):
            assert len(t) <= 100 and t.endswith(" #shorts") and "…" not in t
        assert ("СЕЗОН 7 СТАРТУЕТ" in tp) and ("ФИНАЛ" in tf) and "🏆" in tf
        assert "СТАРТУЕТ" not in tq and "ФИНАЛ" not in tq
        if theme:
            assert tp.startswith("🎃") and tf.startswith("🎃")
    assert "финал" in metadata.tags([], theme, "final") and "новый сезон" in metadata.tags([], theme, "premiere")
    slots = [dict(s, wildcard=k >= 4) for k, s in enumerate(ROSTER[:12])]
    d = metadata.description(fin, slots, [], ["#пауки"])
    assert d.startswith("🏆 ФИНАЛ СЕЗОНА 7") and "По голосам зрителей:" in d
    d = metadata.description(dict(prem, prev_champ="Капча"), slots, [], ["#пауки"])
    assert d.startswith("🆕 Сезон 7 стартует") and "Действующий чемпион — Капча" in d
    assert "Сезон 8" in metadata.first_comment(fin, True) and "стартовал" in metadata.first_comment(prem, False)


def test_event_title_trims_on_word():
    """Длинный заголовок режется по границе слова, а не посреди него («финалисто»)."""
    full = "12 пауков, банка из-под огурцов. Кто станет первым финалистом сезона?"
    for limit in range(20, len(full)):
        t = metadata._fit(full, limit)
        assert len(t) <= limit and t.endswith("…")
        core = t[:-1]
        assert full.startswith(core) and full[len(core)] in " .,:;—-"
    assert metadata._fit(full, 200) == full


def test_event_openers():
    """Премьера и финал начинаются с 2-секундной заставки; обычный отбор — сразу со сброса пауков."""
    from src import short_gen as g
    seen = {}
    for stage in (1, 2, 5):
        ep = g.demo_episode(seed=21, stage=stage)
        g.EP = ep
        res = None
        for d in range(12):
            res = g.simulate(21 * 31 + d)
            if res:
                break
        D = g.build_timeline(*res, cap_seed=2)
        seen[D["kind"]] = D
        drops = [f for f, n in D["counter"] if n == 1]
        assert drops and drops[0] / g.FPS >= D["pre_t"] + 0.3          # пауки падают после заставки
    assert seen["qualifier"]["opener"] is None and seen["qualifier"]["pre_t"] == 0
    for k in ("premiere", "final"):
        assert seen[k]["opener"] == (0, int(g.OPENER_T[k] * g.FPS))
    kinds = [e[1] for e in seen["premiere"]["ev"]]
    assert {"lid_slam", "lid_twist", "lid_pop"} <= set(kinds) and "jingle" not in kinds[:3]
    fin = seen["final"]
    assert any(c["text"] == g.themes.get(None)["text"]["crown_fight"] for c in fin["caps"]) or \
        not any(n == 2 for _, n in fin["counter"])
    assert fin["crown_drop"] is not None and len(fin["fireworks"]) >= 3 and len(fin["confetti"]) == 2
    assert {"drumroll", "fanfare", "crowd", "firework"} <= {e[1] for e in fin["ev"]}


@pytest.mark.parametrize("stage", [1, 5])
def test_event_frames_and_audio(stage, tmp_path):
    """Кадры заставки, плашки и церемонии рисуются; звук события собирается и не пустой."""
    import numpy as np
    from scipy.io import wavfile
    from src import audio, short_gen as g
    ep = g.demo_episode(seed=6, stage=stage)
    g.EP = ep
    _, _, S, _, _, D = g.direct(6, 1, log=lambda *a: None)
    picks = [3, 9, 30, 48, 58, D["opener"][1] + 20, int(D["final_t"] * g.FPS) + 40, D["total"] - 30]
    r = g.Renderer(S, D, tmp_path / "cache")
    for fi in picks:
        r.draw(min(fi, D["total"] - 1))
        r.fig.canvas.draw()
    g.plt.close(r.fig)
    audio.build_audio(D, str(tmp_path / "a.wav"), ep["params"])
    sr, x = wavfile.read(tmp_path / "a.wav")
    head = np.abs(x[: int(2.0 * sr)]).astype(float)
    assert head.max() > 12000                     # заставка звучит (крышка / фанфары), а не тишина


# ------------------------------------------------------------------ посты сезона в Telegram
def test_telegram_gets_only_season_posts(tmp_path):
    """Полтора сезона через produce: ролики уходят только на YouTube; в Telegram — итоги сезона
    (следующим выпуском после финала, со ссылкой на финал) и анонс нового сезона со ссылками."""
    from src import main, publishers, short_gen

    cfg = yaml.safe_load((ROOT / "config/channel.yaml").read_text(encoding="utf-8"))
    assert cfg["platforms"]["telegram"] and not cfg["platforms"].get("telegram_videos")
    sent, videos = [], []

    class FakeYT:
        n = 0

        def upload(self, *a, **k):
            FakeYT.n += 1
            return f"vid{FakeYT.n}"

        def post_comment(self, *a):
            pass

        def channel_url(self):
            return "https://www.youtube.com/@ligabanki"

    def fake_generate(episode, out, *a, **k):
        slots = episode["slots"]
        w = slots[0]["id"]
        return {"winner": w, "runner_up": slots[1]["id"], "kills": {w: 3, slots[1]["id"]: 1}, "champ_kills": 3,
                "growth": 1.6, "eliminated": [s["id"] for s in slots if s["id"] != w], "duration": 50.0,
                "spotlight": {"id": slots[2]["id"], "reason": "big"}}

    saved = (short_gen.generate, publishers.publish_photo, publishers.publish_telegram, main.OUT_DIR)
    short_gen.generate = fake_generate
    publishers.publish_photo = lambda img, txt: sent.append((Path(img).name, txt)) or {"message_id": 1}
    publishers.publish_telegram = lambda *a: videos.append(a) or {}
    main.OUT_DIR = tmp_path
    try:
        state = {"videos": [], "bandit": {}, "insights": [],
                 "champions": [{"season": 0, "champion": "pvz"}], "career": {"pvz": {"fights": 1, "wins": 1,
                                                                                     "kills": 3, "finals": 1, "titles": 1}}}
        rng = random.Random(9)
        log = []
        for ep in range(7):
            before = len(sent)
            rec = main.produce(state, SPACE, cfg, cfg["channel"], ROSTER, FakeYT(), False, rng, 1)
            log.append((rec["kind"], [n for n, _ in sent[before:]]))
    finally:
        short_gen.generate, publishers.publish_photo, publishers.publish_telegram, main.OUT_DIR = saved
    assert not videos and all("telegram" not in v["platforms"] for v in state["videos"])
    kinds = [k for k, _ in log]
    assert kinds == ["premiere", "qualifier", "qualifier", "qualifier", "final", "premiere", "qualifier"]
    assert log[0][1] == ["season1_start.png", "season1_cast.png"]                 # первый сезон — без итогов
    assert all(not names for k, names in log[1:5])                               # финал — без постов (спойлер)
    assert log[5][1] == ["season1_results.png", "season2_start.png", "season2_cast.png"]
    assert log[6][1] == []
    results = dict(sent)["season1_results.png"]
    champ = state["champions"][-1]["champion"]
    assert results.startswith("🏆 ИТОГИ СЕЗОНА 1") and NAMES[champ] in results
    assert "https://youtube.com/shorts/vid5" in results and "@ligabanki" in results    # ссылка на финал
    start = dict(sent)["season2_start.png"]
    assert "https://youtube.com/shorts/vid6" in start and "@ligabanki" in start      # первый бой нового сезона
    assert "на YouTube" in start and len(start) <= 1024
    assert state["season_results"]["1"]["posted"] and state["season_results"]["1"]["final_video"] == "vid5"
    prem = state["videos"][5]                                   # отчёт админу перечисляет посты сезона
    assert prem["season_posts"] == ["итоги сезона 1", "анонс сезона 2", "участники"]
    assert "📣 Telegram: итоги сезона 1, анонс сезона 2, участники" in main.run_summary(state, prem)
    assert "итоги сезона выйдут следующим выпуском" in main.run_summary(state, state["videos"][4])
    assert "📣" not in main.run_summary(state, state["videos"][6])


@pytest.mark.parametrize("theme", [None, "halloween", "pixel", "casting", "anime"])
def test_results_poster_and_text(theme, tmp_path):
    from src import season_posts
    res = {"season": 4, "theme": theme, "champion": "captcha", "runner_up": "zoomer", "champ_kills": 4,
           "growth": 1.83, "qualified": ["like", "bug", "skuf", "shlyopa"], "wildcards": [],
           "top_eaters": [["bug", 11], ["like", 4]], "fans": [["bot", 7]], "titles": 2,
           "final_video": "abc", "posted": False}
    txt = season_posts.results_text(res, NAMES, ROSTER, {"final": "https://youtube.com/shorts/abc",
                                                         "channel": "https://www.youtube.com/@x"})
    assert len(txt) <= 1024 and "Капча" in txt and "2-й титул" in txt and "shorts/abc" in txt
    assert ("Чемпионка" in txt) == (BY_ID["captcha"].get("g") == "f")
    img = season_posts.render_results(res, tmp_path)
    assert img.exists() and img.stat().st_size > 50_000


# ------------------------------------------------------------------ лексика «на грани»
def test_edgy_lexicon_peaks_only_late_and_never_in_metadata():
    """Мат со звёздочками — только в ролике, только после PEAK_MIN_T и в напряжённые моменты; финальный вылет —
    всегда пиковая реакция; одно матное слово — один раз за ролик; в названии/описании/комментарии — нет."""
    from src import lexicon, metadata, short_gen as g, themes
    for w in lexicon.PEAK_KILL + [x for v in lexicon.PEAK_TEXT.values() for x in v]:
        root = lexicon.peak_root(w)
        assert root and root[0] != "*" and root[-1] != "*"                       # звёздочки — в середине слова
    for tid in [None, *themes.THEMES]:
        th = themes.get(tid)
        assert set(lexicon.EDGE_HIT) <= set(th["hit_words"]) and th["peak_kill_words"]
        assert not any(lexicon.is_peak(w) for w in th["hit_words"] + th["kill_words"])   # обычные реакции — без мата
        assert not any(lexicon.is_peak(v) for v in th["text"]["hooks"].values())
    for seed in range(4):
        ep = g.demo_episode(seed=seed, stage=1 + seed, theme=[None, "casting", "pixel", "halloween"][seed])
        ep["params"] = {"hook": "bet", "comic": "rich", "outro_cta": "vote", "title_style": "story"}
        g.EP = ep
        res = None
        for d in range(12):
            res = g.simulate(seed * 41 + 3 + d)
            if res:
                break
        D = g.build_timeline(*res, cap_seed=seed)
        peaks = [(c["f"], c["text"]) for c in D["caps"] if lexicon.is_peak(c["text"])] + \
                [(c["f"], c["word"]) for c in D["comic"] if lexicon.is_peak(c["word"])]
        assert all(f / g.FPS >= lexicon.PEAK_MIN_T for f, _ in peaks)
        roots = [lexicon.peak_root(w) for _, w in peaks]
        assert len(roots) == len(set(roots))
        last = max(D["comic"], key=lambda c: c["f"])
        assert lexicon.is_peak(last["word"])                                         # финальный вылет
    # названия, описания, комментарии, посты и постеры строятся без словаря «на грани»
    for src in ("src/metadata.py", "src/season_posts.py", "scripts/make_brand.py"):
        code = (ROOT / src).read_text(encoding="utf-8")
        assert "lexicon" not in code and "peak_kill_words" not in code, src


# ------------------------------------------------------------------ ротация ростера
def test_roster_rotation():
    """Раз в 5 сезонов 3 паука уходят и 3 приходят: вступает на старте сезона, идущий сезон не трогает,
    действующий чемпион остаётся (вместо него уходит запасной), анонс называет новичков."""
    import random
    from src import roster as R, season_posts
    assert R.validate() == []                                                    # реальный config/roster.yaml
    assert [n for n in range(1, 22) if R.is_rotation_season(n)] == [6, 11, 16, 21]
    assert R.next_rotation(3) == 6 and R.next_rotation(6) == 6 and R.next_rotation(7) == 11
    orig = [dict(s) for s in ALL if not s.get("since")][:48]
    ids = [s["id"] for s in orig]
    new = [dict(orig[0], id=f"new{k}", name=f"Новичок{k}", acc=f"Новичка{k}", since=6) for k in range(3)]
    data = {"spiders": orig + new,
            "rotations": {6: {"out": ids[:3], "reserve": [ids[3], ids[4]], "in": [s["id"] for s in new]}}}
    assert R.validate(data) == []
    assert [s["id"] for s in R.active(5, None, data)] == ids
    a6 = {s["id"] for s in R.active(6, None, data)}
    assert len(a6) == 48 and {"new0", "new1", "new2"} <= a6 and not set(ids[:3]) & a6
    state = {"champions": [{"season": 5, "champion": ids[1]}]}                   # уходящий выиграл сезон 5
    a6c = {s["id"] for s in R.active(6, state, data)}
    assert len(a6c) == 48 and ids[1] in a6c and ids[3] not in a6c
    left, joined = R.changes(6, state, data)
    assert {s["id"] for s in left} == {ids[0], ids[2], ids[3]} and {s["id"] for s in joined} == {"new0", "new1", "new2"}
    # идущий сезон 5 не меняется, новый сезон 6 собирается из ротации
    lg5 = tournament.new_season(5, R.active(5, None, data), random.Random(1))
    st = {"league": lg5, "champions": []}
    assert {s["id"] for s in R.for_state(st, data)} == set(ids)
    lg5["champion"] = ids[7]
    st["champions"].append({"season": 5, "champion": ids[7]})
    lg6 = tournament.ensure_league(st, orig + new, random.Random(2), roster_for=lambda n: R.active(n, st, data))
    assert lg6["season"] == 6 and set(lg6["pool"]) == a6
    # ошибки конфигурации ловятся
    bad = {"spiders": data["spiders"], "rotations": {7: data["rotations"][6]}}
    assert any("ротация только" in e for e in R.validate(bad))
    bad = {"spiders": data["spiders"], "rotations": {6: dict(data["rotations"][6], reserve=[])}}
    assert any("reserve" in e for e in R.validate(bad))
    # анонс сезона с ротацией: новички и ушедшие
    names = {s["id"]: s["name"] for s in data["spiders"]}
    texts_mod = season_posts.rosters
    season_posts.rosters = type("R", (), {"changes": staticmethod(lambda n, s: R.changes(n, s, data)),
                                          "everyone": staticmethod(lambda: data["spiders"])})
    try:
        start, cast = season_posts.texts(lg6, st, names)
    finally:
        season_posts.rosters = texts_mod
    assert "Новички лиги: Новичок0" in start and "Покинули лигу" in start and "🆕 Новичок" in cast
    assert len(start) <= 1024


# ------------------------------------------------------------------ призыв: лайк = подкормка, подписка, 1000
def test_like_feed_bonus_goes_to_winner_next_fight():
    """Лайки ролика — подкормка его победителю в следующем бою: +0,5% за лайк, до +12%, один раз."""
    from src import cta
    state = {"videos": []}
    lg = tournament.ensure_league(state, ROSTER, random.Random(3))
    slots = tournament.episode_slots(lg, state, ROSTER, random.Random(4))
    assert all(s["like_bonus"] == 0.0 for s in slots)
    w = slots[0]["id"]
    tournament.record_episode(state, slots, {"winner": w, "kills": {w: 3},
                                             "eliminated": [s["id"] for s in slots if s["id"] != w]})
    tournament.feed_likes(state, w, "vid1")
    state["videos"].append({"video_id": "vid1", "metrics": {"likes": 9}})
    assert tournament.like_bonus(state, w) == 0.045
    state["videos"][-1]["metrics"]["likes"] = 500
    assert tournament.like_bonus(state, w) == cta.LIKE_BONUS_MAX
    while not tournament.is_final(lg):                       # три отбора — победитель #1 ждёт финала
        sl = tournament.episode_slots(lg, state, ROSTER, random.Random(lg["episode"]))
        assert w not in [s["id"] for s in sl]
        ww = sl[1]["id"]
        tournament.record_episode(state, sl, {"winner": ww, "kills": {},
                                              "eliminated": [s["id"] for s in sl if s["id"] != ww]})
    fin = tournament.episode_slots(lg, state, ROSTER, random.Random(9))
    assert next(s for s in fin if s["id"] == w)["like_bonus"] == cta.LIKE_BONUS_MAX
    tournament.record_episode(state, fin, {"winner": fin[0]["id"], "kills": {},
                                           "eliminated": [s["id"] for s in fin[1:]]})
    assert tournament.like_bonus(state, w) == 0.0              # подкормка израсходована
    assert tournament.like_bonus(state, "nobody") == 0.0


def test_cta_goal_lines():
    from src import cta
    assert cta.goal(None)["left"] is None and "секрет" in cta.goal_lines(cta.goal(None))[1]
    g = cta.goal(15)
    assert g["left"] == 985 and not g["bar"] and not g["reached"]
    assert cta.goal_lines(g) == ("1000 ПОДПИСЧИКОВ → НОВЫЙ РЕЖИМ ЛИГИ", "в первой тысяче осталось 985 мест")
    assert cta.goal_lines(cta.goal(999))[1].endswith("осталось 1 место")
    assert cta.goal(420)["bar"]
    assert cta.goal(1000)["reached"] and "СКОРО" in cta.goal_lines(cta.goal(1203))[0]
    assert cta.goal_text(cta.goal(1000)).startswith("🔓")
    assert cta.like_lines("final", "Капча", True, 7)[1] == "Капча начнёт сезон 8 сытой"
    assert cta.like_lines("qualifier", "Скуф", False, 7)[1] == "Скуф придёт в финал сытым"
    for v in cta.SUB_VARIANTS:
        for stage in range(1, 6):
            lines = cta.sub_lines(v, stage, 7)
            assert all(len(t) <= 24 for t, _ in lines.values())
    assert set(cta.SUB_VARIANTS) == set(SPACE["sub_cta"])


def test_cta_in_timeline_after_reveal():
    """Плашка лайка — только после финального вылета (имя чемпиона не спойлер), подписка — на сетке,
    видео длиннее ровно на сетку с призывом, а режиссёр не считает призыв длиной боя."""
    from src import short_gen as g
    for k, stage in enumerate((2, 5)):
        ep = g.demo_episode(seed=20 + k, stage=stage)
        ep["subs"] = 15
        g.EP = ep
        res = None
        for d in range(12):
            res = g.simulate(ep["seed"] * 31 + d)
            if res:
                break
        D = g.build_timeline(*res, cap_seed=k)
        end = D["final_t"] * g.FPS
        L, S = D["like_cta"], D["sub_cta"]
        assert end < L["f0"] < L["press"] < L["f1"] == D["bracket"][0]
        champ = D["names"][D["champ"]]
        assert L["lines"][1].startswith(champ)
        assert ("сезон" in L["lines"][1]) == (stage == 5)
        assert D["bracket"][0] < S["f0"] < S["press"] < D["total"] - 20
        assert D["goal"]["left"] == 985 and D["cta_t"] == g.CTA_EXT
        kinds = [e[1] for e in D["ev"]]
        assert "cta_like" in kinds and "cta_sub" in kinds


def test_cta_frames_and_audio(tmp_path):
    from src import short_gen as g
    from src.audio import build_audio
    ep = g.demo_episode(seed=6, stage=3)
    ep["subs"] = 1500                                       # цель взята — замок открыт
    ep["params"]["sub_cta"] = "lid"
    g.EP = ep
    _, _, S, _, _, D = g.direct(6, 1, log=lambda *a: None)
    r = g.Renderer(S, D)
    for fi in (D["like_cta"]["f0"] + 5, D["like_cta"]["press"] + 3, D["sub_cta"]["f0"] - 4,
               D["sub_cta"]["press"] + 6, D["total"] - 1):
        r.draw(fi)
        r.fig.canvas.draw()
    build_audio(D, str(tmp_path / "a.wav"), ep["params"])
    assert (tmp_path / "a.wav").stat().st_size > 100_000


def test_cta_in_metadata_and_goal_notice():
    from src import cta, main
    state = {}
    lg = tournament.ensure_league(state, ROSTER, random.Random(1))
    lab = tournament.labels(lg, NAMES)
    slots = tournament.episode_slots(lg, state, ROSTER, random.Random(2))
    desc = metadata.description(lab, slots, [], ["#shorts"], cta.goal(15))
    assert "👍 Лайк = подкормка" in desc and "Осталось 985" in desc and len(desc) < 4900
    com = metadata.first_comment(lab, False, cta.goal(15))
    assert "Лайк = подкормка" in com and "1000 подписчиков" in com
    cfg = {"subscriber_goal": 1000}
    st = {"subscribers": [{"at": "x", "n": 999}]}
    assert main.check_goal(st, cfg) is None
    st["subscribers"].append({"at": "y", "n": 1001})
    assert "цель 1000 взята" in main.check_goal(st, cfg)
    assert main.check_goal(st, cfg) is None                    # уведомление — один раз


# ------------------------------------------------------------------ озвучка поверх ролика (src/jokes.py)
JOKE_THEMES = ("halloween", "pixel", "casting", "anime", "none")
SWEAR = re.compile(r"\b(ёб|еб[аеуи]|бля|ху[йеёи]|пизд|сук[аи]\b|муда|залуп|пидор|гандон)", re.I)
STING_S = {"бадумтсс": 1.6, "сверчки": 2.0, "тромбон": 1.9, "бум": 1.6, "сирена": 1.0, "нет": 0.0}
SPOKEN_MAX = {"tease": 70, "payoff": 60, "cta_like": 40, "cta_sub": 45, "cta_comment": 50, "hook": 30}


def _est_dur(j):
    """Оценка длительности без озвучки: ~14 знаков в секунду + паузы + звук в конце."""
    from src import jokes
    sp = sum(len(t) for v, t in j["lines"] if v not in jokes.SPECIAL)
    pause = sum(float(t) for v, t in j["lines"] if v == "пауза")
    return round(sp / 14 + pause + 0.25 * len(j["lines"]) + STING_S[j["end"]], 2)


def _fake_joke_index(tmp_path, durs=None):
    """Озвучка «есть» у всего: пустые файлы + index.json с оценкой длительности."""
    from src import jokes
    idx = {}
    for j in jokes.load():
        fn = f"{j['id']}.ogg"
        (tmp_path / fn).write_bytes(b"")
        bl = jokes.has_bleep(j)
        idx[j["id"]] = {"file": fn, "hash": jokes.joke_hash(j), "dur": (durs or {}).get(j["id"], _est_dur(j)),
                        "bleep": bl, "bleep_at": 1.0 if bl else None}
    (tmp_path / "index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    return idx


def test_jokes_config_valid():
    from src import jokes
    from src.themes import THEMES
    raw = jokes.raw_items()
    ids = [j["id"] for j in raw]
    assert len(ids) == len(set(ids)) >= 300
    assert set(JOKE_THEMES) - {"none"} <= set(THEMES)
    spider_ids = {s["id"] for s in ALL}
    for r in raw:
        assert re.fullmatch(r"[a-z0-9_]+", r["id"]), r["id"]
        assert (r.get("kind") or "joke") in jokes.KINDS, r["id"]
        if r.get("kind") == "loop":
            assert r.get("tease") and r.get("payoff") and "lines" not in r
    for j in jokes.load():
        assert j["end"] in jokes.STINGS and j["lines"]
        for part in ("need", "fit"):
            for k, v in j[part].items():
                assert k in jokes.NEED_KEYS, (j["id"], k)
                vals = v if isinstance(v, list) else [v]
                ok = {"spider": spider_ids, "theme": JOKE_THEMES, "kind": ("premiere", "qualifier", "final"),
                      "loc": STAGE_LOCATIONS, "part": ("morning", "evening"), "weekday": range(7)}[k]
                assert all(x in ok for x in vals), (j["id"], k, v)
        spoken = 0
        for voice, text in j["lines"]:
            assert voice in jokes.VOICES + jokes.SPECIAL, (j["id"], voice)
            if voice == "пауза":
                assert 0.1 <= float(text) <= 2.5
                continue
            if voice == "звук":
                assert text in jokes.STINGS and text != "нет"
                continue
            assert text.strip() and SWEAR.search(jokes.CENSOR.sub(" ", text)) is None, (j["id"], text)
            if jokes.CENSOR.search(text):              # «пип» — только в контенте и там, где темп не скачет
                assert j["kind"] in jokes.CONTENT and voice not in ("заика", "хор"), j["id"]
            spoken += len(text)
        lim = SPOKEN_MAX.get(j["kind"], 330)
        assert 3 <= spoken <= lim, (j["id"], spoken, lim)
    # каждый паук ростера хоть раз — герой; на Хэллоуин хватает на два сезона подряд
    J = jokes.load()
    heroes = {s for j in J for s in (lambda v: [v] if isinstance(v, str) else v or [])(j["need"].get("spider"))}
    assert {s["id"] for s in ROSTER} <= heroes
    assert sum(1 for j in J if j["need"].get("theme") == "halloween" and j["kind"] in jokes.CONTENT) >= 20
    count = lambda k: sum(1 for j in J if j["kind"] == k)            # noqa: E731
    assert count("tease") >= 20 and count("cta_like") >= 20 and count("cta_sub") >= 20
    assert count("cta_comment") >= 12 and count("hook") >= 8
    assert sum(1 for j in J if j["kind"] in jokes.CONTENT and j["kind"] != "joke") >= 70


def test_jokes_conditions_and_relevance():
    from src import jokes
    J = jokes.by_id()
    ep = {"theme": None, "kind": "qualifier", "location": "aquarium",
          "slots": [{"id": i} for i in ("ipotechnik", "deadline", "cashback")]}
    when = dt.datetime(2026, 10, 26, 9, 0, tzinfo=jokes.MSK)          # понедельник, утро
    ctx = jokes.context(ep, when)
    assert ctx["weekday"] == 0 and ctx["part"] == "morning" and ctx["theme"] == "none"
    ok = {j["id"] for j in jokes.load() if jokes.allowed(j, ctx)}
    assert {"ipotechnik_2056", "deadline_early", "aquarium_fish", "monday_jar", "morning_breakfast",
            "horo_monday", "weather_aquarium"} <= ok
    assert not ok & {"hw_boo_faint", "hw_ipotechnik_mummy", "final_nervous", "pvz_lunch", "zhdun_deadline_pair",
                     "friday_everyone_busy", "evening_under_bed", "hangover_brine", "weather_pot",
                     "loop_scare_you.tease"}
    hw = jokes.context(dict(ep, theme="halloween"), when)
    assert jokes.allowed(J["hw_ipotechnik_mummy"], hw) and jokes.allowed(J["loop_scare_you.tease"], hw)
    assert jokes.score(J["hw_ipotechnik_mummy"], hw) > jokes.score(J["ipotechnik_2056"], hw) \
        > jokes.score(J["lightbulb"], hw)
    assert jokes.score(J["hw_witch_potion"], dict(hw, loc="pot")) > jokes.score(J["hw_witch_potion"], hw)


def _fake_D(final_t=46.0, pre=0.0, bk=True, kind="qualifier"):
    total = final_t + (11.0 + 1.8 if bk else 7.4) + (0.6 if kind == "final" else 0.0)
    return {"intro_t": pre + 5.4, "final_t": final_t, "pre_t": pre, "bk": {"stage": 2} if bk else None,
            "total": int(total * 30), "kind": kind,
            "ev": [(pre + 2.0, "slam_big", {}), (16.0, "hit", {"big": True, "final": False}),
                   (final_t - 16, "vs", {}), (final_t, "hit", {"big": True, "final": True}),
                   (final_t + 0.9, "reveal", {})]}


def test_voice_plan_layout_and_no_repeats(tmp_path):
    """Озвучка с первой секунды, без наложений; ничего — в момент финального вылета и имени чемпиона;
    тизер всегда с ответом в концовке; призывы — у своих кнопок; контент не повторяется никогда,
    призывы — по кругу; «пип» — не раньше 10-й секунды."""
    from src import jokes
    saved = jokes.ASSETS, jokes.INDEX
    jokes.ASSETS, jokes.INDEX = tmp_path, tmp_path / "index.json"
    try:
        idx = _fake_joke_index(tmp_path)
        rng = random.Random(3)
        used, plans = [], []
        likes = []
        for k in range(80):
            theme = "halloween" if k < 10 else None
            kind = ("premiere", "qualifier", "qualifier", "qualifier", "final")[k % 5]
            pre = 2.0 if kind in ("premiere", "final") else 0.0
            D = _fake_D(final_t=rng.uniform(38, 55), pre=pre, kind=kind)
            ep = {"theme": theme, "kind": kind, "location": STAGE_LOCATIONS[k % 5],
                  "slots": [{"id": s["id"]} for s in rng.sample(ROSTER, 12)]}
            when = dt.datetime(2026, 10, 28, 9 if k % 2 == 0 else 19, 0, tzinfo=jokes.MSK) + dt.timedelta(days=k // 2)
            segs = jokes.plan(D, ep, used=used, when=when, seed=k, idx=idx)
            o, total = D["final_t"], D["total"] / 30
            assert segs and segs[0]["t0"] <= pre + 0.3                          # говорит с первой секунды
            for a, b in zip(segs, segs[1:]):
                assert a["t0"] + a["dur"] <= b["t0"] + 1e-6, (a["id"], b["id"])
            for s in segs:
                end = s["t0"] + s["dur"]
                assert not (s["t0"] < o + 1.9 and end > o - 0.8), s           # вылет и имя чемпиона — без голоса
                assert end <= total - 0.4 + 1e-6
                if s["bleep"]:
                    assert s["t0"] + 1.0 >= jokes.lexicon.PEAK_MIN_T
                j = jokes.by_id()[s["id"]]
                assert jokes.allowed(j, jokes.context(ep, when))
            slots = [s["slot"] for s in segs]
            assert ("tease" in slots) == ("payoff" in slots)
            assert any(s["slot"] in ("main", "second") for s in segs)
            sub = [s for s in segs if s["slot"] == "sub"]
            assert sub and abs(sub[0]["t0"] - (o + 9.8)) < 1e-6
            like = [s for s in segs if s["slot"] == "like"]
            assert like and abs(like[0]["t0"] - (o + 1.9)) < 1e-6                # пока паук жмёт лайк
            assert all(s["t0"] >= o + 1.9 for s in segs if s["slot"] in ("payoff", "like", "comment", "sub"))
            new = jokes.used_ids(segs)
            content = [u for u in new if not u.startswith(("cta_", "hook_"))]
            assert not set(content) & set(used), content                        # контент — один раз
            likes += [s["id"] for s in segs if s["slot"] == "like"]
            used += new
            plans.append((theme, segs))
        n_like = sum(1 for j in jokes.load() if j["kind"] == "cta_like" and idx[j["id"]]["dur"] <= 2.4)
        assert len(set(likes[:n_like])) == len(likes[:n_like])                  # лайк-призывы — по кругу
        hw = [s for th, segs in plans[:10] for s in segs if s["slot"] in ("main", "second")]
        assert sum(jokes.by_id()[s["id"]]["need"].get("theme") == "halloween" for s in hw) >= 6
        assert not any(jokes.by_id()[s["id"]]["need"].get("theme") for _, segs in plans[10:] for s in segs)
        kinds = {s["kind"] for _, segs in plans for s in segs if s["slot"] == "main"}
        assert "joke" in kinds and len(kinds) >= 5                             # виды чередуются
        assert sum("tease" in [s["slot"] for s in segs] for _, segs in plans[:20]) >= 18
        # всё прозвучало — контента нет, призывы остаются
        everything = [j["base"] for j in jokes.load()]
        segs = jokes.plan(_fake_D(), plans[20][1] and {"theme": None, "kind": "qualifier", "location": "jam",
                                                        "slots": [{"id": "pvz"}]}, used=everything, idx=idx)
        assert {s["slot"] for s in segs} <= {"like", "comment", "sub"}
    finally:
        jokes.ASSETS, jokes.INDEX = saved


def test_jokes_voice_presets_render(tmp_path):
    """Все голоса и звуки собираются (без Piper: синтетическая «речь»), громкость выровнена."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    import voice_jokes as vj
    tts = vj.TTS(tmp_path, fake=True)
    for k, v in enumerate(vj.PRESETS):
        bl = []
        y = vj.render_line(tts, v, "Сидят два паука в банке, П***ЕЦ какой-то." if v not in ("заика", "хор")
                           else "Сидят два паука в банке.", k, bl)
        assert y.ndim == 2 and y.shape[1] == 2 and 0.5 < len(y) / vj.SR < 12, v
        assert np.isfinite(y).all() and np.abs(y).max() <= 0.95, v
        assert abs(20 * np.log10(vj.rms_active(y)) + 19) < 3.5, v
        assert v in ("заика", "хор") or (len(bl) == 1 and 0 < bl[0] < len(y)), v
    from src import jokes
    bl = []
    x, _ = vj.render_joke(tts, jokes.by_id()["censored_neighbor"], 1, bleeps=bl)
    assert len(bl) == 1 and 2.0 < bl[0] < len(x) / vj.SR
    vj.write_ogg(x, tmp_path / "j.ogg")
    back = jokes.read_audio(tmp_path / "j.ogg")
    assert back.shape[1] == 2 and abs(len(back) / 44100 - len(x) / vj.SR) < 0.1


def test_jokes_mix_voice_over_fight(tmp_path):
    """Озвучку слышно (≥ +5 дБ над подложкой), подложка под ней приседает, вне озвучки микс прежний."""
    import numpy as np
    from scipy.io import wavfile
    from src import audio, jokes, short_gen as g
    sys.path.insert(0, str(ROOT / "scripts"))
    import voice_jokes as vj
    tts = vj.TTS(tmp_path, fake=True)
    x, _ = vj.render_joke(tts, jokes.by_id()["lightbulb"], 2)
    vj.write_ogg(x, tmp_path / "v.ogg")
    y, _ = vj.render_joke(tts, jokes.by_id()["cta_sub_lid"], 3)
    vj.write_ogg(y, tmp_path / "s.ogg")
    ep = g.demo_episode(seed=4, stage=2)
    g.EP = ep
    _, seed, S, kills, size0, D = g.direct(4, 1, log=lambda *a: None)
    t0 = jokes.place(D, len(x) / vj.SR)
    assert t0 is not None
    segs = [{"file": str(tmp_path / "v.ogg"), "t0": t0, "dur": len(x) / vj.SR},
            {"file": str(tmp_path / "s.ogg"), "t0": D["final_t"] + 9.0, "dur": len(y) / vj.SR}]
    seen = {}
    orig = audio.add_voice

    def spy(mL, mR, voice, pres, spans):
        oL, oR = orig(mL, mR, voice, pres, spans)
        seen.update(bed=np.stack([mL, mR], 1), out=np.stack([oL, oR], 1), voice=voice, pres=pres, spans=spans)
        return oL, oR

    audio.add_voice = spy
    try:
        D["voice"] = []
        audio.build_audio(D, str(tmp_path / "a.wav"), ep["params"])
        D["voice"] = segs
        audio.build_audio(D, str(tmp_path / "b.wav"), ep["params"])
    finally:
        audio.add_voice = orig
    sr = audio.SR
    assert len(seen["spans"]) == 2
    db = lambda z: 20 * np.log10(np.sqrt((z ** 2).mean()) + 1e-12)     # noqa: E731
    for i0, i1 in seen["spans"]:
        v = seen["out"][i0:i1] - seen["bed"][i0:i1]
        talk = np.abs(seen["voice"][i0:i1]).mean(1) > 0.02 * np.abs(seen["voice"][i0:i1]).max()
        bed = seen["bed"][i0:i1]
        assert db(v[talk]) - db(bed[talk]) >= 4.0
        assert seen["pres"][i0:i1].mean() > 0.5
    i0 = seen["spans"][0][0]
    assert seen["pres"][: max(1, i0 - sr)].max() < 0.05
    gap0, gap1 = seen["spans"][0][1], seen["spans"][1][0]                  # между кусками — обычный уровень
    assert seen["pres"][gap0 + sr: gap1 - sr].max() < 0.02
    _, a = wavfile.read(tmp_path / "a.wav")
    _, b = wavfile.read(tmp_path / "b.wav")
    a, b = a.astype(float), b.astype(float)
    assert abs(db(a[: max(sr, i0 - sr)]) - db(b[: max(sr, i0 - sr)])) < 2.0      # до озвучки — как было


def test_jokes_ducking_releases_in_pauses():
    """Когда голос молчит (пауза в анекдоте, между кусками), подложка за ≈0.5 с возвращается к обычному
    уровню; на коротких паузах между словами — не «качает»."""
    import numpy as np
    from src import audio
    sr = audio.SR
    n = 8 * sr
    pres = np.zeros(n)
    pres[sr: 2 * sr] = 1.0                       # фраза 1 с
    pres[int(2.15 * sr): 3 * sr] = 1.0           # пауза между словами 0.15 с
    pres[int(4.5 * sr): 5 * sr] = 1.0            # пауза 1.5 с, потом ещё фраза
    bed, sfx, p = audio.duck_envelope(pres)
    assert p[int(1.5 * sr)] > 0.98 and bed[int(1.5 * sr)] < 0.5                 # под речью — присела
    assert p[int(2.07 * sr)] > 0.9                                             # 0.15 с между словами — держится
    assert p[int(3.7 * sr)] < 0.05 and bed[int(3.7 * sr)] > 0.97               # пауза — снова обычный уровень
    assert p[int(4.45 * sr)] > 0.5                                             # и приседает чуть заранее
    assert p[int(6.0 * sr):].max() < 0.01 and np.allclose(sfx[-sr:], 1.0, atol=0.01)


def test_produce_remembers_jokes(tmp_path):
    from src import main, short_gen
    cfg = yaml.safe_load((ROOT / "config/channel.yaml").read_text(encoding="utf-8"))
    assert cfg["jokes"]["enabled"]
    seen_used = []

    def fake_generate(episode, out, *a, **k):
        seen_used.append(list(episode["jokes"]["used"]))
        slots = episode["slots"]
        w = slots[0]["id"]
        n = len(seen_used)
        return {"winner": w, "runner_up": slots[1]["id"], "kills": {w: 3}, "champ_kills": 3, "growth": 1.5,
                "eliminated": [s["id"] for s in slots if s["id"] != w], "duration": 50.0,
                "spotlight": {"id": slots[2]["id"], "reason": "big"},
                "voice": [{"id": f"loop{n}.tease", "base": f"loop{n}", "kind": "tease", "slot": "tease",
                           "t0": 0.25, "dur": 3.0},
                          {"id": f"j{n}", "base": f"j{n}", "kind": "joke", "slot": "main", "t0": 4.0, "dur": 9.0},
                          {"id": f"loop{n}.payoff", "base": f"loop{n}", "kind": "payoff", "slot": "payoff",
                           "t0": 50.0, "dur": 3.0},
                          {"id": "cta_sub_lid", "base": "cta_sub_lid", "kind": "cta_sub", "slot": "sub",
                           "t0": 58.0, "dur": 2.0}]}

    saved = short_gen.generate, main.OUT_DIR
    short_gen.generate, main.OUT_DIR = fake_generate, tmp_path
    try:
        state = {"videos": [], "bandit": {}, "insights": []}
        cfg_tg = dict(cfg, platforms={"youtube": False})
        for _ in range(2):
            rec = main.produce(state, SPACE, cfg_tg, cfg["channel"], ROSTER, None, True, random.Random(1), 1)
    finally:
        short_gen.generate, main.OUT_DIR = saved
    assert seen_used[1] == ["loop1", "j1", "cta_sub_lid"]
    assert state["jokes_used"] == ["loop1", "j1", "cta_sub_lid", "loop2", "j2", "cta_sub_lid"]
    summary = main.run_summary(state, rec)
    assert "🎙 тизер loop2 → анекдот j2 → подписка cta_sub_lid" in summary
