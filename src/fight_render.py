"""ЗАГЛУШКА симуляции и рендера боя (2D, вид сверху в банку).

Чтобы подключить вашу симуляцию, замените тело render_fight, сохранив сигнатуру и
возвращаемый словарь. Всё остальное (турнир, оптимизатор, загрузка) от неё не зависит.
"""
from __future__ import annotations

import math
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from . import assets


def power(s: dict, bonus: float) -> float:
    return (0.35 * s["size"] + 0.35 * s["venom"] + 0.2 * s["speed"] + 0.1 * s["armor"]) * (1 + bonus)


def win_probability(a: dict, b: dict, bonus_a: float, bonus_b: float) -> float:
    return 1 / (1 + math.exp(-0.9 * (power(a, bonus_a) - power(b, bonus_b))))


@dataclass
class Exchange:
    t: float          # время удара (с от начала боя)
    attacker: int     # 0 = A, 1 = B
    damage: float


def script_fight(a: dict, b: dict, bonus_a: float, bonus_b: float, fight_len: float,
                 rng: random.Random) -> tuple[int, list[Exchange]]:
    winner = 0 if rng.random() < win_probability(a, b, bonus_a, bonus_b) else 1
    n = max(4, int(fight_len / 2.2))
    attackers = [winner if rng.random() < 0.62 else 1 - winner for _ in range(n)]
    attackers[-1] = winner                                   # добивает победитель
    if attackers.count(1 - winner) == 0:
        attackers[rng.randrange(n - 1)] = 1 - winner          # проигравший тоже хоть раз бьёт
    w_hits = attackers.count(winner)
    l_hits = n - w_hits
    winner_hp_lost = rng.uniform(35, 85)                     # победитель выживает «на грани» или уверенно
    w_dmg = _split(100.0, w_hits, rng)
    l_dmg = _split(winner_hp_lost, l_hits, rng)
    times = sorted(rng.uniform(0.8, fight_len - 0.6) for _ in range(n))
    for i in range(1, n):                                    # не чаще чем раз в 0.9 с
        times[i] = max(times[i], times[i - 1] + 0.9)
    scale = min(1.0, (fight_len - 0.4) / times[-1])
    times = [t * scale for t in times]
    ex, wi, li = [], 0, 0
    for t, att in zip(times, attackers):
        if att == winner:
            ex.append(Exchange(t, att, w_dmg[wi])); wi += 1
        else:
            ex.append(Exchange(t, att, l_dmg[li])); li += 1
    return winner, ex


def _split(total: float, k: int, rng: random.Random) -> list[float]:
    w = [rng.uniform(0.6, 1.4) for _ in range(k)]
    s = sum(w)
    return [total * x / s for x in w]


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def draw_spider(d: ImageDraw.ImageDraw, x: float, y: float, ang: float, rad: float, color, phase: float,
                dead: bool = False, flash: float = 0.0) -> None:
    col = tuple(int(c * (0.5 if dead else 1) + 255 * flash * (1 - (0.5 if dead else 1) * c / 255)) for c in color)
    ca, sa = math.cos(ang), math.sin(ang)
    leg_col = tuple(max(0, c - 25) for c in col)
    for side in (-1, 1):
        for i in range(4):
            base_a = ang + side * (0.55 + i * 0.42)
            swing = 0.0 if dead else 0.22 * math.sin(phase + i * 1.3 + (side > 0) * math.pi)
            la = base_a + swing
            reach = rad * (0.9 if dead else 2.0)
            bx, by = x + ca * rad * 0.15, y + sa * rad * 0.15
            kx, ky = bx + math.cos(la) * reach * 0.55, by + math.sin(la) * reach * 0.55
            fa = la + side * (0.9 if dead else 0.35)
            fx, fy = kx + math.cos(fa) * reach * 0.6, ky + math.sin(fa) * reach * 0.6
            wd = max(2, int(rad * 0.12))
            d.line([(bx, by), (kx, ky), (fx, fy)], fill=leg_col, width=wd, joint="curve")
    ax, ay = x - ca * rad * 0.55, y - sa * rad * 0.55        # брюшко
    d.ellipse([ax - rad, ay - rad, ax + rad, ay + rad], fill=col, outline=(20, 15, 10), width=3)
    hx, hy = x + ca * rad * 0.6, y + sa * rad * 0.6           # головогрудь
    hr = rad * 0.62
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=col, outline=(20, 15, 10), width=3)
    if not dead:
        for s in (-1, 1):
            ex = hx + ca * hr * 0.55 - sa * s * hr * 0.3
            ey = hy + sa * hr * 0.55 + ca * s * hr * 0.3
            er = max(2, hr * 0.13)
            d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(230, 40, 30))


def _text(d, xy, txt, size, fill=(255, 255, 255), anchor="mm", stroke=6):
    d.text(xy, txt, font=assets.font(size), fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0))


def _hp_bar(d, x0, y0, w, h, frac, col, name, size, right=False):
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=h // 2, fill=(30, 30, 30), outline=(0, 0, 0), width=4)
    fw = max(0, w * frac)
    if fw > h:
        if right:
            d.rounded_rectangle([x0 + w - fw, y0, x0 + w, y0 + h], radius=h // 2, fill=col)
        else:
            d.rounded_rectangle([x0, y0, x0 + fw, y0 + h], radius=h // 2, fill=col)
    _text(d, (x0 + (w if right else 0), y0 + h + size * 0.9), name, size, anchor="rm" if right else "lm", stroke=5)


def render_fight(a: dict, b: dict, *, bonus_a: float, bonus_b: float, params: dict, seed: int,
                 out_path: Path, cache: Path, video_cfg: dict, overlay: dict) -> dict:
    """Рендерит бой A vs B в out_path (mp4 9:16). Возвращает {"winner": id, "duration": с}."""
    W, H, FPS = video_cfg["width"], video_cfg["height"], video_cfg["fps"]
    k = W / 1080
    rng = random.Random(seed)
    duration = float(params["duration_s"])
    hook_len = 0.0 if params["hook"] == "clash_slowmo" else 1.8
    end_len = 1.0 if params["ending"] == "loop" else 2.5
    fight_len = duration - hook_len - end_len
    winner, exchanges = script_fight(a, b, bonus_a, bonus_b, fight_len, rng)
    sp = [a, b]
    cols = [_hex(a["color"]), _hex(b["color"])]
    rads = [(26 + s["size"] * 4.5) * k for s in sp]
    cx, cy, R = assets.arena_geometry(W, H)
    bg = assets.background(cache, W, H)
    orbit = R * 0.48

    def state_at(t: float):
        """Позиции, углы, HP, вспышки в момент t боя."""
        hp = [100.0, 100.0]
        flash = [0.0, 0.0]
        for e in exchanges:
            if e.t <= t:
                hp[1 - e.attacker] -= e.damage
                if t - e.t < 0.25:
                    flash[1 - e.attacker] = 1 - (t - e.t) / 0.25
        hp = [max(0.0, h) for h in hp]
        base = t * 0.45 + rng_offset
        pos = [[cx + math.cos(base) * orbit, cy + math.sin(base) * orbit],
               [cx - math.cos(base) * orbit, cy - math.sin(base) * orbit]]
        for e in exchanges:                                  # выпад: рывок к сопернику и обратно
            dt = t - (e.t - 0.35)
            if 0 <= dt <= 0.7:
                f = math.sin(math.pi * dt / 0.7)
                i, j = e.attacker, 1 - e.attacker
                gap = (rads[0] + rads[1]) * 0.9
                dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
                dist = math.hypot(dx, dy) or 1
                pos[i][0] += dx / dist * (dist - gap) * f
                pos[i][1] += dy / dist * (dist - gap) * f
        angs = [math.atan2(pos[1][1] - pos[0][1], pos[1][0] - pos[0][0]),
                math.atan2(pos[0][1] - pos[1][1], pos[0][0] - pos[1][0])]
        shake = sum(flash) * 12 * k
        return pos, angs, hp, flash, shake

    rng_offset = rng.uniform(0, math.tau)
    names = [a["name"], b["name"]]
    hit_times = [hook_len + e.t for e in exchanges]
    n_frames = int(duration * FPS)
    first_frame = None
    tmp = Path(tempfile.mkdtemp(dir=out_path.parent))
    audio = tmp / "audio.wav"
    assets.build_audio(cache, params["music"], duration, hit_times, audio)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", str(audio), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
           "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for fi in range(n_frames):
        T = fi / FPS
        if params["hook"] == "clash_slowmo" and T < 1.6:
            t_f = max(0.0, exchanges[0].t - 0.45) + T * 0.35        # первый удар в замедлении
        else:
            t_f = min(max(0.0, T - hook_len), fight_len)
        pos, angs, hp, flash, shake = state_at(t_f)
        frame = bg.copy()
        d = ImageDraw.Draw(frame)
        phase = t_f * 14
        for i in (0, 1):
            dead = hp[i] <= 0
            draw_spider(d, pos[i][0], pos[i][1], angs[i] + (math.pi if dead else 0), rads[i], cols[i],
                        phase, dead=dead, flash=flash[i])
        if params["camera"] == "dynamic":
            mx, my = (pos[0][0] + pos[1][0]) / 2, (pos[0][1] + pos[1][1]) / 2
            z = 1.18 + 0.12 * max(flash)
            cw, ch = W / z, H / z
            x0 = min(max(mx - cw / 2, 0), W - cw)
            y0 = min(max(my - ch / 2, 0), H - ch)
            frame = frame.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((W, H), Image.BILINEAR)
        if shake:
            frame = frame.transform((W, H), Image.AFFINE,
                                    (1, 0, rng.uniform(-shake, shake), 0, 1, rng.uniform(-shake, shake)))
        d = ImageDraw.Draw(frame)
        # интерфейс: раунд, полоски HP, призыв
        _text(d, (W / 2, 95 * k), overlay["round"].upper(), int(54 * k), fill=(255, 215, 60))
        bw = W * 0.4
        _hp_bar(d, 40 * k, 170 * k, bw, 38 * k, hp[0] / 100, (90, 220, 90), names[0], int(36 * k))
        _hp_bar(d, W - 40 * k - bw, 170 * k, bw, 38 * k, hp[1] / 100, (90, 220, 90), names[1], int(36 * k), right=True)
        _text(d, (W / 2, 189 * k), "VS", int(48 * k), fill=(255, 80, 60))
        if T < duration - end_len:
            _text(d, (W / 2, H - 150 * k), "Болей в комментах — голоса дают бонус в бою!", int(36 * k), stroke=4)

        if T < hook_len or (params["hook"] == "clash_slowmo" and T < 1.6):
            _draw_hook(d, params["hook"], T, W, H, k, a, b)
        T_end = duration - end_len
        if T >= T_end:
            win_name = names[winner]
            _text(d, (W / 2, H * 0.2), f"ПОБЕДА: {win_name.upper()}", int(64 * k), fill=(255, 215, 60))
            if params["ending"] == "cliffhanger" and overlay.get("next"):
                _text(d, (W / 2, H * 0.84), "Следующий бой:", int(46 * k))
                _text(d, (W / 2, H * 0.88), overlay["next"], int(46 * k), fill=(255, 215, 60))
                _text(d, (W / 2, H * 0.92), "За кого болеешь?", int(46 * k))
            elif params["ending"] == "bracket":
                _draw_bracket(d, overlay.get("bracket", []), W, H, k)
            elif params["ending"] == "loop" and first_frame is not None:
                alpha = (T - T_end) / end_len
                frame = Image.blend(frame, first_frame, alpha)
        if fi == 0:
            first_frame = frame.copy()
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg завершился с ошибкой")
    audio.unlink(missing_ok=True)
    tmp.rmdir()
    return {"winner": sp[winner]["id"], "duration": duration}


def _draw_hook(d, hook, T, W, H, k, a, b):
    if hook == "stats_card":
        for i, s in enumerate((a, b)):
            x0 = 60 * k if i == 0 else W / 2 + 20 * k
            y0 = H * 0.30
            d.rounded_rectangle([x0, y0, x0 + W / 2 - 80 * k, y0 + 420 * k], radius=int(30 * k),
                                fill=(15, 15, 20), outline=(255, 215, 60), width=int(5 * k))
            _text(d, (x0 + (W / 2 - 80 * k) / 2, y0 + 50 * k), s["name"], int(34 * k), stroke=3)
            for j, (lab, key) in enumerate([("Размер", "size"), ("Скорость", "speed"), ("Яд", "venom"), ("Броня", "armor")]):
                yy = y0 + (120 + j * 75) * k
                _text(d, (x0 + 30 * k, yy), lab, int(30 * k), anchor="lm", stroke=2)
                bx = x0 + 210 * k
                bwid = (W / 2 - 80 * k) - 240 * k
                d.rectangle([bx, yy - 12 * k, bx + bwid, yy + 12 * k], fill=(50, 50, 50))
                d.rectangle([bx, yy - 12 * k, bx + bwid * s[key] / 10, yy + 12 * k], fill=(255, 120, 50))
    elif hook == "countdown":
        num = 3 - int(T / 0.6)
        if num > 0:
            _text(d, (W / 2, H * 0.45), str(num), int(320 * k), fill=(255, 215, 60), stroke=14)
    elif hook == "question":
        _text(d, (W / 2, H * 0.42), "КТО ВЫЖИВЕТ?", int(120 * k), fill=(255, 60, 50), stroke=12)
    elif hook == "clash_slowmo":
        _text(d, (W / 2, H * 0.83), "ЗАМЕДЛЕННЫЙ ПОВТОР", int(52 * k), fill=(255, 215, 60))


def _draw_bracket(d, lines, W, H, k):
    if not lines:
        return
    shown = lines[-10:]
    y0 = H * 0.62
    d.rounded_rectangle([40 * k, y0 - 30 * k, W - 40 * k, y0 + len(shown) * 46 * k + 20 * k],
                        radius=int(24 * k), fill=(10, 10, 14))
    for i, ln in enumerate(shown):
        _text(d, (70 * k, y0 + i * 46 * k + 10 * k), ln, int(30 * k), anchor="lm", stroke=2)
