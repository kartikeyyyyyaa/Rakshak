"""Strategy race: 6 ways to use 3 drones, flown by the same brain on the same flood zone."""
import json
import math
import os
import sys

sys.path.insert(0, "/home/claude/rakshak_upstream")
sys.path.insert(0, "/home/claude/rakshak_upstream/tools")
sys.path.insert(0, "/home/claude/video")

from PIL import Image, ImageDraw  # noqa: E402

import engine as E  # noqa: E402
from engine import W, H, FPS, BG, PANEL, PANEL2, LINE, INK, INK2, INK3, ACC, OK, WARN, BAD, FOUND, PURPLE  # noqa

ROLE_COL = {"both": ACC, "scout": PURPLE, "deliver": WARN}
SHORT = {
    "S1": "3 all-rounders",
    "S2": "2 scouts + 1 delivery",
    "S3": "1 scout + 2 delivery",
    "S4": "search all, then deliver",
    "S5": "2 all-round + 1 delivery",
    "S6": "own lanes, then deliver",
}


def record(seed, size=316.0, every=0.5):
    import config
    import strategy_study as study
    from swarm import Swarm
    from brain import coverage as cov
    study.AREA.clear()
    study.AREA.update(study.area_overrides(size))
    runs = {}
    for code, label, roles, defer in study.STRATEGIES:
        old = study._apply(dict(study.STUDY, DEFER_DELIVERY=defer, **study.AREA))
        try:
            w = study.build(roles, seed)
            sw = Swarm(w)
            snaps, nxt, t_done = [], 0.0, None
            while not sw.ended and w.t < config.MAX_TIME:
                sw.step(config.DT)
                if w.t >= nxt or sw.ended:
                    nxt += every
                    snaps.append(dict(
                        t=round(w.t, 1),
                        d=[[d.id, round(d.x, 1), round(d.y, 1), d.state, d.role, d.kits,
                            round(d.battery)] for d in w.drones],
                        tr=[[round(t.x, 1), round(t.y, 1), t.status] for t in sw.registry.tracks
                            if t.confirmed or t.rejected],
                        served=[s.id for s in w.survivors if s.served],
                        kits=[[k[0], k[1]] for k in w.kit_drops],
                        sw=[1 if (s and v) else 0 for s, v in zip(sw.coverage.swept, sw.coverage.valid)]))
            m = sw.metrics()
            runs[code] = dict(label=label, snaps=snaps, end=round(w.t, 1),
                              rescued=m["rescued"], total=m["total"], score=m["score"],
                              truth=[[s.id, s.x, s.y] for s in w.survivors],
                              decoys=[[z.x, z.y] for z in w.decoys],
                              home=list(config.HOME), size=config.WORLD_W, gn=cov.GN)
        finally:
            study._apply(old)
    return runs


def snap_at(run, t):
    s = run["snaps"]
    i = min(len(s) - 1, max(0, int(t / 0.5)))
    while i + 1 < len(s) and s[i + 1]["t"] <= t:
        i += 1
    while i > 0 and s[i]["t"] > t:
        i -= 1
    return s[i]


def fmt(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def draw_panel(img, d, box, code, run, t, rank):
    x0, y0, x1, y1 = box
    E.rrect(d, box, 16, fill=PANEL, outline=LINE, width=2)
    sz = run["size"]
    mp = 340
    mx, my = x0 + 18, y0 + 56
    k = mp / sz
    done = t >= run["end"]
    tt = min(t, run["end"])
    s = snap_at(run, tt)
    # title
    E.text(d, (x0 + 20, y0 + 16), code, 26, "Bold", ACC)
    E.text(d, (x0 + 70, y0 + 20), SHORT[code], 22, "SemiBold", INK)
    # map: coverage cells
    gn = run["gn"]
    cw = mp / gn
    d.rectangle([mx, my, mx + mp, my + mp], fill=(26, 40, 34))
    for i, v in enumerate(s["sw"]):
        if v:
            gx, gy = i % gn, i // gn
            d.rectangle([mx + gx * cw, my + gy * cw, mx + (gx + 1) * cw, my + (gy + 1) * cw], fill=(40, 70, 58))
    d.rectangle([mx, my, mx + mp, my + mp], outline=(70, 90, 80), width=2)
    hx, hy = run["home"]
    d.rectangle([mx + hx * k - 6, my + hy * k - 6, mx + hx * k + 6, my + hy * k + 6], outline=INK2, width=2)
    # truth (faint), decoys
    served = set(s["served"])
    for sid, sx, sy in run["truth"]:
        c = OK if sid in served else (120, 130, 140)
        r = 6 if sid in served else 4
        d.ellipse([mx + sx * k - r, my + sy * k - r, mx + sx * k + r, my + sy * k + r],
                  fill=c if sid in served else None, outline=c, width=2)
    for zx, zy in run["decoys"]:
        d.line([mx + zx * k - 4, my + zy * k - 4, mx + zx * k + 4, my + zy * k + 4], fill=(120, 90, 90), width=2)
        d.line([mx + zx * k - 4, my + zy * k + 4, mx + zx * k + 4, my + zy * k - 4], fill=(120, 90, 90), width=2)
    # tracks
    for tx, ty, st in s["tr"]:
        if st in ("CANDIDATE", "LEASED"):
            d.ellipse([mx + tx * k - 9, my + ty * k - 9, mx + tx * k + 9, my + ty * k + 9], outline=FOUND, width=2)
        elif st == "REJECTED":
            d.ellipse([mx + tx * k - 7, my + ty * k - 7, mx + tx * k + 7, my + ty * k + 7], outline=BAD, width=1)
    # drones
    for did, dx, dy, st, role, kits, batt in s["d"]:
        c = ROLE_COL.get(role, ACC)
        if st in ("LANDED", "DEAD"):
            c = INK3
        px, py = mx + dx * k, my + dy * k
        if st == "SWEEP" and role != "deliver":
            r = 26 * k
            d.ellipse([px - r, py - r, px + r, py + r], outline=c + (0,) if False else (c[0] // 2, c[1] // 2, c[2] // 2), width=1)
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=c, outline=(10, 10, 10))
        E.text(d, (px + 9, py - 9), did, 14, "SemiBold", INK)
    # side stats
    sx = mx + mp + 20
    n_kit = len(served)
    E.text(d, (sx, my), "kits delivered", 16, "Regular", INK2)
    E.text(d, (sx, my + 20), f"{n_kit}/{run['total']}", 34, "Bold", OK if n_kit == run["total"] else INK)
    E.text(d, (sx, my + 76), "searched", 16, "Regular", INK2)
    cov = 100 * sum(s["sw"]) / max(1, len(s["sw"]))
    E.text(d, (sx, my + 96), f"{cov:.0f}%", 28, "Bold", INK)
    E.text(d, (sx, my + 146), "drones", 16, "Regular", INK2)
    for j, (did, dx, dy, st, role, kits, batt) in enumerate(s["d"]):
        c = ROLE_COL.get(role, ACC)
        yy = my + 170 + j * 44
        d.ellipse([sx, yy + 4, sx + 12, yy + 16], fill=c)
        E.text(d, (sx + 18, yy), f"{did} {role}", 15, "SemiBold", INK)
        E.text(d, (sx + 18, yy + 19), f"{st.lower()} · {kits} kits · {batt}%", 13, "Regular", INK2)
    # clock / finish
    if done:
        col = OK if run["rescued"] == run["total"] else WARN
        E.rrect(d, (x0 + 18, y1 - 40, x1 - 18, y1 - 6), 10, fill=PANEL2, outline=col, width=2)
        msg = f"#{rank}  all landed {fmt(run['end'])}  ·  {run['rescued']}/{run['total']} kitted"
        E.text(d, ((x0 + x1) // 2, y1 - 23), msg, 20, "Bold", col, anchor="mm")
    E.text(d, (x1 - 20, y0 + 18), fmt(tt), 22, "Bold", OK if done else INK2, anchor="ra")


def legend(d, y):
    items = [(ACC, "all-rounder (search + deliver)"), (PURPLE, "scout only"), (WARN, "delivery only"),
             (FOUND, "survivor found, kit pending"), (OK, "survivor kitted"), ((120, 130, 140), "survivor not yet found")]
    x = 96
    for c, s in items:
        d.ellipse([x, y + 4, x + 14, y + 18], fill=c)
        E.text(d, (x + 22, y), s, 18, "Regular", INK2)
        x += 44 + E.text_w(s, 18)


def scene_race(runs, path, speed=12.0):
    order = sorted(runs, key=lambda c: (runs[c]["rescued"] < runs[c]["total"], runs[c]["end"]))
    rank = {c: i + 1 for i, c in enumerate(order)}
    tmax = max(r["end"] for r in runs.values())
    dur = tmax / speed + 4.0
    codes = list(runs)
    pw, ph = 584, 438
    gx, gy = 40, 160

    def draw(tv):
        img, d = E.new_frame()
        E.text(d, (96, 40), "SIMULATION · SAME FLOOD ZONE, SAME BRAIN, SIX WAYS TO USE 3 DRONES", 22, "SemiBold", ACC)
        t = min(tmax, tv * speed)
        E.text(d, (96, 76), f"10 survivors + 3 decoys in 10 ha · 10 m/s · real descent/climb/landing times · {speed:.0f}x speed",
               26, "SemiBold", INK)
        E.text(d, (W - 96, 76), fmt(t), 40, "Bold", INK, anchor="ra")
        legend(d, 124)
        for i, c in enumerate(codes):
            col, row = i % 3, i // 3
            x0 = gx + col * (pw + 24) + 12
            y0 = gy + row * (ph + 12)
            draw_panel(img, d, (x0, y0, x0 + pw, y0 + ph), c, runs[c], t, rank[c])
        return img
    E.render_scene(path, dur, draw, fin=0.4, fout=0.5)


def scene_results(sum10, sum1, path, dur=14.0):
    def bars(d, x0, y0, wbar, summ, title, a):
        E.text(d, (x0, y0), title, 28, "Bold", INK, a)
        E.text(d, (x0, y0 + 38), "mean time until every drone is back on the pad · 30 random layouts each", 18, "Regular", INK2, a)
        best = min(s["mission_s"] for s in summ if s["all_rescued_pct"] >= 95) if summ else 0
        tmax = max(s["mission_s"] for s in summ)
        for i, s in enumerate(sorted(summ, key=lambda s: (s["all_rescued_pct"] < 95, s["mission_s"]))):
            y = y0 + 84 + i * 62
            ok = s["all_rescued_pct"] >= 95
            col = OK if (ok and s["mission_s"] == best) else (ACC if ok else WARN)
            L = wbar * s["mission_s"] / tmax * E.ease(min(1, max(0, a)))
            E.text(d, (x0, y + 6), s["strategy"], 22, "Bold", col, a)
            E.rrect(d, (x0 + 52, y, x0 + 52 + L, y + 34), 8, fill=col, alpha=a)
            E.text(d, (x0 + 62 + L, y + 6), f"{fmt(s['mission_s'])}", 22, "Bold", INK, a)
            E.text(d, (x0 + 140 + L, y - 2), SHORT[s["strategy"]], 16, "SemiBold", INK2, a)
            note = f"{s['all_rescued_pct']}% of runs kit all 10"
            if s["all_rescued_pct"] < 50:
                note += f" (avg {s['rescued']:.1f}) - battery gives out"
            E.text(d, (x0 + 140 + L, y + 18), note, 15, "Regular", OK if ok else WARN, a)

    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Monte Carlo result", "Which split of 3 drones finishes fastest?")
        a1 = E.appear(t, 0.6, 1.2)
        a2 = E.appear(t, 2.0, 1.2)
        bars(d, 96, 200, 300, sum10, "NIDAR area: 10 ha (316 x 316 m)", a1)
        bars(d, 1000, 200, 300, sum1, "Team plan: 1 ha (100 x 100 m)", a2)
        a3 = E.appear(t, 4.0, 0.8)
        E.rrect(d, (96, 676, W - 96, 990), 18, fill=PANEL, outline=OK, width=2, alpha=a3)
        E.text(d, (130, 698), "Recommendation: S1 — three identical all-rounders, each searching its own band", 30, "Bold", OK, a3)
        lines = [
            "Fastest at the NIDAR 10 ha (6:28 mean, 27 s ahead of S4) and kits all 10 survivors in 30 of 30 layouts.",
            "Why it wins: the drone that finds a person is usually the closest one, so the kit goes down minutes",
            "earlier with no extra flying. A dedicated delivery drone waits idle, flies heavy (10-12 kits drain its",
            "battery 55-75 % faster than a 4-kit drone) and every delivery dies with it if it fails.",
            "At 1 ha S4, S1 and S6 finish within 6 s of each other (too small a field for the split to matter); S1 kitted all 10 in every layout.",
            "Runner-up: S4 (search everything first) locates everyone ~2.6x sooner — use it if geotag time is scored.",
        ]
        for i, s in enumerate(lines):
            E.text(d, (130, 748 + i * 38), s, 21, "Regular", INK if i == 0 else INK2, a3)
        E.footer(d)
        return img
    E.render_scene(path, dur, draw)


if __name__ == "__main__":
    out = "/home/claude/video/out_sim"
    os.makedirs(out, exist_ok=True)
    rec = os.path.join(out, "race_seed12.json")
    if not os.path.exists(rec):
        runs = record(12)
        json.dump(runs, open(rec, "w"))
    runs = json.load(open(rec))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("race", "all"):
        scene_race(runs, os.path.join(out, "s2_race.mp4"))
    if which in ("results", "all"):
        s10 = json.load(open("/home/claude/rakshak_upstream/results/strategy_study/summary.json"))
        s1 = json.load(open("/home/claude/rakshak_upstream/results/strategy_study_1ha/summary.json"))
        scene_results(s10, s1, os.path.join(out, "s3_results.mp4"))
