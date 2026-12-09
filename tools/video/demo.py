"""Demo scene: record a real brain mission, then draw it frame by frame."""

import math
import os
import sys

sys.path.insert(0, "/home/claude/rakshak_upstream")
sys.path.insert(0, "/home/claude/video")
os.chdir("/home/claude/rakshak_upstream")

import config  # noqa: E402
import scenarios  # noqa: E402
from mission import mission_file  # noqa: E402

from engine import *  # noqa: E402,F401,F403

STATE_COL = {"SWEEP": ACC, "DELIVER": FOUND, "DROP": FOUND, "RTH": WARN, "LANDED": INK3, "DEAD": BAD}
STATE_TXT = {"SWEEP": "searching", "DELIVER": "flying to survivor", "DROP": "delivering",
             "RTH": "returning", "LANDED": "landed", "DEAD": "lost"}


def record(seed=5):
    m = mission_file.load("missions/sample_flood_zone.plan")
    mission_file.apply_to_config(m, config)
    scenarios.SCENARIOS["video"] = dict(wind=0.30, batt=1.0, n=8, comms=True, kills=[], decoys=3)
    from swarm import Swarm
    w, kills = scenarios.build("video", seed=seed)
    s = Swarm(w, kill_events=kills)
    frames = []
    ev_seen = 0
    mesh_seen = 0
    while not s.ended and w.t < config.MAX_TIME:
        s.step(config.DT)
        f = dict(t=w.t, cov=s.coverage.fraction(),
                 swept=[i for i, (a, b) in enumerate(zip(s.coverage.swept, s.coverage.valid)) if a and b],
                 drones=[dict(id=d.id, x=d.x, y=d.y, st=d.state, ph=d.phase, kits=d.kits, bat=d.battery,
                              route=list(d.route[d.route_i:d.route_i + 6]), tgt=d.release,
                              q=list(d.queue)) for d in w.drones],
                 tracks=[dict(id=t.id, x=t.x, y=t.y, sig=t.sigma, st=t.status, conf=t.confirmed,
                              rej=t.rejected, dlv=t.delivered) for t in s.registry.tracks if t.hits >= 2],
                 drops=list(w.kit_drops),
                 events=w.events[ev_seen:], mesh=[m_[:5] for m_ in s.mesh.log[mesh_seen:]])
        ev_seen = len(w.events)
        mesh_seen = len(s.mesh.log)
        frames.append(f)
    truth = dict(people=[(p.x, p.y, p.served) for p in w.survivors],
                 decoys=[(z.x, z.y) for z in w.decoys],
                 boundary=list(config.BOUNDARY), W=config.WORLD_W, H=config.WORLD_H, home=config.HOME,
                 grid=config.GRID_N, metrics=s.metrics())
    return frames, truth


def make_demo(frames, truth, tail=3.0):
    Wd, Hd = truth["W"], truth["H"]
    ox, oy = 100, 80
    sc = min(1120 / Wd, 880 / Hd)
    X = lambda x: ox + x * sc
    Y = lambda y: oy + y * sc
    gn = truth["grid"]
    cw, chh = Wd / gn, Hd / gn
    poly = [(X(a), Y(b)) for a, b in truth["boundary"]]
    hx, hy = truth["home"]
    n = len(frames)
    dur = n / FPS + tail
    from PIL import Image as _I, ImageDraw as _D
    mask = _I.new("L", (W, H), 0)
    _D.Draw(mask).polygon(poly, fill=255)
    cov_col = _I.new("RGB", (W, H), (22, 38, 58))
    # accumulate events & mesh up to each frame
    ev_acc, mesh_acc = [], []
    acc_e, acc_m = [], []
    for f in frames:
        acc_e = acc_e + f["events"]
        acc_m = (acc_m + [m for m in f["mesh"] if m[3] not in ("HB", "SYNC", "COV")])[-40:]
        ev_acc.append(acc_e[-200:])
        mesh_acc.append(acc_m)
    met = truth["metrics"]
    trails = {d["id"]: [] for d in frames[0]["drones"]}
    trail_at = []
    for f in frames:
        for d in f["drones"]:
            trails[d["id"]] = (trails[d["id"]] + [(d["x"], d["y"])])[-60:]
        trail_at.append({k: list(v) for k, v in trails.items()})

    def draw(t):
        i = min(n - 1, int(t * FPS))
        f = frames[i]
        img, d = new_frame()
        # map panel
        d.rounded_rectangle((ox - 30, oy - 30, ox + Wd * sc + 30, oy + Hd * sc + 30), 16, fill=(11, 14, 19))
        cm = _I.new("L", (W, H), 0)
        cd = _D.Draw(cm)
        for k in f["swept"]:
            gx, gy = k % gn, k // gn
            cd.rectangle((X(gx * cw), Y(gy * chh), X((gx + 1) * cw), Y((gy + 1) * chh)), fill=255)
        from PIL import ImageChops
        img.paste(cov_col, (0, 0), ImageChops.multiply(cm, mask))
        d.line(poly + [poly[0]], fill=INK2, width=3)
        # pad
        p = config.PAD_SIZE_M / 2
        d.rectangle((X(hx - p), Y(hy - p), X(hx + p), Y(hy + p)), outline=OK, width=3)
        # ground truth (faint)
        for (px, py, served) in truth["people"]:
            d.ellipse((X(px) - 5, Y(py) - 5, X(px) + 5, Y(py) + 5), outline=INK3, width=2)
        for (zx, zy) in truth["decoys"]:
            d.rectangle((X(zx) - 5, Y(zy) - 5, X(zx) + 5, Y(zy) + 5), outline=INK3, width=2)
        # kit drops
        for (kx, ky, err, pid) in f["drops"]:
            d.rectangle((X(kx) - 4, Y(ky) - 4, X(kx) + 4, Y(ky) + 4), fill=OK)
        # tracks
        for tr in f["tracks"]:
            x, y = X(tr["x"]), Y(tr["y"])
            if tr["rej"]:
                col = INK3
            elif tr["dlv"]:
                col = OK
            elif tr["conf"]:
                col = FOUND
            else:
                col = WARN
            r = max(8, 2.45 * tr["sig"] * sc)
            d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=2)
            if tr["rej"]:
                d.line((x - 9, y - 9, x + 9, y + 9), fill=BAD, width=3)
                d.line((x - 9, y + 9, x + 9, y - 9), fill=BAD, width=3)
            elif tr["dlv"]:
                d.line([(x - 8, y), (x - 2, y + 7), (x + 9, y - 7)], fill=OK, width=4)
            else:
                d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col)
            text(d, (x + r + 4, y - 22), tr["id"], 18, "SemiBold", col, f=font(18, "SemiBold"))
        # routes + trails + drones
        for dr in f["drones"]:
            col = STATE_COL[dr["st"]]
            if dr["st"] == "SWEEP" and dr["route"]:
                pts = [(X(dr["x"]), Y(dr["y"]))] + [(X(a), Y(b)) for a, b in dr["route"]]
                for a_, b_ in zip(pts, pts[1:]):
                    d.line([a_, b_], fill=mix(ACC, BG, 0.35), width=2)
            tr = trail_at[i][dr["id"]]
            if len(tr) > 1:
                d.line([(X(a), Y(b)) for a, b in tr], fill=mix(col, BG, 0.55), width=3)
            for q in dr["q"]:
                tq = next((x for x in f["tracks"] if x["id"] == q), None)
                if tq and dr["st"] in ("DELIVER",):
                    d.line([(X(dr["x"]), Y(dr["y"])), (X(tq["x"]), Y(tq["y"]))], fill=mix(FOUND, BG, 0.6),
                           width=2)
            x, y = X(dr["x"]), Y(dr["y"])
            rr = 15 if dr["st"] != "DROP" else 11
            d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=col, outline=INK, width=2)
            text(d, (x + 20, y - 12), dr["id"], 22, "Bold", INK, f=font(22, "Bold"))
        # mesh flashes
        for msg in mesh_acc[i][-12:]:
            age = f["t"] - msg[0]
            if age < 0.8:
                src = next((x for x in f["drones"] if x["id"] == msg[1]), None)
                if src:
                    rr = 18 + age * 60
                    d.ellipse((X(src["x"]) - rr, Y(src["y"]) - rr, X(src["x"]) + rr, Y(src["y"]) + rr),
                              outline=mix(ACC, BG, 1 - age / 0.8), width=2)
        # HUD
        hx0 = 1320
        text(d, (hx0, 60), "LIVE · REAL BRAIN · 3x", 20, "SemiBold", ACC)
        text(d, (hx0, 92), f"t = {f['t']:5.1f} s", 44, "Bold", INK, display=True)
        text(d, (hx0 + 300, 104), f"coverage {f['cov'] * 100:3.0f}%", 28, "SemiBold", INK2)
        y = 170
        for dr in f["drones"]:
            col = STATE_COL[dr["st"]]
            rrect(d, (hx0, y, 1840, y + 70), r=10, fill=PANEL)
            d.ellipse((hx0 + 18, y + 25, hx0 + 38, y + 45), fill=col)
            text(d, (hx0 + 52, y + 12), dr["id"], 24, "Bold", INK, under=PANEL)
            stx = STATE_TXT[dr["st"]] + (f" · {dr['ph'].lower()}" if dr["st"] == "DROP" and dr["ph"] else "")
            text(d, (hx0 + 104, y + 12), stx, 22, "Regular", col, under=PANEL)
            text(d, (hx0 + 52, y + 42), f"battery {dr['bat']:3.0f}%   kits {dr['kits']}", 19, "Regular",
                 INK2, under=PANEL)
            y += 82
        # counters
        found = sum(1 for tr in f["tracks"] if tr["conf"])
        dlv = sum(1 for tr in f["tracks"] if tr["dlv"] and not tr["rej"])
        rej = sum(1 for tr in f["tracks"] if tr["rej"])
        cnt = [("survivors confirmed", found, FOUND), ("kits delivered", dlv, OK), ("decoys rejected", rej, BAD)]
        for k, (lab, v, c) in enumerate(cnt):
            x = hx0 + k * 175
            text(d, (x, y + 10), str(v), 48, "Bold", c, display=True)
            text(d, (x, y + 70), lab, 17, "Regular", INK2)
        y += 120
        text(d, (hx0, y), "EVENTS", 18, "SemiBold", INK3)
        y += 30
        evs = [e for e in ev_acc[i] if e[1] in ("task", "rescue", "confirm", "land", "loss", "safety",
                                                  "payload", "fusion")][-9:][::-1]
        for (et, kind, msg) in evs:
            s = f"{et:5.1f}s  {msg}"
            if text_w(s, 19) > 520:
                while text_w(s + "...", 19) > 520:
                    s = s[:-1]
                s += "..."
            text(d, (hx0, y), s, 19, "Regular", INK2 if kind != "confirm" else BAD)
            y += 30
        # legend
        ly = 1010
        leg = [(ACC, "searching"), (FOUND, "survivor / delivering"), (OK, "kit delivered"),
               (BAD, "decoy rejected"), (INK3, "hidden truth")]
        x = 90
        for c, l in leg:
            d.ellipse((x, ly + 4, x + 16, ly + 20), fill=c)
            text(d, (x + 24, ly), l, 19, "Regular", INK2)
            x += 40 + text_w(l, 19)
        # final summary overlay
        if t > n / FPS - 0.2:
            a = appear(t, n / FPS, 0.6)
            sd = met["score_detail"]
            rrect(d, (360, 330, 1560, 730), r=20, fill=PANEL2, outline=OK, width=3, alpha=a)
            text(d, (960, 370), "Mission complete", 54, "Bold", INK, a, PANEL2, anchor="ma", display=True)
            lines = [f"{met['rescued']}/{met['total']} survivors reached with a kit · mean kit error "
                     f"{met['kit_error_mean']} m",
                     f"{met['rejected']} decoys rejected · {met['geofence_breaches']} geofence breaches · "
                     f"all drones landed on the pad",
                     f"Simulated NIDAR score {sd['total']} / 600  (detect {sd['detection']}, deliver "
                     f"{sd['delivery']}, bonuses {sd['collaboration'] + sd['single_gcs'] + sd['fast_completion']})"]
            for k, l in enumerate(lines):
                text(d, (960, 470 + k * 60), l, 28, "Regular", INK, a, PANEL2, anchor="ma")
        return img
    return draw, dur
