"""Live simulator -- watch the REAL brain fly a mission.

This is not a re-implementation: every frame steps the actual `Swarm` (the
same code `run.py` and `evaluate.py` use) and draws what it is doing and what
it believes:

  * coverage fog clearing as drones sweep, and each drone's planned lawnmower
    route (Phase 3)
  * the brain's survivor tracks with their 3-sigma covariance ellipses, which
    visibly shrink as sightings fuse (Phase 2)
  * delivery queues as dashed lines, battery rings, failsafe labels (Phase 4)
  * faint ground truth -- where the people really are -- so you can see what the
    brain has and hasn't found yet (press G to hide it for a "sponsor" view)

    python visualize.py                    # calm, 2x speed
    python visualize.py drone_loss --speed 4
    python visualize.py storm --seed 3
    python visualize.py --snapshot shot.png --at 25    # headless still
    python visualize.py dense --gif mission.gif         # export an animation

Keys:  space pause | 1 2 3 disable a drone (or click it) | L cut/restore link
       up/down wind | [ ] battery drain | R recall | A abort | F speed
       P policy (rule / revisit) | G ground truth | N new mission | S next scenario
Requires matplotlib (pip install matplotlib). The brain itself needs nothing.
"""

import argparse
import math

import config
import scenarios
from swarm import Swarm
from brain.policy import RuleBasedPolicy, RevisitPolicy

# ---- palette (matches the sponsor demo) -----------------------------------
BG, MAP, PANEL = "#080C12", "#0B1119", "#0C131C"
INK, INK2, INK3 = "#E6EEF4", "#8FA3B5", "#5B6E7E"
ACCENT, FOUND, SAVED, DANGER, WARN = "#2DD4BF", "#F5A524", "#34D399", "#F0503C", "#F5A524"
DRONE_COLORS = {"D1": "#4EA8FF", "D2": "#F472B6", "D3": "#A78BFA"}
STATE_LABEL = {"SWEEP": "SEARCHING", "DELIVER": "DELIVERING", "DROP": "DROPPING",
               "RTH": "RETURNING", "LANDED": "LANDED", "DEAD": "OFFLINE"}
STATE_COLOR = {"SWEEP": "#4EA8FF", "DELIVER": FOUND, "DROP": FOUND,
               "RTH": WARN, "LANDED": INK2, "DEAD": DANGER}
SPEEDS = [1, 2, 4, 8]
PKT_T = 0.45                       # seconds a mesh packet takes to cross the map (display)
KCOL = {"HB": "#6D8193", "SYNC": "#4F8FA3", "COV": "#35A194", "SIGHT": FOUND, "CONFIRM": "#F7C548",
        "MERGE": "#C79BF2", "BID": "#7FB3FF", "AWARD": ACCENT, "DROP": SAVED, "FS": "#FF8A3D",
        "RTB": "#9FB2C3", "LOST": DANGER, "LEADER": INK, "PLAN": "#A78BFA", "CMD": "#FF5C8A",
        "LINK": DANGER}
BIG_MSG = {"SIGHT", "CONFIRM", "AWARD", "DROP", "LOST", "PLAN", "FS", "CMD", "LINK", "MERGE",
           "LEADER", "RTB"}


def cov_ellipse(sxx, syy, sxy, k=3.0):
    """2x2 covariance -> (width, height, angle_deg) of its k-sigma ellipse."""
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, (sxx - syy) ** 2 / 4.0 + sxy * sxy))
    l1, l2 = tr / 2.0 + disc, max(tr / 2.0 - disc, 1e-9)
    ang = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
    return 2 * k * math.sqrt(l1), 2 * k * math.sqrt(l2), ang


class LiveSim:
    """Owns the real world + swarm and the operator controls."""

    def __init__(self, scenario="calm", seed=0, speed=2, policy="rule"):
        self.names = list(scenarios.SCENARIOS)
        self.scenario, self.seed, self.speed = scenario, seed, speed
        self.policy_name = policy
        self.paused, self.show_truth, self.acc = False, True, 0.0
        self.new_mission()

    def new_mission(self):
        self.world, kills = scenarios.build(self.scenario, seed=self.seed)
        pol = RevisitPolicy() if self.policy_name == "revisit" else RuleBasedPolicy()
        self.swarm = Swarm(self.world, kill_events=kills, policy=pol)
        self.acc = 0.0

    def advance(self, real_dt):
        if self.paused or self.swarm.ended:
            return
        self.acc += real_dt * self.speed
        while self.acc >= config.DT and not self.swarm.ended:
            self.swarm.step(config.DT)
            self.acc -= config.DT

    def run_to(self, t):
        while self.world.t < t and not self.swarm.ended:
            self.swarm.step(config.DT)

    # --- operator actions -------------------------------------------
    def key(self, k):
        w = self.world
        if k == " ":
            self.paused = not self.paused
        elif k in ("1", "2", "3"):
            self.swarm._kill(f"D{k}")
        elif k in ("l", "L"):
            w.comms = not w.comms
            w._log("link", "GCS link restored" if w.comms else "GCS link cut by operator")
        elif k == "up":
            w.wind = min(1.0, round(w.wind + 0.1, 2))
            w._log("wind", f"wind set to {w.wind:.1f}")
        elif k == "down":
            w.wind = max(0.0, round(w.wind - 0.1, 2))
            w._log("wind", f"wind set to {w.wind:.1f}")
        elif k == "]":
            w.batt_mult = min(3.0, round(w.batt_mult * 1.25, 2))
            w._log("battery", f"drain x{w.batt_mult:.2f}")
        elif k == "[":
            w.batt_mult = max(0.5, round(w.batt_mult / 1.25, 2))
            w._log("battery", f"drain x{w.batt_mult:.2f}")
        elif k in ("r", "R"):
            self.swarm.recall()
        elif k in ("a", "A"):
            self.swarm.abort()
        elif k in ("f", "F"):
            self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)] \
                if self.speed in SPEEDS else 1
        elif k in ("p", "P"):
            self.policy_name = "revisit" if self.policy_name == "rule" else "rule"
            self.swarm.policy = RevisitPolicy() if self.policy_name == "revisit" else RuleBasedPolicy()
            w._log("policy", f"policy -> {self.policy_name}")
        elif k in ("g", "G"):
            self.show_truth = not self.show_truth
        elif k in ("n", "N"):
            self.seed += 1
            self.new_mission()
        elif k in ("s", "S"):
            self.scenario = self.names[(self.names.index(self.scenario) + 1) % len(self.names)]
            self.new_mission()

    def click(self, x, y):
        best, bd = None, 14.0
        for d in self.world.drones:
            if d.flying:
                dd = math.hypot(d.x - x, d.y - y)
                if dd < bd:
                    best, bd = d, dd
        if best:
            self.swarm._kill(best.id)


class Renderer:
    def __init__(self, sim, plt):
        from matplotlib.colors import ListedColormap
        self.sim, self.plt = sim, plt
        self.fig = plt.figure(figsize=(13.5, 7.6), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Rescue Swarm -- live brain")
        except Exception:
            pass
        W, H, G = config.WORLD_W, config.WORLD_H, config.GRID_N
        ax = self.ax = self.fig.add_axes([0.015, 0.035, 0.55, 0.93])
        ax.set_facecolor(MAP)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)             # y grows downward, pad at the bottom
        ax.set_aspect("equal")
        ax.tick_params(colors=INK3, labelsize=7)
        for s in ax.spines.values():
            s.set_color("#1D2A38")
        self.cov = ax.imshow([[0] * G for _ in range(G)], extent=(0, W, H, 0),
                             cmap=ListedColormap(["#04070b", "#0f2626"]),
                             vmin=0, vmax=1, origin="upper", zorder=0,
                             interpolation="nearest")
        from matplotlib.patches import Rectangle
        hx, hy = config.HOME
        ax.add_patch(Rectangle((hx - 14, hy - 9), 28, 18, fill=False, ec=ACCENT,
                               lw=1.2, ls="--", zorder=2))
        ax.text(hx, hy + 12, "PAD", color=ACCENT, ha="center", va="top",
                fontsize=7, family="monospace", zorder=2)
        self.dyn = []                 # artists rebuilt each frame
        pax = self.pax = self.fig.add_axes([0.585, 0.035, 0.40, 0.93])
        pax.set_facecolor(PANEL)
        pax.set_xticks([])
        pax.set_yticks([])
        for s in pax.spines.values():
            s.set_color("#1D2A38")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_key(self, ev):
        if ev.key:
            self.sim.key(ev.key)

    def _on_click(self, ev):
        if ev.inaxes is self.ax and ev.xdata is not None:
            self.sim.click(ev.xdata, ev.ydata)

    def draw(self):
        from matplotlib.patches import Ellipse, Circle, Polygon, Wedge
        sim, w, sw, ax = self.sim, self.sim.world, self.sim.swarm, self.ax
        for a in self.dyn:
            a.remove()
        self.dyn = []
        add = lambda a: (self.dyn.append(a), a)[1]
        G = config.GRID_N
        self.cov.set_data([[1 if sw.coverage.swept[gy * G + gx] else 0
                            for gx in range(G)] for gy in range(G)])

        # ground truth (what the brain doesn't directly see)
        if sim.show_truth:
            for s in w.survivors:
                mk = "s" if s.is_dummy else "o"
                add(ax.scatter([s.x], [s.y], s=46, marker=mk, facecolors="none",
                               edgecolors=SAVED if s.served else INK3,
                               linewidths=0.9, alpha=0.55 if not s.served else 0.9,
                               zorder=3))

        # brain's belief: survivor tracks + covariance ellipses
        for t in sw.registry.tracks:
            wdt, hgt, ang = cov_ellipse(t.sxx, t.syy, t.sxy)
            col = SAVED if t.delivered else (FOUND if t.confirmed else INK2)
            add(ax.add_patch(Ellipse((t.x, t.y), max(wdt, 2), max(hgt, 2), angle=ang,
                                     fc=col, alpha=0.18, ec=col, lw=0.8, zorder=4)))
            add(ax.scatter([t.x], [t.y], s=14 if not t.confirmed else 22,
                           color=col, zorder=5))
            add(ax.text(t.x + 5, t.y - 4, t.id, color=col, fontsize=7,
                        family="monospace", zorder=5))

        for d in w.drones:
            c = DRONE_COLORS.get(d.id, INK)
            if d.state == "DEAD":
                add(ax.scatter([d.x], [d.y], marker="x", s=70, color=DANGER,
                               linewidths=2, zorder=7))
                tag = (f"{d.id} LOST" if d.id in sw.mesh.lost else
                       f"{d.id} no HB {w.t - sw.mesh.last_hb[d.id]:.1f}s")
                add(ax.text(d.x, d.y - 9, tag, color=DANGER, fontsize=7,
                            ha="center", family="monospace", zorder=7))
                continue
            # planned route (remaining)
            rest = d.route[d.route_i:] if d.state == "SWEEP" else []
            if rest:
                xs = [d.x] + [p[0] for p in rest]
                ys = [d.y] + [p[1] for p in rest]
                add(ax.plot(xs, ys, color=c, lw=0.7, ls=(0, (2, 3)), alpha=0.35,
                            zorder=2)[0])
            # trail
            if len(d.trail) > 1:
                add(ax.plot([p[0] for p in d.trail], [p[1] for p in d.trail],
                            color=c, lw=1.4, alpha=0.55, zorder=5)[0])
            # delivery queue
            if d.queue:
                pts = [(d.x, d.y)]
                for tid in d.queue:
                    t = sw.registry.get(tid)
                    if t:
                        pts.append((t.x, t.y))
                add(ax.plot([p[0] for p in pts], [p[1] for p in pts], color=FOUND,
                            lw=1.0, ls=(0, (3, 2)), alpha=0.8, zorder=5)[0])
            # sensing footprint
            if d.flying:
                add(ax.add_patch(Circle((d.x, d.y), w.detect_radius(), fc=c,
                                        alpha=0.06, ec=c, lw=0.6, zorder=3)))
            # body
            ang = math.atan2(d.hy, d.hx)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = [(9, 0), (-6, 5), (-3, 0), (-6, -5)]
            poly = [(d.x + px * ca - py * sa, d.y + px * sa + py * ca) for px, py in pts]
            add(ax.add_patch(Polygon(poly, closed=True, fc=c if d.flying else INK3,
                                     ec="none", zorder=8)))
            # battery ring
            bc = SAVED if d.battery >= 50 else (WARN if d.battery >= 25 else DANGER)
            add(ax.add_patch(Wedge((d.x, d.y), 12.5, 90 - 3.6 * d.battery, 90,
                                   width=1.8, color=bc, zorder=8)))
            add(ax.text(d.x, d.y - 16, d.id, color=INK, fontsize=7.5, ha="center",
                        family="monospace", weight="bold", zorder=9))

        # mesh: links between drones the swarm believes are up, + packets in flight
        hx0, hy0 = config.HOME
        gcs = (hx0 + 27.4, hy0 - 5.2)
        up = [d for d in w.drones if d.state != "DEAD" and d.id not in sw.mesh.lost]
        node = {d.id: (d.x, d.y) for d in w.drones}
        node["GCS"] = gcs
        for i in range(len(up)):
            for j in range(i + 1, len(up)):
                add(ax.plot([up[i].x, up[j].x], [up[i].y, up[j].y], color="#7DB9FF",
                            lw=0.7, ls=(0, (2, 4)), alpha=0.45, zorder=6)[0])
        for d in up:
            add(ax.plot([d.x, gcs[0]], [d.y, gcs[1]], color=SAVED if w.comms else DANGER,
                        lw=0.7, ls=(0, (2, 4)), alpha=0.45, zorder=6)[0])
        for ms in reversed(sw.mesh.log):
            age = w.t - ms[0]
            if age > PKT_T:
                break
            src = node.get(ms[1])
            if not src:
                continue
            dsts = [d.id for d in up if d.id != ms[1]] if ms[2] == "ALL" else [ms[2]]
            if ms[2] == "ALL" and ms[1] != "GCS" and ms[6]:
                dsts.append("GCS")
            col = KCOL.get(ms[3], INK)
            for did in dsts:
                dst = node.get(did)
                if dst:
                    f = age / PKT_T
                    add(ax.scatter([src[0] + (dst[0] - src[0]) * f], [src[1] + (dst[1] - src[1]) * f],
                                   s=30 if ms[3] in BIG_MSG else 10, color=col, zorder=9,
                                   edgecolors="none"))

        # wind arrow
        if w.wind > 0.03:
            from sim.world import WIND_DIR
            L = 14 + 30 * w.wind
            add(ax.annotate("", xy=(290 + WIND_DIR[0] * L / 2, 22 + WIND_DIR[1] * L / 2),
                            xytext=(290 - WIND_DIR[0] * L / 2, 22 - WIND_DIR[1] * L / 2),
                            arrowprops=dict(arrowstyle="->", color="#4EA8FF", lw=1.6),
                            zorder=9))
            add(ax.text(290, 44, f"wind {w.wind:.1f}", color="#4EA8FF", fontsize=7,
                        ha="center", family="monospace", zorder=9))
        if not w.comms:
            add(ax.text(8, 12, "GCS LINK LOST -- swarm autonomous", color=DANGER,
                        fontsize=8, family="monospace", weight="bold", zorder=9,
                        bbox=dict(fc="#2a0b08", ec=DANGER, lw=0.8)))
        if sim.paused:
            add(ax.text(config.WORLD_W / 2, 20, "PAUSED", color=INK, fontsize=11,
                        ha="center", family="monospace", weight="bold", zorder=9))
        if sw.ended:
            m = sw.metrics()
            win = m["outcome"] == "success"
            add(ax.text(config.WORLD_W / 2, config.WORLD_H / 2,
                        ("ALL SURVIVORS RESCUED" if win else "MISSION ENDED") +
                        f"\n{m['rescued']}/{m['total']} rescued  in {m['time']:.0f}s\n"
                        f"coverage {m['coverage']}%  drones {m['drones_alive']}/{m['drones_total']}"
                        "\n\npress N for a new mission",
                        color=SAVED if win else WARN, ha="center", va="center",
                        fontsize=12, family="monospace", weight="bold", zorder=10,
                        bbox=dict(fc=PANEL, ec=SAVED if win else WARN, lw=1.2,
                                  boxstyle="round,pad=0.8")))
        self._panel()

    def _panel(self):
        sim, w, sw, pax = self.sim, self.sim.world, self.sim.swarm, self.pax
        m = sw.metrics()
        T = lambda x, y, s, **k: self.dyn.append(pax.text(
            x, y, s, transform=pax.transAxes, family="monospace",
            va="top", **{"fontsize": 8.5, "color": INK2, **k}))
        T(0.03, 0.985, "RESCUE SWARM", fontsize=13, color=INK, weight="bold")
        T(0.40, 0.975, f"live brain · {sim.scenario} · seed {sim.seed}", fontsize=8, color=INK3)
        stats = [("TIME", f"{m['time']:.0f}s", INK), ("FOUND", f"{m['found']}/{m['total']}", ACCENT),
                 ("RESCUED", f"{m['rescued']}/{m['total']}", SAVED),
                 ("COVER", f"{m['coverage']}%", INK),
                 ("DRONES", f"{m['drones_alive']}/{m['drones_total']}",
                  INK if m["drones_alive"] == m["drones_total"] else WARN)]
        for i, (k, v, c) in enumerate(stats):
            T(0.03 + i * 0.195, 0.925, k, fontsize=7, color=INK3)
            T(0.03 + i * 0.195, 0.900, v, fontsize=12, color=c, weight="bold")
        y = 0.835
        for d in w.drones:
            c = DRONE_COLORS.get(d.id, INK)
            T(0.03, y, d.id, fontsize=10, color=c, weight="bold")
            T(0.12, y, STATE_LABEL.get(d.state, d.state), fontsize=8.5,
              color=STATE_COLOR.get(d.state, INK2), weight="bold")
            T(0.40, y, f"bat {d.battery:5.1f}%  kits {d.kits}", fontsize=8.5, color=INK2)
            q = ",".join(d.queue) if d.queue else "-"
            T(0.76, y, f"q {q}", fontsize=8, color=FOUND if d.queue else INK3)
            T(0.12, y - 0.032, (d.failsafe or d.act)[:52], fontsize=8,
              color=WARN if d.failsafe else INK3)
            y -= 0.085
        cond = (f"wind {w.wind:.1f}   drain x{w.batt_mult:.2f}   link "
                f"{'UP' if w.comms else 'LOST'}   policy {sim.policy_name}   {sim.speed}x")
        T(0.03, y + 0.01, cond, fontsize=8, color=INK if w.comms else DANGER)
        log = sw.mesh.log
        recent = sum(ms[5] for ms in log if ms[0] > w.t - 5) / 5 / 1024
        T(0.03, y - 0.035, f"MESH TRAFFIC   {len(log)} msgs · {recent:.2f} kB/s · "
                           f"leader {sw.mesh.leader}", fontsize=7.5, color=INK3, weight="bold")
        yy = y - 0.07
        shown = [ms for ms in log if ms[3] not in ("HB", "SYNC", "COV")][-8:][::-1]
        for ms in shown:
            T(0.03, yy, f"{ms[0]:5.1f}s", fontsize=7.6, color=INK3)
            T(0.15, yy, f"{ms[1]}→{'all' if ms[2] == 'ALL' else ms[2]}", fontsize=7.6, color=INK2)
            T(0.29, yy, ms[3], fontsize=7.6, color=KCOL.get(ms[3], INK2), weight="bold")
            T(0.42, yy, ms[4][:40], fontsize=7.6, color=INK2)
            yy -= 0.029
        T(0.03, yy - 0.012, "MISSION LOG", fontsize=7.5, color=INK3, weight="bold")
        kind_col = {"rescue": SAVED, "loss": DANGER, "safety": WARN, "failsafe": WARN,
                    "task": ACCENT, "done": SAVED, "land": INK2}
        yy -= 0.045
        for (t, kind, msg) in w.events[-4:][::-1]:
            T(0.03, yy, f"{t:5.1f}s", fontsize=7.6, color=INK3)
            T(0.15, yy, msg[:58], fontsize=7.6, color=kind_col.get(kind, INK2))
            yy -= 0.029
        T(0.03, 0.06, "space pause · 1/2/3 or click: disable drone · L link · ↑↓ wind · [ ] drain",
          fontsize=7.2, color=INK3)
        T(0.03, 0.032, "R recall · A abort · F speed · P policy · G truth · N new · S scenario",
          fontsize=7.2, color=INK3)


def main():
    ap = argparse.ArgumentParser(description="Live simulator of the Rescue Swarm brain")
    ap.add_argument("scenario", nargs="?", default="calm", choices=list(scenarios.SCENARIOS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=int, default=2)
    ap.add_argument("--policy", choices=["rule", "revisit"], default="rule")
    ap.add_argument("--snapshot", help="save a still PNG instead of opening a window")
    ap.add_argument("--at", type=float, default=25.0, help="sim time for --snapshot")
    ap.add_argument("--gif", help="export an animated GIF of the whole mission")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    import matplotlib
    if args.snapshot or args.gif:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = LiveSim(args.scenario, args.seed, args.speed, args.policy)
    r = Renderer(sim, plt)

    if args.snapshot:
        sim.run_to(args.at)
        r.draw()
        r.fig.savefig(args.snapshot, dpi=110, facecolor=BG)
        print(f"saved {args.snapshot} at t={sim.world.t:.1f}s  {sim.swarm.metrics()}")
        return

    from matplotlib.animation import FuncAnimation
    interval = 1000 / args.fps

    def update(_):
        sim.advance(interval / 1000.0)
        r.draw()
        return []

    if args.gif:
        from matplotlib.animation import PillowWriter
        frames, sim.speed = [], max(sim.speed, 4)
        n = 0
        while not sim.swarm.ended and n < 3000:       # count frames needed
            n += 1
            sim.advance(interval / 1000.0)
        sim.new_mission()
        anim = FuncAnimation(r.fig, update, frames=n + args.fps * 2, interval=interval)
        anim.save(args.gif, writer=PillowWriter(fps=args.fps), dpi=70)
        print(f"saved {args.gif} ({n} frames)")
        return

    anim = FuncAnimation(r.fig, update, interval=interval, cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
