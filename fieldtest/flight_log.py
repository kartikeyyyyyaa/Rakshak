"""Read an ArduPilot log and print the numbers config.py should use.

    python -m fieldtest.flight_log 00000001.BIN [--capacity-mah 5200]
    python -m fieldtest.flight_log flight.tlog

Works on DataFlash .BIN (from the SD card / MAVFTP) and on telemetry .tlog
(Mission Planner / QGC / our fly.py). Several files at once are fine (one per
drone); each gets its own block.

It measures, from the flight itself:
  * airborne time, battery used, battery drain %/s while flying -> DRAIN_BASE
    (and split by hover / cruise / climb / descend, from current if logged)
  * climb and descent rates, and the time each mission leg costs:
    cruise -> confirm height, confirm -> release, release -> cruise, landing
    -> DESCEND_TO_CONFIRM_S, DESCEND_TO_RELEASE_S, CLIMB_AFTER_DROP_S, LAND_S
  * cruise speed actually held                                -> SPEED
  * GPS health (sats, HDOP), vibration and clipping, mode changes, failsafes
"""

import argparse
import math
import os

import config
from fieldtest.common import pct, write_outputs


def _bin_samples(m):
    s = dict(alt=[], spd=[], bat=[], cur=[], mah=[], volt=[], gps=[], vibe=[], modes=[], msgs=[],
             armed=[])
    gs = {}
    while True:
        x = m.recv_match()
        if x is None:
            break
        t = x.get_type()
        if t in ("FMT", "FMTU", "UNIT", "MULT", "PARM"):
            continue
        ts = getattr(x, "TimeUS", None)
        if ts is None:
            continue
        ts *= 1e-6
        if t == "POS":
            s["alt"].append((ts, x.RelHomeAlt))
        elif t == "GPS" and getattr(x, "I", 0) == 0:
            s["spd"].append((ts, x.Spd, getattr(x, "VZ", 0.0)))
            s["gps"].append((ts, x.NSats, x.HDop, x.Status))
        elif t == "BAT" and getattr(x, "Inst", 0) == 0:
            s["bat"].append((ts, getattr(x, "RemPct", None)))
            s["cur"].append((ts, x.Curr))
            s["mah"].append((ts, x.CurrTot))
            s["volt"].append((ts, x.Volt))
        elif t == "VIBE":
            s["vibe"].append((ts, max(x.VibeX, x.VibeY, x.VibeZ), x.Clip))
        elif t == "MODE":
            s["modes"].append((ts, getattr(x, "Mode", x.ModeNum)))
        elif t in ("MSG", "ERR"):
            s["msgs"].append((ts, getattr(x, "Message", None) or f"ERR sub {x.Subsys} code {x.ECode}"))
        elif t == "ARM":
            s["armed"].append((ts, bool(x.ArmState)))
    return s


def _tlog_samples(m):
    s = dict(alt=[], spd=[], bat=[], cur=[], mah=[], volt=[], gps=[], vibe=[], modes=[], msgs=[],
             armed=[])
    last_mode, last_arm, have_bs = None, None, False
    while True:
        x = m.recv_match()
        if x is None:
            break
        t = x.get_type()
        ts = getattr(x, "_timestamp", None)
        if ts is None or t == "BAD_DATA":
            continue
        if t == "GLOBAL_POSITION_INT":
            s["alt"].append((ts, x.relative_alt / 1000.0))
            s["spd"].append((ts, math.hypot(x.vx, x.vy) / 100.0, x.vz / 100.0))
        elif t == "BATTERY_STATUS" and x.id == 0:
            have_bs = True
            s["bat"].append((ts, x.battery_remaining if x.battery_remaining >= 0 else None))
            s["cur"].append((ts, x.current_battery / 100.0 if x.current_battery >= 0 else None))
            s["mah"].append((ts, x.current_consumed if x.current_consumed >= 0 else None))
        elif t == "SYS_STATUS":
            s["volt"].append((ts, x.voltage_battery / 1000.0))
            if not have_bs:
                s["bat"].append((ts, x.battery_remaining if x.battery_remaining >= 0 else None))
        elif t == "GPS_RAW_INT":
            s["gps"].append((ts, x.satellites_visible, x.eph / 100.0, x.fix_type))
        elif t == "VIBRATION":
            s["vibe"].append((ts, max(x.vibration_x, x.vibration_y, x.vibration_z),
                              x.clipping_0 + x.clipping_1 + x.clipping_2))
        elif t == "HEARTBEAT" and x.type != 6:          # skip GCS heartbeats
            mode = m.flightmode
            armed = bool(x.base_mode & 128)
            if mode != last_mode:
                s["modes"].append((ts, mode))
                last_mode = mode
            if armed != last_arm:
                s["armed"].append((ts, armed))
                last_arm = armed
        elif t == "STATUSTEXT":
            s["msgs"].append((ts, x.text))
    return s


def load(path):
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(path)
    ext = os.path.splitext(path)[1].lower()
    s = _bin_samples(m) if ext in (".bin", ".log") else _tlog_samples(m)
    t0 = min([v[0][0] for v in s.values() if v] or [0.0])
    for k, v in s.items():                     # time from log start
        s[k] = [(a[0] - t0,) + tuple(a[1:]) for a in v]
    return s


def _interp(series, t):
    """Value of a (t, v) series at time t (step-hold)."""
    lo, hi = 0, len(series) - 1
    if hi < 0:
        return None
    if t <= series[0][0]:
        return series[0][1]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if series[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    return series[lo][1]


def airborne(alt, thresh=1.0):
    """[(t_takeoff, t_land)] from the relative-altitude trace."""
    out, start = [], None
    for t, a in alt:
        if a is None:
            continue
        if start is None and a > thresh:
            start = t
        elif start is not None and a < thresh * 0.5:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, alt[-1][0]))
    return [(a, b) for a, b in out if b - a > 5.0]


def phase(spd, vz):
    if vz is not None and vz < -0.5:
        return "climb"           # NED: negative vz = up
    if vz is not None and vz > 0.5:
        return "descend"
    if spd is not None and spd > 3.0:
        return "cruise"
    if spd is not None and spd < 1.0:
        return "hover"
    return "transition"


def speed_sweep(samples, min_n=15):
    """Current vs speed in level cruise, 1 m/s bins. With passes flown at
    several speeds this finds the best-range speed (least amps per m/s, i.e.
    least charge per metre) from the drone's own current sensor."""
    bins = {}
    for v, c in samples:
        if c is None or c <= 0 or v < 3.0:
            continue
        bins.setdefault(int(round(v)), []).append(c)
    rows = [dict(speed=k, n=len(cs), amps=round(sum(cs) / len(cs), 2),
                 mah_per_km=round(sum(cs) / len(cs) / k * 1000 / 3.6, 1))
            for k, cs in sorted(bins.items()) if len(cs) >= min_n]
    if len(rows) < 3:
        return None
    b = min(rows, key=lambda r: r["mah_per_km"])
    edge = b["speed"] in (rows[0]["speed"], rows[-1]["speed"])
    return dict(bins=rows, best_range_speed=b["speed"], at_edge=edge,
                note=("best is at the edge of the speeds flown: fly faster/slower passes too"
                      if edge else "best-range speed inside the speeds flown"))


def leg_time(alt, frm, to, tol=1.5, hold_s=None):
    """Measured durations of every pass from height `frm` to `to`: the clock
    starts when the drone last leaves the `frm` band and stops when it
    reaches `to`. A pass that turns back by more than `tol` is discarded, so
    a climb back up or a long loiter at another height never counts.
    The pass only counts if the drone then stays near `to` for `hold_s`
    (default 2 s, altitude steady within 0.8 m; 0 for the landing leg), so a landing that sweeps through
    15 m is not mistaken for a descent to the confirm height.
    The start must be a real stop: at least 1.5 s inside the `frm` band.
    Returns a list of seconds."""
    if hold_s is None:
        hold_s = 0.0 if to < 1.0 else 2.0
    out, t_start, ext, t_in = [], None, None, None
    pend = None                                  # (duration, t_arrived) awaiting the hold check
    down = to < frm
    for t, a in alt:
        if a is None:
            continue
        if pend is not None:
            if abs(a - pend[2]) > 0.8:
                pend = None                      # moved on without stopping there
            elif t - pend[1] >= hold_s:
                out.append(pend[0])
                pend = None
        if abs(a - frm) <= tol:
            if t_in is None:
                t_in = t
                t_start = t
            if abs(a - frm) <= 0.5:              # clock starts at the last moment AT the height
                t_start = t
            ext = a
            continue
        if t_in is not None:                     # first sample after leaving the band
            if t_start is not None and t_start - t_in < 1.5:
                t_start = None                   # only passed through `frm` (e.g. takeoff)
            t_in = None
        if t_start is None:
            continue
        if (down and a > frm + tol) or (not down and a < frm - tol):
            t_start = None                       # went the wrong way out of the band
            continue
        ext = min(ext, a) if down else max(ext, a)
        if (down and a > ext + tol) or (not down and a < ext - tol):
            t_start = None                       # turned back before arriving
            continue
        if (down and a <= to + tol * 0.33) or (not down and a >= to - tol * 0.33):
            if hold_s <= 0:
                out.append(t - t_start)
            else:
                pend = (t - t_start, t, a)
            t_start = None
    if pend is not None and alt and alt[-1][0] - pend[1] >= hold_s:
        out.append(pend[0])
    return [d for d in out if d > 0.5]


def cruise_alt(s, flights):
    """The height the drone actually cruised at (each drone flies its own
    altitude layer): the most common whole-metre height while moving > 3 m/s."""
    hist = {}
    for t, spd, vz in s["spd"]:
        if spd is None or spd <= 3.0 or not any(a <= t <= b for a, b in flights):
            continue
        a = _interp(s["alt"], t)
        if a is not None and a > 5:
            k = int(round(a))
            hist[k] = hist.get(k, 0) + 1
    return float(max(hist, key=hist.get)) if hist else None


def analyse(path, capacity_mah=None):
    s = load(path)
    flights = airborne(s["alt"])
    fly_s = sum(b - a for a, b in flights)
    res = dict(file=os.path.basename(path), flights=[dict(takeoff_s=round(a, 1), land_s=round(b, 1),
                                                            minutes=round((b - a) / 60, 2))
                                                       for a, b in flights],
               airborne_s=round(fly_s, 1))

    # battery
    def used_pct(a, b):
        if capacity_mah and s["mah"]:
            ma, mb = _interp(s["mah"], a), _interp(s["mah"], b)
            if ma is not None and mb is not None:
                return 100.0 * (mb - ma) / capacity_mah
        pa, pb = _interp(s["bat"], a), _interp(s["bat"], b)
        if pa is not None and pb is not None:
            return pa - pb
        return None
    used = [used_pct(a, b) for a, b in flights]
    used = [u for u in used if u is not None]
    if used and fly_s > 0:
        rate = sum(used) / fly_s
        res["battery"] = dict(used_pct=round(sum(used), 1), drain_pct_per_s=round(rate, 4),
                              config_DRAIN_BASE=config.DRAIN_BASE,
                              endurance_min_to_20pct=round(80.0 / rate / 60, 1) if rate > 0 else None,
                              source="mAh / capacity" if capacity_mah and s["mah"] else "RemPct")
        if rate <= 0.0:
            res["battery"]["note"] = "battery % did not fall: is the current sensor configured?"
    volts = [v for _, v in s["volt"] if v]
    if volts:
        res.setdefault("battery", {})["volt_min"] = round(min(volts), 2)

    # phases: speed, current per phase
    ph = {}
    level = []                                   # (speed, current) in level cruise
    for t, spd, vz in s["spd"]:
        if not any(a <= t <= b for a, b in flights):
            continue
        p = phase(spd, vz)
        d = ph.setdefault(p, dict(n=0, spd=[], cur=[]))
        d["n"] += 1
        d["spd"].append(spd)
        c = _interp(s["cur"], t)
        if c is not None:
            d["cur"].append(c)
            if p == "cruise" and (vz is None or abs(vz) < 0.3):
                level.append((spd, c))
    sweep = speed_sweep(level)
    if sweep:
        res["speed_sweep"] = sweep
    phases = {}
    for p, d in ph.items():
        row = dict(share_pct=round(100.0 * d["n"] / max(1, sum(x["n"] for x in ph.values())), 1),
                   mean_speed=round(sum(d["spd"]) / len(d["spd"]), 2))
        if d["cur"] and any(c > 0 for c in d["cur"]):
            amps = sum(d["cur"]) / len(d["cur"])
            row["mean_current_a"] = round(amps, 2)
            if capacity_mah:
                row["drain_pct_per_s"] = round(amps * 1000 / 3600 / capacity_mah * 100, 4)
        phases[p] = row
    res["phases"] = phases
    if "cruise" in ph:
        sp = ph["cruise"]["spd"]
        res["cruise_speed"] = dict(median=round(pct(sp, 50), 2), p90=round(pct(sp, 90), 2),
                                   config_SPEED=config.SPEED)

    # vertical rates and mission legs
    climbs = [-vz for t, _, vz in s["spd"] if vz is not None and vz < -0.5]
    descs = [vz for t, _, vz in s["spd"] if vz is not None and vz > 0.5]
    vr = {}
    if climbs:
        vr["climb_mps"] = round(pct(climbs, 50), 2)
    if descs:
        vr["descent_mps"] = round(pct(descs, 50), 2)
    res["vertical"] = vr
    cruise = cruise_alt(s, flights) or config.SCOUT_ALT
    res["cruise_alt_m"] = cruise
    legs = {
        "DESCEND_TO_CONFIRM_S": (cruise, config.CONFIRM_ALT),
        "DESCEND_TO_RELEASE_S": (config.CONFIRM_ALT, config.RELEASE_ALT),
        "CLIMB_AFTER_DROP_S": (config.RELEASE_ALT, cruise),
        "LAND_S": (cruise, 0.3),
    }
    out = {}
    for key, (a, b) in legs.items():
        meas = leg_time(s["alt"], a, b)
        row = dict(from_m=a, to_m=b, config_now=getattr(config, key, None))
        if meas:
            row["measured_s"] = round(pct(meas, 50), 1)
            row["n"] = len(meas)
        rate = vr.get("descent_mps") if b < a else vr.get("climb_mps")
        if rate:
            row["from_rates_s"] = round(abs(a - b) / rate, 1)
        out[key] = row
    res["legs"] = out

    # health
    if s["gps"]:
        sats = [g[1] for g in s["gps"] if g[3] and g[3] >= 3]
        hd = [g[2] for g in s["gps"] if g[3] and g[3] >= 3]
        res["gps"] = dict(min_sats=min(sats) if sats else None,
                          max_hdop=round(max(hd), 2) if hd else None)
    if s["vibe"]:
        res["vibration"] = dict(max=round(max(v[1] for v in s["vibe"]), 1),
                                p95=round(pct([v[1] for v in s["vibe"]], 95), 1),
                                clips=max(v[2] for v in s["vibe"]))
    res["modes"] = [dict(t=round(t, 1), mode=m) for t, m in s["modes"]]
    bad = ("failsafe", "fence", "ekf", "crash", "error", "bad", "fail", "lost", "low")
    benign = ("complete", "alignment", "new fence", "requires position", "using gps")
    seen, warns = set(), []
    for t, m in s["msgs"]:
        low = (m or "").lower()
        if not m or not any(w in low for w in bad) or any(b in low for b in benign):
            continue
        if not any(a - 10 <= t <= b + 10 for a, b in flights) or m in seen:
            continue
        seen.add(m)
        warns.append(dict(t=round(t, 1), text=m))
    res["warnings"] = warns[:40]
    res["advice"] = advice(res)
    return res


def advice(r):
    out = []
    b = r.get("battery", {})
    if b.get("drain_pct_per_s"):
        out.append(f"DRAIN_BASE = {b['drain_pct_per_s']:.3f}  # measured, {b['source']} "
                   f"(now {config.DRAIN_BASE})")
    for k, v in r.get("legs", {}).items():
        val = v.get("measured_s", v.get("from_rates_s"))
        how = "measured" if "measured_s" in v else "from climb/descent rate"
        if (k == "CLIMB_AFTER_DROP_S" and "measured_s" in v and v.get("from_rates_s")
                and v["measured_s"] > 1.5 * v["from_rates_s"]):
            # ArduPilot creeps up the last few metres while already flying the next
            # leg; that tail is travel time, not time lost to the climb
            val, how = v["from_rates_s"], (f"from climb rate; measured {v['measured_s']} s "
                                           f"includes the slow last metres flown while cruising")
        if val is not None:
            out.append(f"{k} = {val}  # {how} (now {v['config_now']})")
    cs = r.get("cruise_speed")
    if cs:
        out.append(f"SPEED = {cs['median']}  # median cruise ground speed (now {config.SPEED})")
    sw = r.get("speed_sweep")
    if sw:
        out.append(f"best-range speed {sw['best_range_speed']} m/s from the speed sweep ({sw['note']}): "
                   f"python tools/fc_setup.py --speed {sw['best_range_speed']} --write")
    v = r.get("vibration")
    if v and (v["max"] > 30 or v["clips"] > 0):
        out.append(f"WARNING vibration max {v['max']} m/s/s, {v['clips']} clips: fix mounting "
                   f"before trusting position/geotags (keep below 30, 0 clips).")
    g = r.get("gps")
    if g and g.get("max_hdop") and g["max_hdop"] > 1.5:
        out.append(f"WARNING HDOP reached {g['max_hdop']}: geotag error will grow.")
    return out


def markdown(results):
    L = ["# Flight log analysis", ""]
    for r in results:
        L += [f"## {r['file']}", "",
              f"Airborne {r['airborne_s']} s in {len(r['flights'])} flight(s); cruise height "
              f"{r.get('cruise_alt_m')} m."]
        b = r.get("battery")
        if b and "drain_pct_per_s" in b:
            L.append(f"Battery used {b['used_pct']} % ({b['source']}), {b['drain_pct_per_s']} %/s "
                     f"while flying; about {b['endurance_min_to_20pct']} min to 20 %. "
                     f"Lowest voltage {b.get('volt_min')} V.")
        if r.get("phases"):
            L += ["", "| phase | share % | mean speed m/s | mean current A |", "|---|---|---|---|"]
            for p, v in sorted(r["phases"].items()):
                L.append(f"| {p} | {v['share_pct']} | {v['mean_speed']} | {v.get('mean_current_a', '')} |")
        sw = r.get("speed_sweep")
        if sw:
            L += ["", f"Speed sweep (level cruise): best range {sw['best_range_speed']} m/s -- {sw['note']}.", "",
                  "| speed m/s | samples | current A | mAh per km |", "|---|---|---|---|"]
            for b in sw["bins"]:
                L.append(f"| {b['speed']} | {b['n']} | {b['amps']} | {b['mah_per_km']} |")
        L += ["", f"Climb {r['vertical'].get('climb_mps')} m/s, descent "
                  f"{r['vertical'].get('descent_mps')} m/s.", "",
              "| leg | from m | to m | measured s | from rates s | config now |", "|---|---|---|---|---|---|"]
        for k, v in r["legs"].items():
            L.append(f"| {k} | {v['from_m']} | {v['to_m']} | {v.get('measured_s', '')} | "
                     f"{v.get('from_rates_s', '')} | {v['config_now']} |")
        if r.get("gps"):
            L.append(f"\nGPS: min {r['gps']['min_sats']} sats, max HDOP {r['gps']['max_hdop']}.")
        if r.get("vibration"):
            v = r["vibration"]
            L.append(f"Vibration: max {v['max']}, p95 {v['p95']}, clips {v['clips']}.")
        if r["warnings"]:
            L += ["", "Warnings in the log:"] + [f"- {w['t']} s: {w['text']}" for w in r["warnings"][:10]]
        L += ["", "### Paste into config.py (check first)", "", "```"] + r["advice"] + ["```", ""]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--capacity-mah", type=float, default=None,
                    help="pack capacity; gives drain from mAh used, more reliable than RemPct")
    ap.add_argument("--out", default=None)
    ap.add_argument("--profile", metavar="JSON",
                    help="write the flight profile fly.py plans with (speed, cruise drain, "
                         "phase power, leg times), e.g. hardware/flight_profile.json")
    a = ap.parse_args(argv)
    results = [analyse(p, a.capacity_mah) for p in a.logs]
    L = markdown(results)
    print("\n".join(L))
    out = a.out or os.path.dirname(os.path.abspath(a.logs[0]))
    print("wrote", *write_outputs(out, "flight_log", results, L))
    if a.profile:
        from flight import profile
        prof = profile.from_logs(results)
        print("wrote", profile.save(prof, a.profile), "--", profile.describe(prof))
    return results


if __name__ == "__main__":
    main()
