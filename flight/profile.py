"""Flight profile: the real drone's speed, battery drain and leg times.

config.py holds simulator values (time-compressed: a 160 s battery, 15 m/s).
A real or SITL flight must plan with the real drone's numbers, or every
battery decision (which drone takes a survivor, when to turn home) is wrong.

    python -m fieldtest.flight_log D1.BIN D2.BIN --capacity-mah 5200 --profile hardware/flight_profile.json
    python fly.py --mavlink ... --profile hardware/flight_profile.json     (default path if it exists)

Keys (all optional; missing ones keep config.py's value):
  SPEED                 median cruise ground speed, m/s (= WP_SPD)
  DRAIN_BASE            battery %/s in level cruise
  PHASE_POWER           {hover, climb, descend} current relative to cruise
  DESCEND_TO_CONFIRM_S, DESCEND_TO_RELEASE_S, CLIMB_AFTER_DROP_S, LAND_S
  RESERVE, RETURN_MARGIN
  best_range_speed      from a speed sweep (fieldtest.flight_log --sweep), information only
"""
import json
import os
import statistics as st

import config

KEYS = ("SPEED", "DRAIN_BASE", "PHASE_POWER", "DESCEND_TO_CONFIRM_S", "DESCEND_TO_RELEASE_S",
        "CLIMB_AFTER_DROP_S", "LAND_S", "RESERVE", "RETURN_MARGIN", "CONFIRM_MAX_AGE_S")
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "hardware", "flight_profile.json")


def _leg(v, key):
    val = v.get("measured_s", v.get("from_rates_s"))
    if (key == "CLIMB_AFTER_DROP_S" and v.get("from_rates_s") and val
            and val > 1.5 * v["from_rates_s"]):
        val = v["from_rates_s"]          # same rule as fieldtest.flight_log.advice
    return val


def from_logs(results):
    """Profile from fieldtest.flight_log.analyse() results (median over logs)."""
    out = {}
    for key in ("DESCEND_TO_CONFIRM_S", "DESCEND_TO_RELEASE_S", "CLIMB_AFTER_DROP_S", "LAND_S"):
        vals = [_leg(r["legs"][key], key) for r in results if r.get("legs", {}).get(key)]
        vals = [v for v in vals if v is not None]
        if vals:
            out[key] = round(st.median(vals), 1)
    sp = [r["cruise_speed"]["median"] for r in results if r.get("cruise_speed")]
    if sp:
        out["SPEED"] = round(st.median(sp), 2)
    drains, ratios = [], {"hover": [], "climb": [], "descend": []}
    for r in results:
        ph = r.get("phases", {})
        cur = {p: v["mean_current_a"] for p, v in ph.items() if v.get("mean_current_a")}
        if "cruise" not in cur:
            continue
        for p in ratios:
            if p in cur:
                ratios[p].append(cur[p] / cur["cruise"])
        d = r.get("battery", {}).get("drain_pct_per_s")
        if d:
            # the log gives the average drain over the whole flight; the brain wants
            # the cruise drain: scale by cruise current / time-weighted mean current
            w = [(ph[p]["share_pct"], cur[p]) for p in cur]
            mean_i = sum(s * i for s, i in w) / max(1e-9, sum(s for s, _ in w))
            drains.append(d * cur["cruise"] / mean_i)
    if drains:
        out["DRAIN_BASE"] = round(st.median(drains), 4)
    pp = {p: round(st.median(v), 3) for p, v in ratios.items() if v}
    if pp:
        out["PHASE_POWER"] = dict(cruise=1.0, **pp)
    sweeps = [r["speed_sweep"]["best_range_speed"] for r in results
              if r.get("speed_sweep", {}).get("best_range_speed")]
    if sweeps:
        out["best_range_speed"] = round(st.median(sweeps), 1)
    out["source"] = ", ".join(r.get("file", "?") for r in results)
    return out


def save(profile, path):
    with open(path, "w") as f:
        json.dump(profile, f, indent=1)
    return path


def load(path):
    with open(path) as f:
        return json.load(f)


REAL_RESERVE = config.FC_LOW_PCT + 3.0   # land above the Pixhawk's own low-battery RTL
# config.py's clock limits are for the time-compressed simulator (8 / 10 min). A real
# mission gets the rulebook's 30 minutes: recall at 25 so everyone is down in time.
REAL_TIMES = dict(MAX_TIME=float(config.MISSION_MAX_S),
                  MISSION_SOFT_LIMIT=float(config.MISSION_MAX_S) - 300.0)


def apply(profile):
    """Set config from a profile (real or SITL vehicles). Returns {key: (old, new)}.
    Without RESERVE in the profile the brain plans to land with FC_LOW_PCT + 3 %:
    otherwise the Pixhawk's low-battery RTL would take the drone home on its own
    and bypass the pad queue."""
    changed = {}
    for k, v in REAL_TIMES.items():
        new = profile.get(k, v)
        changed[k] = (getattr(config, k), new)
        setattr(config, k, new)
    if "RESERVE" not in profile:
        changed["RESERVE"] = (config.RESERVE, REAL_RESERVE)
        config.RESERVE = REAL_RESERVE
    for k in KEYS:
        if k in profile:
            old = getattr(config, k)
            new = dict(old, **profile[k]) if isinstance(old, dict) else profile[k]
            setattr(config, k, new)
            changed[k] = (old, new)
    return changed


def describe(profile):
    pp = profile.get("PHASE_POWER", config.PHASE_POWER)
    return (f"speed {profile.get('SPEED', config.SPEED)} m/s, cruise drain "
            f"{profile.get('DRAIN_BASE', config.DRAIN_BASE)} %/s "
            f"(~{80.0 / max(1e-9, profile.get('DRAIN_BASE', config.DRAIN_BASE)) / 60:.1f} min to 20 %), "
            f"hover/climb/descend x{pp.get('hover', 1)}/{pp.get('climb', 1)}/{pp.get('descend', 1)}, "
            f"land {profile.get('LAND_S', config.LAND_S)} s, "
            f"land with >= {profile.get('RESERVE', REAL_RESERVE):.0f} %")
