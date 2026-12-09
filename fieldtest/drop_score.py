"""Score kit drops and fit the drop model to them.

Do 10+ drops of the real 200 g kit at RELEASE_ALT, ideally on a few days with
different wind. For each drop write one row:

    python -m fieldtest.drop_score drops.csv

drops.csv columns (lat/lon OR arena metres x_m/y_m for every point):
    id
    target_lat, target_lon        marker the kit was aimed at          (required)
    landed_lat, landed_lon        where the kit came to rest            (required)
    release_lat, release_lon      drone position at release (flight log, optional)
    release_alt_m                 height above ground at release      (default config)
    wind_mps, wind_from_deg       anemometer at ~2 m; direction it blows FROM (optional)
    vx_mps, vy_mps                drone ground velocity at release, east/south (optional)

Output
  * error per drop, NIDAR points (20 / 14 / 8 for 1 / 2 / 3 m), mean points
  * bias (all kits landing on one side = a wind model or release-timing error)
  * if release positions are given: the KIT_DRAG_CD that best explains the
    measured drift, and the leftover scatter = RELEASE_JITTER for config.py
"""

import argparse
import math
import os

import config
from brain import drop_model
from fieldtest.common import error_stats, frame_for, read_rows, write_outputs, _num


def _pt(row, frame, key):
    la, lo = _num(row.get(f"{key}_lat")), _num(row.get(f"{key}_lon"))
    if la is not None and lo is not None:
        return frame.to_local(la, lo)
    x, y = _num(row.get(f"{key}_x_m")), _num(row.get(f"{key}_y_m"))
    if x is not None and y is not None:
        return x, y
    return None


def wind_vec(speed, from_deg):
    """Wind velocity over the ground in the arena frame (x east, y south)."""
    if speed is None:
        return (0.0, 0.0)
    to = math.radians((from_deg or 0.0) + 180.0)
    return (speed * math.sin(to), -speed * math.cos(to))


def fit_cd(drops, lo=0.3, hi=2.5, step=0.01):
    """Least-squares drag coefficient over drops that have a release point."""
    best = None
    cd = lo
    while cd <= hi + 1e-9:
        sse = 0.0
        for d in drops:
            px, py, _ = drop_model.fall(d["h"], d["vx"], d["vy"], d["wind"], cd=cd, dt=0.01)
            sse += (d["obs"][0] - px) ** 2 + (d["obs"][1] - py) ** 2
        if best is None or sse < best[1]:
            best = (cd, sse)
        cd += step
    cd = best[0]
    res = []
    for d in drops:
        px, py, t = drop_model.fall(d["h"], d["vx"], d["vy"], d["wind"], cd=cd, dt=0.01)
        res.append((d["obs"][0] - px, d["obs"][1] - py))
    n = len(res)
    sigma = (sum(x * x + y * y for x, y in res) / (2 * n)) ** 0.5   # per-axis 1-sigma
    return dict(kit_drag_cd=round(cd, 2), release_jitter_m=round(sigma, 3), n=n,
                residual_rms_m=round((2 ** 0.5) * sigma, 3))


def score(rows):
    frame = frame_for(rows, lat="target_lat", lon="target_lon")
    out, errs, pts, bx, by, fit_in = [], [], [], [], [], []
    for r in rows:
        tgt, land = _pt(r, frame, "target"), _pt(r, frame, "landed")
        if tgt is None or land is None:
            raise ValueError(f"drop {r.get('id')}: needs target and landed positions")
        e = math.hypot(land[0] - tgt[0], land[1] - tgt[1])
        p = drop_model.score_for_error(e)
        errs.append(e), pts.append(p)
        bx.append(land[0] - tgt[0]), by.append(-(land[1] - tgt[1]))
        row = dict(id=r.get("id"), err_m=round(e, 3), points=p,
                   east_m=round(bx[-1], 3), north_m=round(by[-1], 3))
        rel = _pt(r, frame, "release")
        if rel is not None:
            h = _num(r.get("release_alt_m")) or config.RELEASE_ALT
            w = wind_vec(_num(r.get("wind_mps")), _num(r.get("wind_from_deg")))
            vx, vy = _num(r.get("vx_mps")) or 0.0, _num(r.get("vy_mps")) or 0.0
            obs = (land[0] - rel[0], land[1] - rel[1])
            fit_in.append(dict(h=h, wind=w, vx=vx, vy=vy, obs=obs))
            mx, my, _ = drop_model.fall(h, vx, vy, w)
            row["drift_measured_m"] = round(math.hypot(*obs), 3)
            row["drift_model_m"] = round(math.hypot(mx, my), 3)
            row["release_off_target_m"] = round(math.hypot(rel[0] - tgt[0], rel[1] - tgt[1]), 3)
        out.append(row)
    n = len(rows)
    res = dict(drops=n, errors=error_stats(errs, (1.0, 2.0, 3.0)),
               mean_points=round(sum(pts) / n, 2) if n else 0,
               points_if_all_like_this=round(sum(pts) / n * 10, 1) if n else 0,
               bias=dict(east_m=round(sum(bx) / n, 3), north_m=round(sum(by) / n, 3)) if n else None,
               rows=out,
               config_now=dict(KIT_DRAG_CD=config.KIT_DRAG_CD, RELEASE_JITTER=config.RELEASE_JITTER,
                               RELEASE_ALT=config.RELEASE_ALT))
    if len(fit_in) >= 3:
        res["fit"] = fit_cd(fit_in)
    return res


def markdown(res):
    e = res["errors"]
    L = ["# Kit drop accuracy", "",
         f"{res['drops']} drops. Error mean {e.get('mean_m')} m, median {e.get('median_m')} m, "
         f"max {e.get('max_m')} m; within 1/2/3 m: {e.get('within_1m_pct')} / "
         f"{e.get('within_2m_pct')} / {e.get('within_3m_pct')} %.",
         f"Mean NIDAR points per kit: {res['mean_points']} of 20 "
         f"({res['points_if_all_like_this']} for 10 survivors).",
         f"Bias: east {res['bias']['east_m']:+} m, north {res['bias']['north_m']:+} m.", ""]
    if "fit" in res:
        f = res["fit"]
        L += ["## Drop model fit", "",
              f"From {f['n']} drops with a logged release point: KIT_DRAG_CD = {f['kit_drag_cd']} "
              f"(now {res['config_now']['KIT_DRAG_CD']}), RELEASE_JITTER = {f['release_jitter_m']} m "
              f"(now {res['config_now']['RELEASE_JITTER']}). Put both in config.py.", ""]
    else:
        L += ["(Add release_lat/lon from the flight log for 3+ drops to fit KIT_DRAG_CD.)", ""]
    L += ["| drop | error m | points | east m | north m | drift measured | drift model |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {r['id']} | {r['err_m']} | {r['points']} | {r['east_m']} | {r['north_m']} | "
          f"{r.get('drift_measured_m', '')} | {r.get('drift_model_m', '')} |" for r in res["rows"]]
    b = math.hypot(res["bias"]["east_m"], res["bias"]["north_m"])
    if b > 0.5:
        L += ["", f"Kits land {b:.2f} m to one side on average: check the wind input and the "
                  f"release timing (servo delay x drone speed) before blaming the model."]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("drops")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = score(read_rows(a.drops))
    L = markdown(res)
    print("\n".join(L))
    print("\nwrote", *write_outputs(a.out or os.path.dirname(os.path.abspath(a.drops)),
                                    "drop_score", res, L))
    return res


if __name__ == "__main__":
    main()
