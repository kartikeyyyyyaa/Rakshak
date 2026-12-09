"""Score the swarm's geotags against surveyed ground markers.

Lay out mannequins / markers, survey each one (RTK or a phone averaged for
2 min is fine for a first pass), fly the mission, then:

    python -m fieldtest.geotag_score markers.csv results/mission_001/geotags.csv

markers.csv : id, lat, lon          (or id, x_m, y_m in arena metres)
geotags.csv : the brain's report (brain/report.py) - survivor_id, status,
              lat, lon, r95_m, ...  (REJECTED rows are ignored)

What it tells you
  * error per marker, mean / median / p95, % within 1/2/3/5 m
  * BIAS: the mean offset (east, north). A bias that is large next to the
    scatter is a fixable calibration error (camera yaw/boresight, GPS antenna
    lever arm, pose-to-frame time lag) - not noise. The fix is printed.
  * r95 honesty: how many markers lie inside the radius the brain claimed.
    ~95 % is right; much lower means the brain is over-confident.
  * misses (markers nobody tagged) and false tags (tags with no marker).
"""

import argparse
import math
import os

from fieldtest.common import (error_stats, frame_for, match, read_rows, to_xy,
                              write_outputs, _num)

IGNORE = {"REJECTED"}


def score(markers, tags, gate=10.0):
    frame = frame_for(markers, tags)
    truth = [to_xy(r, frame) for r in markers]
    tags = [r for r in tags if (r.get("status") or "").upper() not in IGNORE]
    est = [to_xy(r, frame) for r in tags]
    pairs = match(truth, est, gate)

    rows, errs, dxs, dys, inside = [], [], [], [], 0
    for i, j, d in pairs:
        dx = est[j][0] - truth[i][0]          # + = tag east of marker
        dy = -(est[j][1] - truth[i][1])       # + = tag north of marker
        r95 = _num(tags[j].get("r95_m"))
        ok = r95 is not None and d <= r95
        inside += ok
        rows.append(dict(marker=markers[i].get("id"), tag=tags[j].get("survivor_id"),
                         err_m=round(d, 3), east_m=round(dx, 3), north_m=round(dy, 3),
                         r95_m=r95, inside_r95=ok))
        errs.append(d), dxs.append(dx), dys.append(dy)

    n = len(pairs)
    res = dict(markers=len(markers), tags=len(tags), matched=n,
               missed=[markers[i].get("id") for i in range(len(markers))
                       if i not in {p[0] for p in pairs}],
               false_tags=[tags[j].get("survivor_id") for j in range(len(tags))
                           if j not in {p[1] for p in pairs}],
               gate_m=gate, errors=error_stats(errs), pairs=rows)
    if n:
        bx, by = sum(dxs) / n, sum(dys) / n
        resid = [math.hypot(x - bx, y - by) for x, y in zip(dxs, dys)]
        res["bias"] = dict(east_m=round(bx, 3), north_m=round(by, 3),
                           size_m=round(math.hypot(bx, by), 3))
        res["after_bias_removed"] = error_stats(resid)
        res["r95_inside_pct"] = round(100.0 * inside / n, 1)
        scatter = (sum(r * r for r in resid) / n) ** 0.5
        res["scatter_rms_m"] = round(scatter, 3)
        res["diagnosis"] = diagnose(res, scatter)
    return res


def diagnose(res, scatter):
    out = []
    b = res["bias"]["size_m"]
    n = res["matched"]
    # the mean of n points wanders by ~scatter/sqrt(n); call it real at 2x that
    if b > max(0.5, 2.0 * scatter / max(n, 1) ** 0.5):
        out.append(f"Systematic offset of {b:.2f} m (east {res['bias']['east_m']:+.2f}, "
                   f"north {res['bias']['north_m']:+.2f}). If it points the same way on every "
                   f"heading, it is the GPS antenna / camera lever arm; if it flips with "
                   f"flight direction, it is camera-to-pose time lag (fly the pattern both "
                   f"ways and compare); if it rotates with distance from the image centre, "
                   f"it is camera yaw/boresight. Fix the cause, then re-fly.")
    else:
        out.append(f"No significant bias ({b:.2f} m vs {scatter:.2f} m scatter): errors are noise.")
    r = res["r95_inside_pct"]
    if r < 80:
        out.append(f"Only {r:.0f} % of markers lie inside the claimed r95: the brain is "
                   f"over-confident. Raise the pixel/pose noise in brain/geolocation.py.")
    elif r == 100 and res["errors"]["max_m"] < 0.3 * max(p["r95_m"] or 1 for p in res["pairs"]):
        out.append("r95 is very loose: the brain could claim tighter uncertainty.")
    if res["missed"]:
        out.append(f"{len(res['missed'])} marker(s) never tagged: check the detection log for them.")
    if res["false_tags"]:
        out.append(f"{len(res['false_tags'])} tag(s) with no marker within {res['gate_m']} m: "
                   f"false alarms or errors bigger than the gate.")
    return out


def markdown(res):
    e = res["errors"]
    L = ["# Geotag accuracy", "",
         f"Markers {res['markers']}, tags {res['tags']}, matched {res['matched']} "
         f"(gate {res['gate_m']} m). Missed: {res['missed'] or 'none'}. "
         f"False tags: {res['false_tags'] or 'none'}.", ""]
    if res["matched"]:
        L += [f"Error: mean {e['mean_m']} m, median {e['median_m']} m, p95 {e['p95_m']} m, "
              f"max {e['max_m']} m; within 1/2/3/5 m: {e['within_1m_pct']} / "
              f"{e['within_2m_pct']} / {e['within_3m_pct']} / {e['within_5m_pct']} %.",
              f"Bias: east {res['bias']['east_m']:+} m, north {res['bias']['north_m']:+} m "
              f"(size {res['bias']['size_m']} m). After removing it: mean "
              f"{res['after_bias_removed']['mean_m']} m.",
              f"Inside the brain's own r95: {res['r95_inside_pct']} %.", "",
              "| marker | tag | error m | east m | north m | r95 m | inside |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {p['marker']} | {p['tag']} | {p['err_m']} | {p['east_m']} | {p['north_m']} | "
              f"{p['r95_m']} | {'yes' if p['inside_r95'] else 'no'} |" for p in res["pairs"]]
        L += ["", "## Diagnosis", ""] + [f"- {d}" for d in res["diagnosis"]]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("markers")
    ap.add_argument("geotags")
    ap.add_argument("--gate", type=float, default=10.0, help="max match distance, m")
    ap.add_argument("--out", default=None, help="output folder (default: next to geotags)")
    a = ap.parse_args(argv)
    res = score(read_rows(a.markers), read_rows(a.geotags), a.gate)
    out = a.out or os.path.dirname(os.path.abspath(a.geotags))
    L = markdown(res)
    print("\n".join(L))
    print("\nwrote", *write_outputs(out, "geotag_score", res, L))
    return res


if __name__ == "__main__":
    main()
