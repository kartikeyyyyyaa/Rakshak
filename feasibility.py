"""Can our fleet do the NIDAR mission? Mass, thrust, endurance, coverage, time.

    python feasibility.py                                   # example fleet, 10 ha square
    python feasibility.py --fleet hardware/fleet.json       # your measured fleet
    python feasibility.py --mission missions/sample_flood_zone.plan --alt 40 --speed 8
    python feasibility.py --fps 0.88                        # CPU-only scout (no Hailo)
    python feasibility.py --sweep                           # altitude x speed table
    python feasibility.py --json results/feasibility.json

See brain/feasibility.py for the model. Every ESTIMATE in the fleet JSON
should be replaced with a measurement before the design review.
"""

import argparse
import json
import os

import config
from brain import feasibility as F


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fleet", default="hardware/fleet_example.json")
    ap.add_argument("--mission", help="organiser mission file (.plan/.kml/.geojson/...)")
    ap.add_argument("--area-ha", type=float, default=10.0)
    ap.add_argument("--alt", type=float, default=config.SCOUT_ALT)
    ap.add_argument("--speed", type=float, default=8.0, help="survey ground speed, m/s")
    ap.add_argument("--fps", type=float, default=3.0,
                    help="perception frames/s on the scout (rakshak_ml.bench)")
    ap.add_argument("--recall", type=float, default=0.6, help="per-frame detector recall")
    ap.add_argument("--overlap", type=float, default=0.20, help="side overlap 0-1")
    ap.add_argument("--survivors", type=int, default=config.MAX_SURVIVORS)
    ap.add_argument("--sweep", action="store_true", help="print an altitude x speed table")
    ap.add_argument("--json", help="also write the full result here")
    a = ap.parse_args()

    with open(a.fleet) as f:
        fleet = json.load(f)
    hw = F.hardware_report(fleet)

    area, extent = a.area_ha * 10_000, None
    if a.mission:
        from mission import mission_file, geometry
        m = mission_file.load(a.mission)
        area = m.area_m2
        x0, y0, x1, y1 = geometry.bbox(m.boundary_xy)
        extent = (x1 - x0, y1 - y0)
        print(f"Mission {m.mission_id}: {m.area_ha:.2f} ha, extent {extent[0]:.0f} x {extent[1]:.0f} m")

    worst = min(hw["drones"], key=lambda d: d["usable_j"] / d["power_w"])
    kw = dict(area_m2=area, extent=extent, n_drones=len(hw["drones"]), fps=a.fps,
              p_frame=a.recall, side_overlap=a.overlap, survivors=a.survivors,
              power_w=worst["power_w"], usable_j=worst["usable_j"])
    cov = F.coverage_report(alt=a.alt, speed=a.speed, **kw)
    F.print_report(hw, cov)

    if a.sweep:
        print("alt  speed | total_min  views  P(det)  person_px  blur_px  battery%")
        for alt in (30, 35, 40, 45, 50):
            for sp in (5, 8, 10, 12, 15):
                c = F.coverage_report(alt=alt, speed=sp, **kw)
                print(f"{alt:>3} {sp:>6} | {c['total_min']:>9} {c['views_per_point']:>6} "
                      f"{c['p_detect_per_pass']:>7} {min(c['person_px']):>10} "
                      f"{c['motion_blur_px']:>8} {round(100 * c.get('energy_fraction', 0)):>9}")
        print()

    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        for d in hw["drones"]:
            d.pop("power_w", None)
            d.pop("usable_j", None)
        with open(a.json, "w") as f:
            json.dump({"hardware": hw, "coverage": cov}, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
