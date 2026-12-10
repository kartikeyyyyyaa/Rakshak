"""Best cruise speed for battery: estimate from the drone's specs, before it flies.

    python tools/optimal_speed.py                              # hardware/fleet_example.json
    python tools/optimal_speed.py --fleet hardware/fleet.json --drone D1 --kits 4
    python tools/optimal_speed.py --mass 3.2 --props 4 --prop-in 11 --cda 0.05

A multirotor's power is not flat with speed. Hovering pays the full induced
power; a little forward speed brings in fresh air and lowers it; fast flight
pays for drag. So there is a speed of minimum power (best endurance) and a
higher speed of minimum energy per metre (best range). Flying the search
lanes and transits near the best-range speed spends the least battery per
metre covered.

Model (first-principles, momentum theory, as in the multicopter range /
endurance literature, e.g. Bauersfeld & Scaramuzza 2021):
  drag      D = 1/2 rho CdA v^2,   thrust T = sqrt((m g)^2 + D^2),  tilt a = atan(D / m g)
  induced   v_i solves v_i = v_h^2 / sqrt((v cos a)^2 + (v sin a + v_i)^2),  v_h^2 = T / (2 rho A)
  power     P = [T (v sin a + v_i) + P0 (1 + 4.65 mu^2)] / eta + P_avionics
            P0 = profile power at hover from the figure of merit, mu = v / tip speed
The uncertain inputs are CdA (frontal drag area) and the figure of merit; the
answer is an estimate to fly first. Confirm it on test day: fly straight passes
at 6, 8, 10 and 12 m/s and run `python -m fieldtest.flight_log log.BIN` -- its
speed sweep reports the measured best-range speed from the current sensor.
Then set it with `tools/fc_setup.py --speed <m/s> --write`.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

G = 9.81


def power_w(v, mass_kg, n_rotors, prop_in, cda=0.05, fom=0.65, eta=0.80, tip_ms=80.0,
            avionics_w=15.0, rho=config.AIR_RHO):
    r = prop_in * 0.0254 / 2
    area = n_rotors * math.pi * r * r
    w = mass_kg * G
    drag = 0.5 * rho * cda * v * v
    thrust = math.hypot(w, drag)
    a = math.atan2(drag, w)
    vh2 = thrust / (2 * rho * area)
    vi = math.sqrt(vh2)                       # hover value, then fixed-point iterate
    for _ in range(100):
        new = vh2 / math.sqrt((v * math.cos(a)) ** 2 + (v * math.sin(a) + vi) ** 2)
        if abs(new - vi) < 1e-6:
            break
        vi = 0.5 * (vi + new)
    p_ideal_hover = w ** 1.5 / math.sqrt(2 * rho * area)
    p0 = p_ideal_hover * (1.0 / fom - 1.0)    # profile power at hover
    mu = v / tip_ms
    return (thrust * (v * math.sin(a) + vi) + p0 * (1 + 4.65 * mu * mu)) / eta + avionics_w


def curve(mass_kg, n_rotors, prop_in, vmax=22.0, step=0.5, **kw):
    out = []
    v = 0.0
    while v <= vmax + 1e-9:
        p = power_w(v, mass_kg, n_rotors, prop_in, **kw)
        out.append(dict(v=round(v, 2), power_w=round(p, 1),
                        wh_per_km=round(p / v * 1000 / 3600, 2) if v > 0 else None))
        v += step
    return out


def best(c):
    endurance = min(c, key=lambda r: r["power_w"])
    rng = min((r for r in c if r["v"] > 0), key=lambda r: r["power_w"] / r["v"])
    return endurance, rng


def practical(c, tol=0.03):
    """Slowest speed within `tol` of the best energy per metre: the curve is flat
    near its minimum, and slower means less tilt, tighter turns and steadier
    camera frames for almost the same battery."""
    _, r = best(c)
    limit = r["power_w"] / r["v"] * (1 + tol)
    return min((x for x in c if x["v"] > 0 and x["power_w"] / x["v"] <= limit), key=lambda x: x["v"])


def from_fleet(path, drone_id=None, kits=None):
    from brain.feasibility import drone_mass_g
    with open(path) as f:
        fleet = json.load(f)
    d = next((x for x in fleet["drones"] if drone_id in (None, x["id"])), fleet["drones"][0])
    k = d.get("kits", config.KITS_EACH) if kits is None else kits
    p = d["propulsion"]
    return dict(id=d["id"], mass_kg=(drone_mass_g(d) + k * config.KIT_MASS_KG * 1000) / 1000,
                n_rotors=p["n_motors"], prop_in=p["prop_in"],
                fom=p.get("figure_of_merit", 0.65), eta=p.get("motor_esc_eff", 0.80),
                avionics_w=d.get("avionics_w", 15.0), cda=p.get("cda_m2", 0.05),
                kits=k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_fleet = os.path.join(root, "hardware", "fleet.json")
    if not os.path.exists(default_fleet):
        default_fleet = os.path.join(root, "hardware", "fleet_example.json")
    ap.add_argument("--fleet", default=default_fleet)
    ap.add_argument("--drone", help="drone id in the fleet file (default: the first)")
    ap.add_argument("--kits", type=int, help="kits aboard (default: the fleet file's)")
    ap.add_argument("--mass", type=float, help="all-up mass kg (overrides the fleet file)")
    ap.add_argument("--props", type=int)
    ap.add_argument("--prop-in", type=float)
    ap.add_argument("--cda", type=float, help="frontal drag area m^2 (Cd x area; 0.03-0.08 typical)")
    ap.add_argument("--fom", type=float)
    ap.add_argument("--tip-speed", type=float, default=80.0, help="prop tip speed at hover, m/s")
    ap.add_argument("--json", help="save the curve here")
    a = ap.parse_args(argv)
    spec = from_fleet(a.fleet, a.drone, a.kits)
    for k, v in (("mass_kg", a.mass), ("n_rotors", a.props), ("prop_in", a.prop_in),
                 ("cda", a.cda), ("fom", a.fom)):
        if v is not None:
            spec[k] = v
    kw = dict(cda=spec["cda"], fom=spec["fom"], eta=spec["eta"], tip_ms=a.tip_speed,
              avionics_w=spec["avionics_w"])
    c = curve(spec["mass_kg"], spec["n_rotors"], spec["prop_in"], **kw)
    e, r = best(c)
    empty = dict(spec, mass_kg=spec["mass_kg"] - spec["kits"] * config.KIT_MASS_KG)
    _, r_empty = best(curve(empty["mass_kg"], spec["n_rotors"], spec["prop_in"], **kw))
    hover = c[0]["power_w"]
    print(f"{spec['id']}: {spec['mass_kg']:.2f} kg with {spec['kits']} kits, {spec['n_rotors']} x "
          f"{spec['prop_in']} in props, CdA {spec['cda']} m^2 (estimates: confirm by flight)")
    print(f"{'v m/s':>6} {'power W':>8} {'Wh/km':>7} {'vs hover':>9}")
    for row in c:
        if row["v"] in (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20):
            print(f"{row['v']:6.1f} {row['power_w']:8.1f} {row['wh_per_km'] or '':>7} "
                  f"{100 * row['power_w'] / hover:8.0f}%")
    print(f"\nbest endurance (least power): {e['v']} m/s, {e['power_w']} W "
          f"({100 * (1 - e['power_w'] / hover):.0f} % below hover)")
    pr = practical(c)
    print(f"best range (least energy per metre): {r['v']} m/s loaded, {r_empty['v']} m/s with no kits")
    e10 = next(x for x in c if x["v"] == 10.0)
    print(f"practical: {pr['v']} m/s, within 3 % of the best-range energy per metre and "
          f"{100 * (1 - (pr['power_w'] / pr['v']) / (e10['power_w'] / e10['v'])):.0f} % less "
          f"energy per metre than today's 10 m/s (model estimate)")
    print("now: WP_SPD 10 m/s (tools/fc_setup.py). Confirm with a speed sweep on test day, then: "
          f"python tools/fc_setup.py --speed <best> --write")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(spec=spec, curve=c, best_endurance=e, best_range=r,
                           best_range_empty=r_empty, practical=pr), f, indent=1)
    return dict(best_endurance=e, best_range=r, best_range_empty=r_empty, practical=pr, curve=c)


if __name__ == "__main__":
    main()
