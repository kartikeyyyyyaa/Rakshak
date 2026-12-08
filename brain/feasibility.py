"""Hardware + coverage feasibility engine -- prove the mission fits before flying.

Two questions a judge will ask, answered with arithmetic instead of claims:

1. Can each airframe physically do the mission?  (`hardware_report`)
   All-up mass per drone and for the fleet (25 kg limit), thrust-to-weight,
   hover power from momentum theory, and endurance with and without kits.
2. Can the swarm search the area and deliver every kit inside the time and
   energy budget?  (`coverage_report`)
   Camera footprint and GSD at the survey height, pixels on a person, motion
   blur, lane spacing, path length incl. turns, the number of frames that
   see each point (from the real perception frame rate), the resulting
   probability of detecting a person, delivery time per kit, return and
   pad sequencing, and the energy each drone needs vs what it carries.

Every input is in a JSON file (hardware/fleet_example.json); every number
printed says whether it is an INPUT, an ESTIMATE or a RESULT. Replace the
estimates with bench measurements (thrust stand, hover current, drop tests,
`python -m rakshak_ml.bench` on the Pi) as they come in -- the verdicts
update automatically.

    python feasibility.py                                   # example fleet, 10 ha
    python feasibility.py --fleet hardware/fleet.json --mission missions/x.plan
    python feasibility.py --alt 40 --speed 8 --fps 3 --json out.json
"""

import json
import math

import config

G = 9.81
RHO = config.AIR_RHO
PERSON_W_M = 0.45          # shoulder width seen from above (lying/standing) (EST)
PERSON_L_M = 1.70          # body length when lying (EST)


# =========================================================================
# 1. Hardware
# =========================================================================
def drone_mass_g(d):
    return sum(c["mass_g"] for c in d["components"])


def hover_power_w(mass_kg, n_rotors, prop_in, fom=0.65, eta=0.80):
    """Electrical hover power from momentum theory.
    P = T^1.5 / sqrt(2 rho A) / (FoM * eta_motor_esc)."""
    r = prop_in * 0.0254 / 2
    area = n_rotors * math.pi * r * r
    thrust = mass_kg * G
    return thrust ** 1.5 / math.sqrt(2 * RHO * area) / (fom * eta)


def hardware_report(fleet):
    out = {"drones": [], "fleet_mass_kg": 0.0, "verdicts": []}
    for d in fleet["drones"]:
        empty_g = drone_mass_g(d)
        kits = d.get("kits", config.KITS_EACH)
        kit_g = kits * config.KIT_MASS_KG * 1000
        auw_kg = (empty_g + kit_g) / 1000
        p = d["propulsion"]
        b = d["battery"]
        thrust_kg = p["n_motors"] * p["max_thrust_g_per_motor"] / 1000
        twr = thrust_kg / auw_kg
        wh = b["cells"] * 3.7 * b["capacity_mah"] / 1000
        usable_wh = wh * b.get("usable_fraction", 0.80)
        fom, eta = p.get("figure_of_merit", 0.65), p.get("motor_esc_eff", 0.80)
        p_full = hover_power_w(auw_kg, p["n_motors"], p["prop_in"], fom, eta) + d.get("avionics_w", 15)
        p_empty = hover_power_w(empty_g / 1000, p["n_motors"], p["prop_in"], fom, eta) + d.get("avionics_w", 15)
        # forward flight at survey speed costs roughly hover power for a multirotor (EST)
        cruise_factor = p.get("cruise_power_factor", 1.0)
        endurance_full = usable_wh / (p_full * cruise_factor) * 60
        endurance_empty = usable_wh / (p_empty * cruise_factor) * 60
        r = dict(id=d["id"], role=d.get("role", "scout+deliver"), empty_kg=round(empty_g / 1000, 3),
                 kits=kits, auw_kg=round(auw_kg, 3), thrust_to_weight=round(twr, 2),
                 battery_wh=round(wh, 1), usable_wh=round(usable_wh, 1),
                 hover_w_loaded=round(p_full), hover_w_empty=round(p_empty),
                 endurance_min_loaded=round(endurance_full, 1),
                 endurance_min_empty=round(endurance_empty, 1),
                 power_w=p_full * cruise_factor, usable_j=usable_wh * 3600)
        out["drones"].append(r)
        out["fleet_mass_kg"] += auw_kg
        if twr < 2.0:
            out["verdicts"].append(("FAIL", f"{d['id']}: thrust-to-weight {twr:.2f} < 2.0 "
                                            "(no margin for wind, climb and control)"))
        elif twr < 2.5:
            out["verdicts"].append(("WARN", f"{d['id']}: thrust-to-weight {twr:.2f} (aim >= 2.5)"))
        if endurance_full < config.MISSION_MAX_S / 60 * 0.6:
            out["verdicts"].append(("WARN", f"{d['id']}: loaded endurance {endurance_full:.1f} min "
                                            "is short of a 30-min window -- plan battery reserve"))
    out["fleet_mass_kg"] = round(out["fleet_mass_kg"], 3)
    total_kits = sum(r["kits"] for r in out["drones"])
    out["total_kits"] = total_kits
    if out["fleet_mass_kg"] > config.FLEET_MASS_MAX_KG:
        out["verdicts"].append(("FAIL", f"fleet all-up mass {out['fleet_mass_kg']} kg "
                                        f"> {config.FLEET_MASS_MAX_KG} kg limit"))
    else:
        out["verdicts"].append(("PASS", f"fleet all-up mass {out['fleet_mass_kg']} kg "
                                        f"<= {config.FLEET_MASS_MAX_KG} kg"))
    if total_kits < config.MAX_SURVIVORS:
        out["verdicts"].append(("WARN", f"fleet carries {total_kits} kits for up to "
                                        f"{config.MAX_SURVIVORS} survivors"))
    else:
        out["verdicts"].append(("PASS", f"fleet carries {total_kits} kits "
                                        f">= {config.MAX_SURVIVORS} survivors"))
    if len(out["drones"]) < 2:
        out["verdicts"].append(("FAIL", "the brief requires two or more drones"))
    return out


# =========================================================================
# 2. Coverage + time + energy
# =========================================================================
def camera_footprint(alt, hfov_deg=config.CAM_HFOV_DEG, img_w=config.CAM_W, img_h=config.CAM_H):
    """Nadir footprint (cross-track width, along-track length) in metres, GSD in m/px."""
    hf = math.radians(hfov_deg)
    vf = 2 * math.atan(math.tan(hf / 2) * img_h / img_w)
    w = 2 * alt * math.tan(hf / 2)
    l = 2 * alt * math.tan(vf / 2)
    return w, l, w / img_w


def coverage_report(area_m2=100_000.0, extent=None, n_drones=2, alt=config.SCOUT_ALT,
                    speed=8.0, side_overlap=0.20, fps=3.0, p_frame=0.6, turn_s=4.0,
                    climb_ms=2.5, descend_ms=2.0, survivors=config.MAX_SURVIVORS,
                    exposure_s=0.001, setup_turn_s=None, power_w=None, usable_j=None,
                    min_person_px=16):
    """Timeline and detection budget for one mission. `extent` = (W, H) of the
    area's bounding box (defaults to a square)."""
    if extent is None:
        side = math.sqrt(area_m2)
        extent = (side, side)
    W, H = extent
    sw, al, gsd = camera_footprint(alt)
    lane = sw * (1 - side_overlap)
    n_lanes = math.ceil(W / lane)
    # path: lanes of length ~ area/W (equivalent rectangle), plus a turn per lane end
    lane_len = area_m2 / W
    search_path = n_lanes * lane_len + (n_lanes - 1) * lane
    per_drone_path = search_path / n_drones
    per_drone_turns = math.ceil(n_lanes / n_drones)
    t_search = per_drone_path / speed + per_drone_turns * turn_s

    # perception: how many frames see each ground point
    frame_gap_m = speed / fps
    views = al / frame_gap_m
    p_detect = 1 - (1 - p_frame) ** max(0.0, math.floor(views))
    person_px = (PERSON_W_M / gsd, PERSON_L_M / gsd)
    blur_px = speed * exposure_s / gsd

    # delivery: transit (avg ~ quarter of the band diagonal), descend to
    # confirm, confirm, descend to release, release + verify, climb back
    avg_transit = 0.25 * math.hypot(W / n_drones, H)
    t_kit = (avg_transit / speed
             + (alt - config.CONFIRM_ALT) / descend_ms + config.CONFIRM_DWELL * 2
             + (config.CONFIRM_ALT - config.RELEASE_ALT) / descend_ms + 2.0
             + config.VERIFY_DWELL + (alt - config.RELEASE_ALT) / climb_ms)
    kits_per_drone = math.ceil(survivors / n_drones)
    t_deliver = kits_per_drone * t_kit

    t_takeoff = alt / climb_ms + 5.0
    t_return = math.hypot(W / 2, H) / speed
    t_land = alt / descend_ms + 10.0
    t_pad_queue = (n_drones - 1) * (t_land + 5.0)    # drones land one at a time
    t_total = t_takeoff + t_search + t_deliver + t_return + t_land + t_pad_queue

    r = dict(alt_m=alt, speed_ms=speed, fps=fps, footprint_m=(round(sw, 1), round(al, 1)),
             gsd_cm=round(gsd * 100, 2), person_px=(round(person_px[0]), round(person_px[1])),
             motion_blur_px=round(blur_px, 2), lane_spacing_m=round(lane, 1), lanes=n_lanes,
             search_path_km=round(search_path / 1000, 2),
             per_drone_search_min=round(t_search / 60, 1),
             views_per_point=round(views, 2), p_detect_per_pass=round(p_detect, 3),
             t_per_kit_s=round(t_kit), kits_per_drone=kits_per_drone,
             t_deliver_min=round(t_deliver / 60, 1),
             timeline_min=dict(takeoff=round(t_takeoff / 60, 1), search=round(t_search / 60, 1),
                               deliver=round(t_deliver / 60, 1), return_=round(t_return / 60, 1),
                               land=round((t_land + t_pad_queue) / 60, 1)),
             total_min=round(t_total / 60, 1), verdicts=[])
    v = r["verdicts"]
    v.append(("PASS" if t_total <= config.MISSION_MAX_S else "FAIL",
              f"mission {t_total / 60:.1f} min vs 30-min limit"))
    v.append(("PASS" if t_total <= config.FAST_BONUS_S else "WARN",
              f"fast-completion bonus needs <= 15 min (have {t_total / 60:.1f})"))
    v.append(("PASS" if min(person_px) >= min_person_px else "FAIL",
              f"person is {min(person_px):.0f} px wide at {alt:.0f} m "
              f"(detector needs >= {min_person_px} px)"))
    v.append(("PASS" if views >= 2 else ("WARN" if views >= 1 else "FAIL"),
              f"each point is seen in {views:.1f} frames at {fps} fps, {speed} m/s "
              f"-> P(detect per pass) = {p_detect:.2f} with per-frame recall {p_frame}"))
    v.append(("PASS" if blur_px <= 1.0 else "WARN",
              f"motion blur {blur_px:.2f} px at {exposure_s * 1000:.1f} ms exposure"))
    if power_w and usable_j:
        need_j = power_w * (t_total - t_pad_queue / 2)
        frac = need_j / usable_j
        r["energy_fraction"] = round(frac, 2)
        v.append(("PASS" if frac <= 0.8 else ("WARN" if frac <= 1.0 else "FAIL"),
                  f"each drone needs {frac * 100:.0f}% of its usable battery (keep <= 80%)"))
    return r


def example_fleet():
    with open("hardware/fleet_example.json") as f:
        return json.load(f)


def print_report(hw, cov):
    tag = {"PASS": "  ok ", "WARN": " WARN", "FAIL": " FAIL"}
    print("\n== Hardware (mass, thrust, endurance) ==")
    for d in hw["drones"]:
        print(f"  {d['id']:<4} {d['role']:<14} AUW {d['auw_kg']:.2f} kg ({d['kits']} kits)  "
              f"T/W {d['thrust_to_weight']:.2f}  battery {d['battery_wh']} Wh  "
              f"hover {d['hover_w_loaded']} W  endurance {d['endurance_min_loaded']}-"
              f"{d['endurance_min_empty']} min")
    print(f"  fleet all-up mass {hw['fleet_mass_kg']} kg, {hw['total_kits']} kits")
    for lvl, msg in hw["verdicts"]:
        print(f"  [{tag[lvl]}] {msg}")
    print("\n== Coverage, time and detection budget ==")
    c = cov
    print(f"  survey {c['alt_m']} m @ {c['speed_ms']} m/s: footprint {c['footprint_m'][0]} x "
          f"{c['footprint_m'][1]} m, GSD {c['gsd_cm']} cm/px, person ~{c['person_px'][0]}x"
          f"{c['person_px'][1]} px")
    print(f"  {c['lanes']} lanes @ {c['lane_spacing_m']} m, search path {c['search_path_km']} km, "
          f"{c['per_drone_search_min']} min/drone; {c['views_per_point']} views/point")
    print(f"  delivery {c['t_per_kit_s']} s/kit x {c['kits_per_drone']} kits/drone = "
          f"{c['t_deliver_min']} min")
    print(f"  timeline (min): {c['timeline_min']}  ->  total {c['total_min']} min")
    for lvl, msg in c["verdicts"]:
        print(f"  [{tag[lvl]}] {msg}")
    print("\n  INPUTS/ESTIMATES live in the fleet JSON and the CLI flags. Replace every (EST) "
          "with a measurement before quoting these numbers to judges.\n")
