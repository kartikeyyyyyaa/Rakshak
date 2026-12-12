"""Frame design study for the RakshakX drone (parts list of 12 Dec 2026).

Fixed by the parts list: RD5008 340KV motors (3 kgf max each), T-Motor P17x5.8
props, 6S 10 Ah pack, Pixhawk 6X, Pi 5 + Camera Module 3, TF02-Pro LiDAR,
ELRS BR3. The rules fix the kit (200 g, 20 x 10 x 5 cm), the 30-min window and
the 25 kg fleet limit.

What is varied (every combination is scored):
  layout       quad X / hexa X / coaxial X8   (4 / 6 / 8 motors)
  tip gap      prop-tip to prop-tip gap as a share of the prop diameter
  arm tube     carbon tube outer diameter x wall
  kits         kits carried per drone
  magazine     vertical stack (1 servo) / 2 side bays (2 servos) / 4 single bays (4 servos)
  battery      on top / underslung
  gear         fixed skids / 4 legs

Physics (all estimates until the thrust stand and a scale say otherwise):
  * hover power: momentum theory, P = T^1.5 / sqrt(2 rho A) / (FoM eta);
    FoM 0.72 (17 in carbon props), eta 0.85 (motor x ESC) -> ~11 g/W at 1.3 kg,
    typical for 17-18 in props on 6S. Coaxial pairs need +22 % power.
  * rotor-rotor interference: up to 6 % extra power when tips nearly touch,
    none from a gap of 0.25 D.
  * cruise at 10 m/s: 85 % of hover induced power + parasite drag 0.5 rho v^3 CdA.
  * arm: carbon tube cantilever, E = 70 GPa, rho 1.55 g/cm3; tip deflection at
    full thrust (<= 2 mm) and first bending frequency with the motor + prop +
    mount at the tip. It must sit above the rotor speed (>= 1.15 x 72 Hz at
    hover, ~4300 rpm) and >= 15 % away from blade pass (143 Hz).
  * masses of bought parts from their data sheets; frame parts from geometry.

    python hardware/design/frame_study.py --out hardware/design/results
"""

import argparse
import itertools
import json
import math
import os

RHO, G = 1.225, 9.81
CF_RHO = 1550.0                 # kg/m3 carbon laminate / tube
CF_E = 70e9                     # Pa, roll-wrapped carbon tube (pultruded is ~110)
PROP_IN = 17.0
PROP_D = PROP_IN * 0.0254
MOTOR_MAX_KGF = 3.0
FOM, ETA = 0.72, 0.85
KIT_KG, KIT_DIMS = 0.200, (0.20, 0.10, 0.05)
BATT_WH, BATT_USABLE = 6 * 3.7 * 10.0, 0.80
FLEET_MAX_KG, N_DRONES, SURVIVORS = 25.0, 3, 10
CRUISE_MS = 10.0
HOVER_RPM = 4300.0              # 17 in prop at ~1.3-1.6 kg thrust (EST)

# bought parts, grams (data sheets; EST where marked)
PARTS = {
    "battery 6S 10000 mAh 25C (Orange)": 1297,
    "Pixhawk 6X standard set (FC + baseboard)": 120,       # EST
    "PM02D power module": 20,
    "GNSS M10 + compass (BotNavigator)": 40,                # EST
    "Raspberry Pi 5 8 GB": 46,
    "Pi 5 active cooler": 23,                               # EST
    "Camera Module 3 + FPC + mount": 25,                    # EST
    "TF02-Pro LiDAR": 50,
    "ELRS BR3 receiver + antennas": 12,                     # EST
    "PDB + 5 V UBEC + 12 V UBEC": 95,                       # EST
    "wiring 12/16 AWG, XT90, connectors": 160,              # EST
}
PER_MOTOR = {"motor RD5008 340KV": 150, "prop P17x5.8": 30, "ESC 60A": 38, "motor mount + clamp": 28}


def prop_area():
    return math.pi * (PROP_D / 2) ** 2


def hover_power(total_kg, n_rotors, coax=False, gap_ratio=0.25):
    t = total_kg * G / n_rotors
    p = n_rotors * t ** 1.5 / math.sqrt(2 * RHO * prop_area()) / (FOM * ETA)
    if coax:
        p *= 1.22
    p *= 1 + 0.06 * max(0.0, 1 - gap_ratio / 0.25)
    return p


def wheelbase_for(layout, gap_ratio):
    """Motor-to-motor diagonal (m) for a tip-to-tip gap of gap_ratio x D."""
    arms = {"quad": 4, "hexa": 6, "x8": 4}[layout]
    adjacent = PROP_D * (1 + gap_ratio)                     # centre distance of neighbours
    r = adjacent / (2 * math.sin(math.pi / arms))           # circumradius
    return 2 * r


def arm_mass_and_dynamics(r_motor, od_mm, wall_mm, hub_r, tip_kg, n_on_arm=1):
    L = max(0.05, r_motor - hub_r)
    od, idd = od_mm / 1000, (od_mm - 2 * wall_mm) / 1000
    area = math.pi / 4 * (od ** 2 - idd ** 2)
    I = math.pi / 64 * (od ** 4 - idd ** 4)
    m_arm = area * (L + 0.04) * CF_RHO                      # +40 mm inside the clamp
    F = MOTOR_MAX_KGF * G * n_on_arm
    defl = F * L ** 3 / (3 * CF_E * I)
    k = 3 * CF_E * I / L ** 3
    f = 1 / (2 * math.pi) * math.sqrt(k / (tip_kg * n_on_arm + 0.236 * m_arm))
    return m_arm, defl, f, L


def evaluate(layout, gap, od, wall, kits, magazine, battery, gear):
    n_mot = {"quad": 4, "hexa": 6, "x8": 8}[layout]
    n_arms = {"quad": 4, "hexa": 6, "x8": 4}[layout]
    coax = layout == "x8"
    wb = wheelbase_for(layout, gap)
    r_m = wb / 2
    hub_w = 0.24 if n_arms == 4 else 0.26                  # centre plates, m
    hub_r = hub_w / 2
    tip_kg = (PER_MOTOR["motor RD5008 340KV"] + PER_MOTOR["prop P17x5.8"] + PER_MOTOR["motor mount + clamp"]) / 1000
    m_arm, defl, f_arm, L = arm_mass_and_dynamics(r_m, od, wall, hub_r, tip_kg, 2 if coax else 1)

    # frame parts
    plates = 2 * hub_w * hub_w * 0.0025 * CF_RHO * 0.62    # 2 x 2.5 mm, 38 % lightening holes
    arm_clamps = n_arms * 0.022
    standoffs = 0.06
    mag_h = kits * KIT_DIMS[2] if magazine == "stack" else (math.ceil(kits / 2) * KIT_DIMS[2]
                                                            if magazine == "2bays" else KIT_DIMS[2])
    mag_mass = {"stack": 0.12 + 0.045, "2bays": 0.17 + 2 * 0.045, "4bays": 0.26 + 4 * 0.045}[magazine]
    mag_mass += 0.02 * kits
    gear_h = mag_h + 0.08                                   # 8 cm clear of the ground for the drop gate
    if battery == "under":
        gear_h = max(gear_h, 0.06 + 0.08)
    gear_mass = (0.10 + 0.6 * gear_h * 0.30) if gear == "skids" else (0.08 + 4 * gear_h * 0.045)
    frame_kg = plates + n_arms * m_arm + arm_clamps + standoffs + mag_mass + gear_mass + 0.05  # +GPS mast

    bought = sum(PARTS.values()) / 1000 + n_mot * sum(PER_MOTOR.values()) / 1000
    empty = bought + frame_kg
    auw = empty + kits * KIT_KG
    twr = n_mot * MOTOR_MAX_KGF * (0.85 if coax else 1.0) / auw
    p_hover = hover_power(auw, n_mot, coax, gap) + 20.0          # + avionics (Pi 5 under load ~12 W)
    p_hover_empty = hover_power(empty, n_mot, coax, gap) + 20.0
    cda = 0.045 + 0.012 * (n_arms - 4) + (0.02 * mag_h / 0.2) + (0.01 if gear == "skids" else 0.006) \
        + (0.006 if battery == "under" else 0.004)
    p_cruise = 0.85 * (p_hover - 20) + 0.5 * RHO * CRUISE_MS ** 3 * cda / ETA + 20
    wh = BATT_WH * BATT_USABLE
    end_hover = wh / p_hover * 60
    end_cruise = wh / p_cruise * 60
    hover_thr = (auw / (n_mot * MOTOR_MAX_KGF * (0.85 if coax else 1.0))) ** (1 / 1.5)   # ~ thrust ~ throttle^1.5
    # CG: a top battery raises it; a stack magazine drops kits from the centre (no CG shift)
    cg_shift_mm = {"stack": 0.0, "2bays": 0.5 * KIT_KG * 0.06 / auw * 1000, "4bays": KIT_KG * 0.09 / auw * 1000}[magazine]
    # stiff-arm rule: first bending mode above the 1P band (>= 1.15 x 1P, so a
    # throttle-up never sweeps through it) and >= 15 % away from blade pass (2P)
    p1 = HOVER_RPM / 60
    margin = min((f_arm - p1) / p1, abs(f_arm - 2 * p1) / (2 * p1)) if f_arm > p1 else -1.0
    fleet_kg = N_DRONES * auw
    ok = (twr >= 2.0 and fleet_kg <= FLEET_MAX_KG and N_DRONES * kits >= SURVIVORS
          and margin >= 0.15 and defl <= 0.002)
    motor_out = layout in ("hexa", "x8")
    return dict(layout=layout, motors=n_mot, tip_gap_D=gap, wheelbase_mm=round(wb * 1000), arm_len_mm=round(L * 1000),
                arm_tube=f"{od}x{wall}", kits=kits, magazine=magazine, battery=battery, gear=gear,
                frame_kg=round(frame_kg, 3), empty_kg=round(empty, 3), auw_kg=round(auw, 3),
                thrust_to_weight=round(twr, 2), hover_throttle=round(hover_thr, 2),
                hover_w=round(p_hover), cruise_w=round(p_cruise), g_per_w=round(auw * 1000 / (p_hover - 20), 1),
                endurance_hover_min=round(end_hover, 1), endurance_cruise_min=round(end_cruise, 1),
                arm_tip_deflection_mm=round(defl * 1000, 2), arm_freq_hz=round(f_arm, 1),
                freq_margin=round(margin, 2), cg_shift_per_drop_mm=round(cg_shift_mm, 1),
                magazine_height_mm=round(mag_h * 1000), gear_height_mm=round(gear_h * 1000),
                fleet_kg=round(fleet_kg, 2), motor_out_survivable=motor_out, feasible=ok,
                servos=dict(stack=1, **{"2bays": 2, "4bays": 4})[magazine])


def score(r):
    """Higher is better. Endurance first (it buys margin for the 30-min window and
    for wind), then robustness and simplicity."""
    if not r["feasible"]:
        return -1e9
    s = r["endurance_cruise_min"]                       # minutes of cruise on the 80 % usable pack
    s += 1.5 * min(r["thrust_to_weight"], 3.0)          # control authority in gusts
    s += 2.0 if r["motor_out_survivable"] else 0.0      # a motor failure is survivable
    s -= 0.6 * (r["servos"] - 1)                        # each extra servo = another failure point
    s -= 0.05 * r["cg_shift_per_drop_mm"]
    s += 2.0 * min(r["freq_margin"], 0.5)               # arm resonance clear of 1P / 2P
    s -= 0.3 * (r["motors"] - 4)                        # parts, cost, wiring
    return round(s, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    a = ap.parse_args()
    rows = []
    for combo in itertools.product(("quad", "hexa", "x8"), (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
                                   ((20, 1.0), (22, 1.0), (25, 1.0), (25, 1.5), (30, 1.5)),
                                   (3, 4, 5), ("stack", "2bays", "4bays"), ("top", "under"),
                                   ("skids", "legs")):
        lay, gap, (od, wall), kits, mag, bat, gear = combo
        r = evaluate(lay, gap, od, wall, kits, mag, bat, gear)
        r["score"] = score(r)
        rows.append(r)
    rows.sort(key=lambda r: -r["score"])
    feas = [r for r in rows if r["feasible"]]
    best = feas[0]
    best_by_layout = {}
    for r in feas:
        best_by_layout.setdefault(r["layout"], r)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(n_combinations=len(rows), n_feasible=len(feas), best=best,
                   best_by_layout=best_by_layout, top10=feas[:10],
                   infeasible_reasons=_why_not(rows)), open(os.path.join(a.out, "frame_study.json"), "w"), indent=1)
    print(f"{len(rows)} combinations, {len(feas)} feasible")
    for r in [best] + [v for k, v in best_by_layout.items() if v is not best]:
        print(json.dumps({k: r[k] for k in ("layout", "wheelbase_mm", "arm_tube", "kits", "magazine", "battery",
                                             "gear", "auw_kg", "thrust_to_weight", "hover_w",
                                             "endurance_cruise_min", "arm_freq_hz", "score")}))
    return best


def _why_not(rows):
    c = {"thrust_to_weight < 2": 0, "fleet over 25 kg": 0, "fewer than 10 kits in 3 drones": 0,
         "arm resonance below 1.15x 1P or near 2P": 0, "arm bends > 2 mm at full thrust": 0}
    for r in rows:
        if r["thrust_to_weight"] < 2:
            c["thrust_to_weight < 2"] += 1
        if r["fleet_kg"] > FLEET_MAX_KG:
            c["fleet over 25 kg"] += 1
        if N_DRONES * r["kits"] < SURVIVORS:
            c["fewer than 10 kits in 3 drones"] += 1
        if r["freq_margin"] < 0.15:
            c["arm resonance below 1.15x 1P or near 2P"] += 1
        if r["arm_tip_deflection_mm"] > 2:
            c["arm bends > 2 mm at full thrust"] += 1
    return c


if __name__ == "__main__":
    main()
