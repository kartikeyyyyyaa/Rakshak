"""Parametric CAD of the RakshakX drone (CadQuery), from the frame study's winner.

    pip install cadquery
    python hardware/design/cad_drone.py --out hardware/design/cad

Writes rakshakx_drone.step (assembly, opens in Fusion 360 / SolidWorks / FreeCAD /
Onshape), rakshakx_drone.glb (web viewer), rakshakx_drone.stl and one STL per
made part, for cutting or printing. Every dimension is a parameter in P below,
so the frame can be re-generated after the parts are measured.

Layout (x forward, y left, z up, origin = centre of the bottom plate, mm):
  * quad X, 733 mm motor-to-motor, 25 x 1.0 mm carbon arms clamped between two
    2.5 mm carbon centre plates 47.5 mm apart;
  * between the plates: Pixhawk 6X (rear), Pi 5 + active cooler (front), PDB;
  * on top: the 6S 10 Ah pack on a strap tray, GNSS on a 150 mm mast (rear);
  * below: the kit magazine (4 kits stacked, one servo gate at the bottom) in
    the centre, so a drop does not move the centre of gravity; the Camera
    Module 3 and the TF02-Pro LiDAR on a front bracket, clear of the magazine
    and the legs in the camera's field of view; four splayed legs outside the
    camera cone and the drop path.
"""

import argparse
import math
import os

import cadquery as cq

P = dict(
    wheelbase=733.0, prop_d=431.8, arm_od=25.0, arm_wall=1.0,
    plate=240.0, plate_t=2.5, plate_gap=45.0, plate_corner=30.0,
    motor_d=58.0, motor_h=31.0, mount=(60.0, 42.0, 5.0),
    batt=(170.0, 59.0, 60.0), fc=(110.0, 70.0, 28.0), pi=(85.0, 56.0, 26.0), pdb=(70.0, 60.0, 10.0),
    gps_mast=150.0, gps_d=60.0,
    kit=(200.0, 100.0, 50.0), kits=4, mag_wall=3.0,
    cam=(25.0, 24.0, 12.0), lidar=(69.0, 41.5, 26.0), cam_x=150.0,
    leg_top=(74.0, 74.0), leg_foot=(125.0, 235.0), leg_h=280.0, leg_d=16.0,
    esc=(62.0, 28.0, 12.0),
)


def plate(z):
    p = P
    s = (cq.Workplane("XY").workplane(offset=z)
         .rect(p["plate"], p["plate"]).extrude(p["plate_t"])
         .edges("|Z").fillet(p["plate_corner"]))
    # lightening holes (keep the arm-clamp corners and the middle solid)
    s = (s.faces(">Z").workplane()
         .pushPoints([(x, y) for x in (-55, 0, 55) for y in (-55, 0, 55) if (x, y) != (0, 0)])
         .slot2D(38, 18, 0).cutThruAll())
    return s


def tube(p0, p1, od, wall):
    (x0, y0, z0), (x1, y1, z1) = p0, p1
    v = cq.Vector(x1 - x0, y1 - y0, z1 - z0)
    L = v.Length
    t = cq.Workplane("XY").circle(od / 2).circle(od / 2 - wall).extrude(L)
    z = cq.Vector(0, 0, 1)
    axis = z.cross(v)
    ang = math.degrees(math.acos(max(-1, min(1, z.dot(v) / L))))
    if axis.Length > 1e-9:
        t = t.rotate((0, 0, 0), axis.toTuple(), ang)
    return t.translate((x0, y0, z0))


def box(dims, center, fillet=None):
    b = cq.Workplane("XY").box(*dims).translate(center)
    if fillet:
        b = b.edges("|Z").fillet(fillet)
    return b


def prop(center):
    """Two-blade 17 in prop, simplified."""
    cx, cy, cz = center
    blade = (cq.Workplane("XY").ellipse(P["prop_d"] / 2, 16).extrude(3)
             .translate((cx, cy, cz)))
    hub = cq.Workplane("XY").circle(14).extrude(8).translate((cx, cy, cz - 2))
    return blade.union(hub)


def build():
    p = P
    a = cq.Assembly(name="RakshakX")
    c = {k: cq.Color(*v) for k, v in dict(
        carbon=(0.12, 0.12, 0.13), motor=(0.55, 0.57, 0.6), prop=(0.08, 0.08, 0.09),
        battery=(0.95, 0.5, 0.1), fc=(0.85, 0.85, 0.88), pi=(0.1, 0.55, 0.25), kit=(1.0, 0.42, 0.0),
        mag=(0.3, 0.32, 0.36), sensor=(0.15, 0.3, 0.75), esc=(0.2, 0.2, 0.22), gps=(0.9, 0.9, 0.92),
        foot=(0.9, 0.2, 0.2)).items()}
    zt = p["plate_t"] + p["plate_gap"]                 # bottom of the top plate
    zarm = p["plate_t"] + p["plate_gap"] / 2           # arm centre line
    a.add(plate(0), name="plate_bottom", color=c["carbon"])
    a.add(plate(zt), name="plate_top", color=c["carbon"])
    R = p["wheelbase"] / 2
    for i, ang in enumerate((45, 135, 225, 315)):
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        a.add(tube((70 * ca, 70 * sa, zarm), ((R + 20) * ca, (R + 20) * sa, zarm), p["arm_od"], p["arm_wall"]),
              name=f"arm_{i + 1}", color=c["carbon"])
        clamp = box((44, 40, p["plate_gap"]), (108 * ca, 108 * sa, zarm)).rotate((0, 0, 0), (0, 0, 1), ang)
        a.add(clamp.translate((0, 0, 0)), name=f"arm_clamp_{i + 1}", color=c["esc"])
        mx, my = R * ca, R * sa
        mount = box(p["mount"], (0, 0, 0)).rotate((0, 0, 0), (0, 0, 1), ang).translate(
            (mx, my, zarm + p["arm_od"] / 2 + p["mount"][2] / 2))
        a.add(mount, name=f"motor_mount_{i + 1}", color=c["esc"])
        zm = zarm + p["arm_od"] / 2 + p["mount"][2]
        a.add(cq.Workplane("XY").circle(p["motor_d"] / 2).extrude(p["motor_h"]).translate((mx, my, zm)),
              name=f"motor_{i + 1}", color=c["motor"])
        pr = prop((mx, my, zm + p["motor_h"] + 2)).rotate((mx, my, 0), (mx, my, 1), ang + 90 * (i % 2))
        a.add(pr, name=f"prop_{i + 1}_{'CW' if i % 2 else 'CCW'}", color=c["prop"])
        e = box(p["esc"], (0, 0, 0)).rotate((0, 0, 0), (0, 0, 1), ang).translate(
            (0.55 * R * ca, 0.55 * R * sa, zarm - p["arm_od"] / 2 - p["esc"][2] / 2))
        a.add(e, name=f"esc_{i + 1}", color=c["esc"])
    # electronics between the plates
    a.add(box(p["pdb"], (-10, 0, p["plate_t"] + p["pdb"][2] / 2)), name="pdb_ubecs", color=c["esc"])
    a.add(box(p["fc"], (-62, 0, p["plate_t"] + p["pdb"][2] + p["fc"][2] / 2 + 1), 4), name="pixhawk_6x", color=c["fc"])
    a.add(box(p["pi"], (72, 0, p["plate_t"] + p["pi"][2] / 2 + 2), 3), name="raspberry_pi5_cooler", color=c["pi"])
    # battery tray + pack on top
    zb = zt + p["plate_t"]
    a.add(box(p["batt"], (0, 0, zb + 4 + p["batt"][2] / 2), 6), name="battery_6s_10ah", color=c["battery"])
    for x in (-50, 50):
        a.add(box((22, p["batt"][1] + 8, p["batt"][2] + 8), (x, 0, zb + p["batt"][2] / 2 + 4)).cut(
            box((24, p["batt"][1] + 1, p["batt"][2] + 1), (x, 0, zb + p["batt"][2] / 2 + 4))),
            name=f"battery_strap_{'f' if x > 0 else 'r'}", color=c["esc"])
    # GNSS mast at the rear, away from the power wires
    a.add(cq.Workplane("XY").circle(5).extrude(p["gps_mast"]).translate((-100, 0, zb)), name="gps_mast",
          color=c["carbon"])
    a.add(cq.Workplane("XY").circle(p["gps_d"] / 2).extrude(16).translate((-100, 0, zb + p["gps_mast"])),
          name="gnss_m10_compass", color=c["gps"])
    # kit magazine: 4 kits stacked flat, long side across the body (y), gate at the bottom
    kx, ky, kz = p["kit"]
    w = p["mag_wall"]
    mag_h = p["kits"] * kz + 12
    outer = box((ky + 2 * w + 6, kx + 2 * w + 6, mag_h), (0, 0, -mag_h / 2))
    inner = box((ky + 6, kx + 6, mag_h + 2), (0, 0, -mag_h / 2))
    windows = (cq.Workplane("YZ").pushPoints([(-50, -mag_h / 2), (50, -mag_h / 2)])
               .rect(70, mag_h - 50).extrude(200, both=True))
    a.add(outer.cut(inner).cut(windows), name="kit_magazine", color=c["mag"])
    for k in range(p["kits"]):
        a.add(box((ky, kx, kz - 2), (0, 0, -6 - kz / 2 - k * kz)), name=f"kit_{k + 1}", color=c["kit"])
    a.add(box((40, 20, 36), (ky / 2 + w + 23, 0, -mag_h + 14)), name="gate_servo", color=c["esc"])
    a.add(box((ky + 2 * w + 6, kx + 2 * w + 6, 3), (0, 0, -mag_h - 1.5)).cut(
        box((ky - 4, kx - 4, 6), (0, 0, -mag_h - 1.5))), name="gate_frame", color=c["mag"])
    # front sensor bracket: camera looks straight down, LiDAR beside it
    br = box((70, 110, 3), (p["cam_x"] - 10, 0, -1.5))
    a.add(br, name="sensor_bracket", color=c["carbon"])
    a.add(box(p["cam"], (p["cam_x"], 0, -3 - p["cam"][2] / 2)), name="camera_module_3", color=c["sensor"])
    a.add(box(p["lidar"], (p["cam_x"] - 12, 45, -3 - p["lidar"][2] / 2)), name="lidar_tf02_pro", color=c["sensor"])
    # four legs splayed sideways: wide stance, and outside the camera's view
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        top = (sx * p["leg_top"][0], sy * p["leg_top"][1], 0)
        foot = (sx * p["leg_foot"][0], sy * p["leg_foot"][1], -p["leg_h"])
        a.add(tube(top, foot, p["leg_d"], 1.0), name=f"leg_{i + 1}", color=c["carbon"])
        a.add(cq.Workplane("XY").sphere(14).translate(foot), name=f"foot_{i + 1}", color=c["foot"])
    a.add(box((25, 15, 8), (-60, -85, -30)), name="elrs_br3_receiver", color=c["esc"])
    return a


def checks():
    """Geometry checks: prop clearance, camera view, drop path, ground clearance."""
    p = P
    out = {}
    adj = p["wheelbase"] / math.sqrt(2)
    out["prop_tip_gap_mm"] = round(adj - p["prop_d"], 1)
    mag_h = p["kits"] * p["kit"][2] + 12
    mag_half_x = (p["kit"][1] + 2 * p["mag_wall"] + 6) / 2
    cam_z = -3 - p["cam"][2]
    # camera: 66 deg across (y), 41 deg along (x); is anything inside the cone?
    ta, tc = math.tan(math.radians(41 / 2)), math.tan(math.radians(66 / 2))
    d_mag = (-mag_h) - cam_z
    out["camera_clear_of_magazine_mm"] = round((p["cam_x"] - abs(d_mag) * ta) - mag_half_x, 1)
    worst = 1e9
    for k in range(101):                               # front-left leg, top -> foot
        f = k / 100
        x = p["leg_top"][0] + f * (p["leg_foot"][0] - p["leg_top"][0])
        y = p["leg_top"][1] + f * (p["leg_foot"][1] - p["leg_top"][1])
        d = f * p["leg_h"] - cam_z
        if d <= 0:
            continue
        inside_x = abs(x - p["cam_x"]) <= d * ta
        margin_y = (abs(y) - p["leg_d"] / 2) - d * tc
        worst = min(worst, margin_y if inside_x else 1e9)
    out["camera_clear_of_legs_mm"] = round(worst, 1) if worst < 1e8 else "never in view"
    out["kit_drop_ground_clearance_mm"] = round(p["leg_h"] - mag_h, 1)
    out["stance_mm"] = (2 * p["leg_foot"][0], 2 * p["leg_foot"][1])
    return out


def made_parts():
    """Parts to cut / print, as separate STLs."""
    return {"plate": plate(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "cad"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assy = build()
    step = os.path.join(a.out, "rakshakx_drone.step")
    assy.save(step)
    glb = os.path.join(a.out, "rakshakx_drone.glb")
    assy.save(glb)
    comp = assy.toCompound()
    cq.exporters.export(cq.Workplane().add(comp), os.path.join(a.out, "rakshakx_drone.stl"), tolerance=0.3,
                        angularTolerance=0.3)
    for name, part in made_parts().items():
        cq.exporters.export(part, os.path.join(a.out, f"part_{name}.stl"))
        cq.exporters.export(part.section(P["plate_t"] / 2), os.path.join(a.out, f"part_{name}_cut.dxf"))
    bb = comp.BoundingBox()
    print(f"wrote {step}, {glb}; size {bb.xlen:.0f} x {bb.ylen:.0f} x {bb.zlen:.0f} mm")
    print("checks:", checks())


if __name__ == "__main__":
    main()
