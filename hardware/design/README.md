# Drone frame: design study and CAD (12 Dec 2026)

![3/4 view](cad/render/iso.png)

**Pick: quad X, 733 mm motor to motor, 25 × 1.0 mm carbon arms, four kits in one centre stack with one
servo gate, battery on top, four splayed legs.** Estimated 4.66 kg with 4 kits, thrust to weight 2.6,
hover ~446 W, ~24 min cruise at 10 m/s on 80 % of the 6S 10 Ah pack.

All numbers are estimates from data-sheet masses and momentum theory (figure of merit 0.72, motor+ESC
efficiency 0.85). Weigh the built drone and run a thrust-stand test, then re-run the study.

## The study (`frame_study.py`)

3,240 combinations of the parts we can change, each checked against hard rules and scored:

| Choice | Options |
| --- | --- |
| Layout | quad X, hexa X, coaxial X8 (same RD5008 motor and 17 in prop) |
| Prop tip gap | 0.05, 0.10, 0.15, 0.20, 0.25, 0.30 × prop diameter (sets the wheelbase) |
| Arm tube | 20×1.0, 22×1.0, 25×1.0, 25×1.5, 30×1.5 mm carbon |
| Kits per drone | 3, 4, 5 |
| Magazine | one stack + 1 servo, 2 bays, 4 bays |
| Battery | on top, underneath |
| Landing gear | skids, 4 legs |

Hard rules (a design that breaks one is out):

| Rule | Designs out |
| --- | --- |
| Arm's first bending mode below 1.15 × rotor speed at hover, or within 15 % of blade-pass | 2,376 |
| Fewer than 10 kits on 3 drones (3 per drone) | 1,080 |
| Arm tip bends more than 2 mm at full thrust | 360 |
| Thrust to weight below 2, or fleet over 25 kg | 0 |

576 passed. Score = cruise minutes + gust margin (thrust/weight) + motor-out survival + arm frequency margin
− extra servos − centre-of-gravity shift per drop − extra motors.

| Best of each layout | Wheelbase | Arms | Weight | T/W | Hover | Cruise time |
| --- | --- | --- | --- | --- | --- | --- |
| **Quad X** | 733 mm | 25×1.0 | 4.66 kg | 2.58 | 446 W | **24.4 min** |
| Hexa X | 907 mm | 30×1.5 | 5.56 kg | 3.24 | 490 W | 21.7 min |
| Coaxial X8 | 763 mm | 30×1.5 | 5.76 kg | 3.54 | 519 W | 21.4 min |

The hexa would survive a motor failure, but costs 3 minutes, 0.9 kg and two more motors, ESCs and props than
the parts list has. A 763 mm quad flies 0.2 min longer but is wider for the same score.

```bash
python hardware/design/frame_study.py          # writes results/frame_study.json
```

## The CAD (`cad_drone.py`, CadQuery)

Every dimension is a parameter in `P` at the top of the file. Re-generate after measuring the parts:

```bash
pip install cadquery
python hardware/design/cad_drone.py --out hardware/design/cad
python hardware/design/render_cad.py            # PNG views (needs vtk; run under xvfb-run on Linux)
```

Files in `cad/`:

| File | Use |
| --- | --- |
| `rakshakx_drone.step` | full assembly: Fusion 360, SolidWorks, FreeCAD, Onshape |
| `rakshakx_drone.glb` | 3D web viewer |
| `part_plate.stl`, `part_plate_cut.dxf` | centre plate, for CNC or laser cutting the carbon sheet |
| `render/*.png` | 3/4, front, side, top, underneath |

Layout: two 240 mm carbon plates 45 mm apart hold the arms. Between them: Pixhawk 6X (rear), Pi 5 with
cooler (front), PDB. On top: battery on a strap tray, GNSS on a 150 mm mast at the back (away from the
power wires). Below: the kit magazine in the centre, so the balance does not change as kits drop. Camera
and TF02-Pro on a front bracket. Legs splay sideways so they stay out of the camera's view.

Checks the script runs (`checks()`):

| Check | Result |
| --- | --- |
| Prop tip to prop tip | 86 mm |
| Camera view clear of the magazine | 20 mm margin |
| Camera view clear of the legs | 35 mm margin |
| Kit gate above ground when landed | 68 mm |
| Foot stance | 250 × 470 mm |
| Size with props | 830 × 830 × 510 mm |

## Before building

- The magazine and gate are a concept: the team's real drop mechanism may differ. Change `kit`, `kits`
  and the magazine section of `cad_drone.py`.
- Check motor rotation and prop direction against the ArduPilot quad-X motor order.
- Keep the GNSS mast; the compass must stay away from the battery and power wires.
