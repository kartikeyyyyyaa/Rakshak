"""Camera-in-the-loop mission test: the brain flies on REAL detector output.

Instead of the sim's mock detector, every drone renders what its camera would
see from its current position (2304 x 1296 px, 66 deg HFOV, 40 m -> 2.26 cm/px)
over a synthetic flood field with real people pasted in, runs the YOLO model on
that frame, and turns each box into a geotag (Fix) for the brain. The 15 m
confirm look is a second YOLO pass on a low-altitude render. Everything after
the detector -- fusion, auction, confirm, wind-corrected drop, traffic,
landing -- is the unchanged brain.

    python3 tools/camera_loop.py --weights selected.pt \
        --people ../rakshak-ml/data/built_visdrone_check/test_frames \
        --out results/camera_loop

Writes run.json (per-step states, every detector frame and its boxes) that
tools/render_camera_loop.py turns into a video, plus the mission report.

What this tests: the whole camera -> detector -> geotag -> brain chain, live.
What it does NOT prove: the detector's real accuracy -- the field is generated
and the people are pasted photos. For that, run rakshak-ml's demo on your own
flight video (see STATUS.md).
"""

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402
import strategy_study as study  # noqa: E402
from brain.geolocation import Fix  # noqa: E402
from synthetic_field import make_field, person_bank, paste_decoy  # noqa: E402

CAM_W, CAM_H = 2304, 1296
HFOV = math.radians(66.0)
PPM = 1.0 / 0.0226          # field resolution = camera GSD at 40 m
PAD = 40.0                   # m of generated ground beyond the search area (cameras see past the fence)


def footprint(alt):
    w = 2 * alt * math.tan(HFOV / 2)
    return w, w * CAM_H / CAM_W


class Camera:
    def __init__(self, field, kits, pad=PAD):
        self.field, self.kits, self.pad = field, kits, pad

    def render(self, cx, cy, alt, t, size=(CAM_W, CAM_H)):
        from PIL import Image, ImageDraw
        w, h = footprint(alt)
        px, py = cx + self.pad, cy + self.pad
        box = [int((px - w / 2) * PPM), int((py - h / 2) * PPM),
               int((px + w / 2) * PPM), int((py + h / 2) * PPM)]
        im = self.field.crop(box).resize(size, Image.BILINEAR)
        d = ImageDraw.Draw(im)
        sx, sy = size[0] / w, size[1] / h
        for (tk, kx, ky) in self.kits:          # survival kits already on the ground
            if tk <= t:
                u, v = (kx - cx + w / 2) * sx, (ky - cy + h / 2) * sy
                r = 0.22 * sx
                d.rectangle([u - r, v - r, u + r, v + r], fill=(255, 120, 0), outline=(90, 40, 0))
        return im

    def to_world(self, cx, cy, alt, u, v, size=(CAM_W, CAM_H)):
        w, h = footprint(alt)
        return cx + (u / size[0] - 0.5) * w, cy + (v / size[1] - 0.5) * h


class Detector:
    def __init__(self, weights, conf, imgsz):
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz
        self.n, self.secs = 0, 0.0

    def __call__(self, im, imgsz=None, conf=None):
        t0 = time.time()
        r = self.model.predict(im, imgsz=imgsz or self.imgsz, conf=self.conf if conf is None else conf,
                               classes=[0], verbose=False)[0]
        self.n += 1
        self.secs += time.time() - t0
        return [((x0 + x1) / 2, (y0 + y1) / 2, float(c), (x0, y0, x1, y1))
                for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--people", required=True, help="rakshak-ml test_frames folder (held-out)")
    ap.add_argument("--strategy", default="S1")
    ap.add_argument("--size", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.10, help="scout threshold (confirm stage filters)")
    ap.add_argument("--confirm-conf", type=float, default=0.12)
    ap.add_argument("--hz", type=float, default=1.5, help="detector frames per second per drone")
    ap.add_argument("--imgsz", type=int, default=2304)
    ap.add_argument("--out", default="results/camera_loop")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from swarm import Swarm
    code, label, roles, defer = next(s for s in study.STRATEGIES if s[0] == args.strategy)
    study.AREA.update(study.area_overrides(args.size))
    study._apply(dict(study.STUDY, DEFER_DELIVERY=defer, **study.AREA))
    world = study.build(roles, args.seed)

    # the ground the cameras see
    rng = random.Random(args.seed)
    field = make_field(config.WORLD_W + 2 * PAD, PPM, seed=args.seed,
                       home=(config.HOME[0] + PAD, config.HOME[1] + PAD))
    bank = person_bank(args.people, min_h=24, max_n=200, seed=args.seed)
    from PIL import Image, ImageDraw, ImageFilter
    for i, s in enumerate(world.survivors):
        c = bank[i % len(bank)]
        mask = Image.new("L", c.size, 0)
        ImageDraw.Draw(mask).ellipse([c.width * 0.1, c.height * 0.04, c.width * 0.9, c.height * 0.96], fill=255)
        field.paste(c, (int((s.x + PAD) * PPM - c.width / 2), int((s.y + PAD) * PPM - c.height / 2)),
                    mask.filter(ImageFilter.GaussianBlur(2)))
    for i, z in enumerate(world.decoys):
        paste_decoy(field, z.x + PAD, z.y + PAD, PPM, rng, i % 3)
    field.save(os.path.join(args.out, "field.jpg"), quality=88)

    kits = []
    cam = Camera(field, kits)
    det = Detector(args.weights, args.conf, args.imgsz)
    frames, confirms, last = [], [], {}
    sigma2 = 1.2 ** 2          # GSD + pose-at-exposure + attitude error, m^2

    def perceive(w, d):
        d.perception_ok = True
        if d.state == "DROP" or not d.flying:
            return []
        if w.t - last.get(d.id, -9) < 1.0 / args.hz:
            return []
        last[d.id] = w.t
        im = cam.render(d.x, d.y, config.SCOUT_ALT, w.t)
        boxes = det(im)
        fixes, rec = [], []
        for (u, v, c, b) in boxes:
            x, y = cam.to_world(d.x, d.y, config.SCOUT_ALT, u, v)
            fixes.append(Fix(x, y, sigma2, sigma2, 0.0, c, drone_id=d.id, t=round(w.t, 2),
                             evidence=f"{d.id}/frame{det.n}"))
            rec.append([round(x, 2), round(y, 2), round(c, 3)])
        frames.append(dict(t=round(w.t, 2), drone=d.id, x=round(d.x, 2), y=round(d.y, 2),
                           alt=config.SCOUT_ALT, dets=rec))
        return fixes

    jit = random.Random(args.seed + 99)

    def confirm_look(d, track, served=()):
        # the hovering drone is never exactly still: each look is a new frame
        hx, hy = d.x + jit.gauss(0, 0.6), d.y + jit.gauss(0, 0.6)
        im = cam.render(hx, hy, config.CONFIRM_ALT, world.t)
        # multi-scale: at 15 m a person is ~2.7x bigger than at 40 m, so the
        # frame is also run at a smaller input size (people back at the pixel
        # size the model was trained on); boxes from both passes are pooled
        boxes = det(im, imgsz=1280, conf=args.confirm_conf) + det(im, imgsz=864, conf=args.confirm_conf)
        cand = []
        for (u, v, c, _) in boxes:
            x, y = cam.to_world(hx, hy, config.CONFIRM_ALT, u, v)
            if any(math.hypot(x - kx, y - ky) <= 2.5 for kx, ky in served):
                continue                      # that person already has a kit beside them
            cand.append((math.hypot(x - track.x, y - track.y), x, y, c))
        cand = [c for c in cand if c[0] <= 6.0]
        ok = bool(cand)
        fix = min(cand)[1:3] if cand else None
        confirms.append(dict(t=round(world.t, 2), drone=d.id, track=track.id, x=round(d.x, 2),
                             y=round(d.y, 2), present=ok, fix=fix,
                             dets=[[round(v, 2) for v in cam.to_world(hx, hy, config.CONFIRM_ALT, u, v)] + [round(c, 3)]
                                   for (u, v, c, _) in boxes]))
        return ok, fix

    world.confirm_look = confirm_look
    orig_landed = world.kit_landed

    def kit_landed(impact, track=None):
        kits.append((world.t, impact[0], impact[1]))
        return orig_landed(impact, track)
    world.kit_landed = kit_landed

    sw = Swarm(world, perceive=perceive)
    steps = []
    t0 = time.time()
    while not sw.ended and world.t < config.MAX_TIME:
        sw.step(config.DT)
        steps.append(dict(
            t=round(world.t, 2),
            d=[[d.id, round(d.x, 2), round(d.y, 2), d.state, getattr(d, "phase", None) or "",
                d.kits, round(d.battery, 1), d.act] for d in world.drones],
            tr=[[t.id, round(t.x, 2), round(t.y, 2), t.status, t.hits] for t in sw.registry.tracks],
            cov=round(sw.coverage.fraction(), 3)))
        if len(steps) % 300 == 0:
            print(f"  t={world.t:5.0f}s  frames={det.n}  {time.time() - t0:5.0f}s wall", flush=True)
    m = sw.metrics()
    truth = [dict(id=s.id, x=s.x, y=s.y, served=s.served) for s in world.survivors]
    out = dict(strategy=code, label=label, seed=args.seed, size=config.WORLD_W, home=config.HOME,
               ppm=PPM, pad=PAD, weights=os.path.basename(args.weights), conf=args.conf,
               steps=steps, frames=frames, confirms=confirms, kits=kits, truth=truth,
               decoys=[dict(x=z.x, y=z.y) for z in world.decoys],
               events=[[round(t, 1), k, msg] for (t, k, msg) in world.events],
               metrics={k: v for k, v in m.items() if k not in ("score_detail", "traffic")},
               detector=dict(frames=det.n, mean_s=round(det.secs / max(1, det.n), 3)))
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(out, f)
    print(f"\n{code}: {m['rescued']}/{m['total']} survivors kitted, mission {m['time']:.0f} s, "
          f"score {m['score']}, {det.n} detector frames ({det.secs / max(1, det.n):.2f} s each)")


if __name__ == "__main__":
    main()
