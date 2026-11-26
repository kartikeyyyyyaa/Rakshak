"""Visual demo: drone frames with the detector's boxes drawn on them.

    # held-out frames with labels -> found / missed / false alarm colouring
    python -m rakshak_ml.demo --weights yolo26n.pt \
        --source data/built_visdrone_check/test_frames --out demo/baseline

    # before vs after, side by side, same frames
    python -m rakshak_ml.demo --weights yolo26n.pt --compare runs/sar/weights/selected.pt \
        --source data/built/test_frames --out demo/before_after

    # any folder of photos or a flight video (no labels): boxes only
    python -m rakshak_ml.demo --weights selected.pt --source flight.mp4 --height 40 --out demo/flight

Writes to --out:
  demo.mp4      annotated video (H.264, plays in PowerPoint and browsers)
  frames/       every annotated frame as a JPEG, for slides
  summary.png   grid of the busiest frames
  summary.json  totals: people found, missed, false alarms

Colours: GREEN = person found, YELLOW = person missed, RED = false alarm,
GREY = region nobody can label (ignored). Without labels every box is green.
A strip of zoomed crops under each frame shows the small people, which
are invisible in a downscaled full frame.

The detector runs exactly as in flight (rakshak_ml.runtime.detector).
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

GREEN = (60, 200, 60)
YELLOW = (0, 215, 255)
RED = (40, 40, 230)
GREY = (150, 150, 150)
DARK = (25, 25, 25)
WHITE = (240, 240, 240)


# ---------------------------------------------------------------- inputs
def iter_frames(source, max_frames=None):
    """Yield (name, image, gt_boxes or None, ignore or None)."""
    import cv2
    src = Path(source)
    n = 0
    if src.is_dir() and (src / "index.json").exists():
        for fr in json.loads((src / "index.json").read_text()):
            img = cv2.imread(str(src.parent / fr["image"]))
            if img is None:
                continue
            yield Path(fr["image"]).stem, img, fr["boxes"], fr.get("ignore", [])
            n += 1
            if max_frames and n >= max_frames:
                return
    elif src.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        for p in sorted(x for x in src.rglob("*") if x.suffix.lower() in exts):
            img = cv2.imread(str(p))
            if img is None:
                continue
            yield p.stem, img, None, None
            n += 1
            if max_frames and n >= max_frames:
                return
    else:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise FileNotFoundError(source)
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / 2))   # ~2 frames/s
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield f"t{i:06d}", img, None, None
                n += 1
                if max_frames and n >= max_frames:
                    break
            i += 1
        cap.release()


# ---------------------------------------------------------------- scoring
def classify(dets, gts, ignore, thr):
    """-> (found dets, false-alarm dets, missed gt boxes, hit count)."""
    from rakshak_ml.evaluate import match_frame
    kept = [d for d in dets if d.conf >= thr]
    if gts is None:
        return kept, [], [], None
    hit, fps = match_frame(kept, gts, ignore or [], thr)
    fp_ids = {id(d) for d in fps}
    ignored = [d for d in kept if id(d) not in fp_ids and not _hits_any(d, gts)]
    found = [d for d in kept if id(d) not in fp_ids and d not in ignored]
    missed = [g for g, h in zip(gts, hit) if not h]
    return found, fps, missed, sum(hit)


def _hits_any(d, gts):
    from rakshak_ml.boxes import iou
    for g in gts:
        if iou(d.box, g[:4]) >= 0.3 or (g[0] <= d.cx <= g[2] and g[1] <= d.cy <= g[3]):
            return True
    return False


# ---------------------------------------------------------------- drawing
def _text(img, s, org, scale, colour=WHITE, thick=1, outline=False):
    """outline: dark halo for text drawn over imagery (not needed on dark bars)."""
    import cv2
    if outline:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2,
                    cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def _rect(img, b, colour, thick, pad):
    import cv2
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    cv2.rectangle(img, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), colour, thick, cv2.LINE_AA)


def _crop(img, b, size):
    import cv2
    import numpy as np
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    half = max(32, 1.8 * max(b[2] - b[0], b[3] - b[1]))
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
    c = img[y0:y1, x0:x1]
    if c.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_NEAREST)


def render_panel(img, found, fps, missed, ignore, title, hits, total, width, strip_n=6):
    """One annotated panel: header + frame + zoom strip, `width` px wide."""
    import cv2
    import numpy as np
    s = width / img.shape[1]
    canvas = img.copy()
    thick = max(2, round(2.5 / s))
    pad = max(2, round(3 / s))
    for g in ignore or []:
        _rect(canvas, g, GREY, max(1, thick // 2), 0)
    for g in missed:
        _rect(canvas, g[:4], YELLOW, thick, pad)
    for d in fps:
        _rect(canvas, d.box, RED, thick, pad)
    for d in found:
        _rect(canvas, d.box, GREEN, thick, pad)
    frame = cv2.resize(canvas, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)

    hh = max(40, round(width * 0.035))
    header = np.full((hh, width, 3), DARK, np.uint8)
    fs = hh / 55
    _text(header, title, (10, int(hh * 0.68)), fs * 0.9, WHITE, 2)
    if total is not None:
        msg = f"found {hits}/{total}   missed {total - hits}   false alarms {len(fps)}"
    else:
        msg = f"{len(found)} detections"
    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, 2)
    _text(header, msg, (width - tw - 12, int(hh * 0.68)), fs * 0.8, WHITE, 2)

    # zoom strip: misses first (what we must fix), then found, then false alarms
    picks = [(g[:4], YELLOW, "missed") for g in missed[:2]] + \
            [(d.box, GREEN, f"found {d.conf:.2f}") for d in sorted(found, key=lambda d: d.w * d.h)[:3]] + \
            [(d.box, RED, f"false {d.conf:.2f}") for d in fps[:2]]
    picks = picks[:strip_n]
    cell = width // strip_n
    strip = np.full((cell + hh // 2, width, 3), DARK, np.uint8)
    for i, (b, col, lab) in enumerate(picks):
        c = _crop(img, b, cell - 8)
        x = i * cell + 4
        strip[4:4 + c.shape[0], x:x + c.shape[1]] = c
        cv2.rectangle(strip, (x, 4), (x + c.shape[1] - 1, 4 + c.shape[0] - 1), col, 3)
        _text(strip, lab, (x + 4, cell + hh // 2 - 8), fs * 0.6, col, 1)
    if not picks:
        _text(strip, "nothing to zoom", (10, cell // 2), fs * 0.7, GREY, 1)
    return np.vstack([header, frame, strip])


def legend(width, labels=True):
    import numpy as np
    h = max(30, round(width * 0.022))
    bar = np.full((h, width, 3), DARK, np.uint8)
    items = ([("person found", GREEN), ("person missed", YELLOW), ("false alarm", RED),
              ("ignored region", GREY)] if labels else [("detection", GREEN)])
    x = 12
    fs = h / 45
    import cv2
    for name, col in items:
        cv2.rectangle(bar, (x, h // 4), (x + h // 2, 3 * h // 4), col, -1)
        _text(bar, name, (x + h // 2 + 8, int(h * 0.7)), fs * 0.8, WHITE, 1)
        x += int(width / (len(items) + 0.5))
    return bar


# ---------------------------------------------------------------- main
def _detector(weights, deploy, backend=None):
    from rakshak_ml.runtime.backends import load_backend
    from rakshak_ml.runtime.detector import TiledDetector
    be = backend or load_backend(weights, imgsz=deploy["tile"], conf_floor=0.05)
    return TiledDetector(be, train_gsd_cm=deploy["train_gsd_cm"], tile=deploy["tile"],
                         overlap=deploy["overlap"], iou=deploy.get("nms_iou", 0.5),
                         seam_ios=deploy.get("seam_ios", 0.6))


def _label(weights, name=None):
    if name:
        return name
    p = Path(str(weights))
    return p.parent.parent.name + "/" + p.name if p.parent.name == "weights" else p.name


def run_demo(weights, source, out, compare=None, conf=0.25, compare_conf=None, height=None,
             hfov=66.0, width=1920, fps=2, max_frames=None, deploy=None, names=(None, None),
             backends=(None, None), grid=6):
    import cv2
    import numpy as np
    import yaml
    from rakshak_ml.runtime.detector import frame_gsd_cm
    deploy = deploy or yaml.safe_load(Path("configs/deploy.yaml").read_text())["detector"]
    out = Path(out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    models = [(weights, conf, names[0], backends[0])]
    if compare:
        models.append((compare, compare_conf if compare_conf is not None else conf, names[1],
                       backends[1]))
    dets_ = [(_detector(w, deploy, b), c, _label(w, n)) for w, c, n, b in models]
    panel_w = width // len(dets_)
    totals = [dict(model=lab, conf=c, people=0, found=0, missed=0, false_alarms=0,
                   detections=0) for _, c, lab in dets_]
    shots = []
    per_frame = []
    has_gt = None
    for k, (name, img, gts, ign) in enumerate(iter_frames(source, max_frames)):
        has_gt = gts is not None
        gsd = frame_gsd_cm(height, img.shape[1], hfov) if height else None
        panels = []
        rec = {"frame": k, "name": name, "people": len(gts) if gts is not None else None}
        for (det, c, lab), tot in zip(dets_, totals):
            raw = det.detect(img, gsd_cm=gsd, conf=0.05)
            found, fa, missed, hits = classify(raw, gts, ign, c)
            rec[lab] = {"found": hits if hits is not None else len(found),
                        "false_alarms": len(fa)}
            panels.append(render_panel(img, found, fa, missed, ign, f"{lab}  (conf {c:.2f})",
                                       hits, len(gts) if has_gt else None, panel_w))
            tot["detections"] += len(found) + len(fa)
            if has_gt:
                tot["people"] += len(gts)
                tot["found"] += hits
                tot["missed"] += len(gts) - hits
                tot["false_alarms"] += len(fa)
        hmax = max(p.shape[0] for p in panels)
        panels = [np.vstack([p, np.full((hmax - p.shape[0], p.shape[1], 3), DARK, np.uint8)])
                  for p in panels]
        sheet = np.vstack([np.hstack(panels), legend(panel_w * len(panels), labels=has_gt)])
        cv2.imwrite(str(out / "frames" / f"{k:04d}_{name}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        shots.append((len(gts) if has_gt else totals[0]["detections"], k, name))
        per_frame.append(rec)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1} frames rendered")
    if not shots:
        raise SystemExit(f"no frames read from {source}")

    _video(out / "frames", out / "demo.mp4", fps)
    _grid(out / "frames", out / "summary.png", shots, grid)
    for t in totals:
        if has_gt and t["people"]:
            t["recall"] = round(t["found"] / t["people"], 4)
    (out / "summary.json").write_text(json.dumps(
        {"source": str(source), "frames": len(shots), "labelled": has_gt, "models": totals,
         "per_frame": per_frame}, indent=1))
    for t in totals:
        line = (f"{t['model']}: found {t['found']}/{t['people']} people "
                f"({100 * t.get('recall', 0):.1f}%), {t['false_alarms']} false alarms"
                if has_gt else f"{t['model']}: {t['detections']} detections")
        print(line)
    print(f"[demo] {out}/demo.mp4, {out}/summary.png, {out}/frames/")
    return totals


def _video(frames_dir, dst, fps):
    import cv2
    files = sorted(frames_dir.glob("*.jpg"))
    if shutil.which("ffmpeg"):
        tmp = Path(tempfile.mkdtemp())
        for i, f in enumerate(files):
            (tmp / f"{i:05d}.jpg").symlink_to(f.resolve())
        # even dimensions for yuv420p
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", str(tmp / "%05d.jpg"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
        shutil.rmtree(tmp)
        return
    first = cv2.imread(str(files[0]))
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (first.shape[1], first.shape[0]))
    for f in files:
        im = cv2.imread(str(f))
        vw.write(cv2.resize(im, (first.shape[1], first.shape[0])))
    vw.release()
    print("[demo] ffmpeg not found: wrote MPEG-4 Part 2 video (plays in VLC; "
          "convert to H.264 for PowerPoint)")


def _grid(frames_dir, dst, shots, n):
    import cv2
    import numpy as np
    pick = sorted(shots, key=lambda s: -s[0])[:n]
    imgs = [cv2.imread(str(next(frames_dir.glob(f"{k:04d}_*.jpg")))) for _, k, _ in
            sorted(pick, key=lambda s: s[1])]
    w = 960
    imgs = [cv2.resize(i, (w, round(i.shape[0] * w / i.shape[1]))) for i in imgs]
    h = max(i.shape[0] for i in imgs)
    imgs = [np.vstack([i, np.full((h - i.shape[0], w, 3), DARK, np.uint8)]) for i in imgs]
    cols = 2 if len(imgs) > 1 else 1
    while len(imgs) % cols:
        imgs.append(np.full((h, w, 3), DARK, np.uint8))
    rows = [np.hstack(imgs[r:r + cols]) for r in range(0, len(imgs), cols)]
    cv2.imwrite(str(dst), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description="Annotated demo video and stills")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True,
                    help="prepared frames folder (index.json, labelled), image folder, or video")
    ap.add_argument("--out", default="demo/out")
    ap.add_argument("--compare", help="second model, shown side by side")
    ap.add_argument("--conf", type=float, help="threshold (default: --thresholds or 0.25)")
    ap.add_argument("--compare-conf", type=float)
    ap.add_argument("--thresholds", help="thresholds.json from evaluate (uses scout_conf)")
    ap.add_argument("--height", type=float, help="camera height above ground, m (raw photos/video)")
    ap.add_argument("--hfov", type=float, default=66.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--name", help="label for --weights")
    ap.add_argument("--compare-name", help="label for --compare")
    a = ap.parse_args()
    conf = a.conf
    if conf is None:
        conf = json.loads(Path(a.thresholds).read_text())["scout_conf"] if a.thresholds else 0.25
    run_demo(a.weights, a.source, a.out, a.compare, conf, a.compare_conf, a.height, a.hfov,
             a.width, a.fps, a.max_frames, names=(a.name, a.compare_name))


if __name__ == "__main__":
    main()
