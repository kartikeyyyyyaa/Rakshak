"""Build the training dataset: scale-matched, tiled, split by flight.

    python -m rakshak_ml.data.prepare --config configs/datasets.yaml --out data/built

Why it exists (defect D5 in the perception audit): the drone runs the
detector on native-resolution 640 px tiles of a frame taken at a known ground
sample distance (GSD). If training images show people at a different pixel
size, the model learns the wrong scale and loses recall on exactly the small
targets that matter. So every source image is:

  1. rescaled so its GSD matches the flight GSD (with a little random jitter
     so the model tolerates +/- a few metres of altitude);
  2. cut into the SAME overlapping 640 px tiles the runtime uses;
  3. labelled per tile: a person mostly inside the tile is a label, a
     sliver cut by the tile edge is greyed out (it is neither a clean
     positive nor true background), as are "ignore" regions and people too
     small to learn;
  4. assigned to train / val / test by its GROUP (site + session), never by
     frame, so near-duplicate frames cannot leak into evaluation.

Test groups are written as FULL rescaled frames (not tiles) because the final
evaluation runs the flight pipeline -- tiling, merging, thresholds -- on whole
frames. A calibration set for INT8 export is drawn from our own flights.
"""

import argparse
import csv
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from rakshak_ml.boxes import GTBox, tiles
from rakshak_ml.data.formats import read_source
from rakshak_ml.data import weather


def _h(*parts):
    """Deterministic hash in [0, 1)."""
    d = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(d[:12], 16) / float(1 << 48)


def target_person_px(t):
    return t["person_length_m"] * 100.0 / t["gsd_cm"]


def base_scale(src, samples, t):
    """Scale factor taking this source's pixels to the flight GSD."""
    if "gsd_cm" in src:
        return float(src["gsd_cm"]) / float(t["gsd_cm"])
    if "person_px" in src:
        return target_person_px(t) / float(src["person_px"])
    if src.get("scale") == "auto":
        sides = [b.long_side for s in samples for b in s.boxes]
        if not sides:
            raise ValueError(f"{src['name']}: scale=auto but no boxes to measure")
        return target_person_px(t) / statistics.median(sides)
    raise ValueError(f"{src['name']}: give gsd_cm, person_px or scale: auto")


def assign_split(src, group, split_cfg):
    if group in split_cfg.get("test_groups", []):
        return "test"
    if group in split_cfg.get("val_groups", []):
        return "val"
    if "split" in src:                    # force a whole source to one split
        return src["split"]
    pct = src.get("auto_val_pct", 0)
    if pct and _h("val", group) * 100 < pct:
        return "val"
    return "train"


def scale_box(b, s):
    return GTBox(b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s, b.pose)


def plan_tiles(boxes, ignore, w, h, t):
    """Per tile: (rect, labels[(cx,cy,bw,bh) tile-px], masks[rect img-px])."""
    from rakshak_ml.boxes import area, intersection
    out = []
    for rect in tiles(w, h, t["tile"], t["overlap"]):
        labels, masks = [], []
        for b in boxes:
            if b.long_side < t["min_box_px"]:
                masks.append(b.box)
                continue
            vis = intersection(b.box, rect) / max(area(b.box), 1e-9)
            if vis <= 0:
                continue
            if vis >= t["min_visible"]:
                x0, y0 = max(b.x0, rect[0]), max(b.y0, rect[1])
                x1, y1 = min(b.x1, rect[2]), min(b.y1, rect[3])
                labels.append(((x0 + x1) / 2 - rect[0], (y0 + y1) / 2 - rect[1],
                               x1 - x0, y1 - y0))
            else:
                masks.append((max(b.x0, rect[0]), max(b.y0, rect[1]),
                               min(b.x1, rect[2]), min(b.y1, rect[3])))
        for g in ignore:
            if intersection(g.box, rect) > 0:
                masks.append(g.box)
        out.append((rect, labels, masks))
    return out


def _load_scaled(path, s):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"unreadable image {path}")
    if abs(s - 1.0) > 1e-3:
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)),
                               max(1, round(img.shape[0] * s))), interpolation=interp)
    return img


def _fill(img, rect, colour):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = colour


def build(cfg, out, verbose=True):
    import cv2
    t = cfg["target"]
    split_cfg = cfg.get("split", {})
    rng = random.Random(t.get("seed", 0))
    out = Path(out)
    for sub in ("images", "labels"):
        for sp in ("train", "val"):
            (out / sub / sp).mkdir(parents=True, exist_ok=True)
    (out / "test_frames").mkdir(parents=True, exist_ok=True)
    (out / "calib" / "images").mkdir(parents=True, exist_ok=True)

    # ---- pass 1: read every source, decide scale, split and tiles --------
    jobs = []          # (sample, scale, split, src, base_scale)
    for src in cfg["sources"]:
        if not Path(src["path"]).exists():
            if src.get("optional"):
                print(f"[skip] {src['name']}: {src['path']} not found (optional)")
                continue
            raise FileNotFoundError(f"{src['name']}: {src['path']}")
        samples = read_source(src)
        cap = src.get("max_images")      # caps TRAINING images only
        if cap:
            tr = [x for x in samples if assign_split(src, x.group, split_cfg) == "train"]
            rest = [x for x in samples if assign_split(src, x.group, split_cfg) != "train"]
            if len(tr) > cap:
                pool = [x for x in tr if x.boxes] or tr      # prefer images with people
                pool.sort(key=lambda x: _h("cap", x.image, t.get("seed", 0)))
                samples = pool[:cap] + rest
        s0 = base_scale(src, samples, t)
        if s0 > t.get("max_upscale", 2.0):
            print(f"[warn] {src['name']}: needs x{s0:.2f} upscale (> max_upscale); "
                  f"clamped -- its people will look blurrier than in flight")
            s0 = t.get("max_upscale", 2.0)
        for smp in samples:
            sp = assign_split(src, smp.group, split_cfg)
            j = t.get("scale_jitter", 0.0) if sp != "test" else 0.0
            s = s0 * (1.0 + j * (2 * _h("jit", smp.image, t.get("seed", 0)) - 1))
            jobs.append((smp, s, sp, src, s0))
        if verbose:
            print(f"[read] {src['name']}: {len(samples)} images, "
                  f"{sum(len(x.boxes) for x in samples)} people, scale x{s0:.3f}")

    if not any(j[2] == "val" for j in jobs):
        groups = sorted({j[0].group for j in jobs if j[2] == "train"})
        pick = {g for g in groups if _h("autoval", g) < 0.1} or set(groups[:1])
        print(f"[warn] no validation groups configured; using {len(pick)} train "
              f"group(s) as val: {sorted(pick)[:5]}")
        jobs = [(a, b, "val" if a.group in pick else sp, d, e) for a, b, sp, d, e in jobs]

    plans = []         # (job_idx, rect, labels, masks)
    for ji, (smp, s, sp, src, _) in enumerate(jobs):
        if sp == "test":
            continue
        w, h = round(smp.width * s), round(smp.height * s)
        boxes = [scale_box(b, s) for b in smp.boxes]
        ign = [scale_box(b, s) for b in smp.ignore]
        for rect, labels, masks in plan_tiles(boxes, ign, w, h, t):
            plans.append((ji, rect, labels, masks))

    # keep every positive tile; sample empty tiles to the target ratio
    keep = []
    for sp in ("train", "val"):
        pos = [p for p in plans if jobs[p[0]][2] == sp and p[2]]
        emp = [p for p in plans if jobs[p[0]][2] == sp and not p[2]]
        r = t.get("empty_tile_ratio", 0.35)
        n_emp = min(len(emp), int(round(len(pos) * r / max(1e-9, 1 - r)))) if pos else len(emp)
        rng.shuffle(emp)
        keep += pos + emp[:n_emp]
    by_job = defaultdict(list)
    for p in keep:
        by_job[p[0]].append(p)

    # ---- pass 2: load each image once, write its tiles -------------------
    manifest = []
    calib_pool = []
    for ji, plist in sorted(by_job.items()):
        smp, s, sp, src, _ = jobs[ji]
        img = _load_scaled(smp.image, s)
        colour = [int(c) for c in img.reshape(-1, 3).mean(axis=0)]
        stem = f"{src['name']}__{hashlib.md5(smp.image.encode()).hexdigest()[:10]}"
        for _, rect, labels, masks in plist:
            crop = img[rect[1]:rect[3], rect[0]:rect[2]].copy()
            for m in masks:
                _fill(crop, (m[0] - rect[0], m[1] - rect[1], m[2] - rect[0], m[3] - rect[1]),
                      colour)
            name = f"{stem}_{rect[0]}_{rect[1]}"
            ip = out / "images" / sp / f"{name}.jpg"
            fx = weather.pick(name, t.get("weather_aug", 0.0)) if sp == "train" else None
            if fx:                         # blur / haze / rain / low light / glare (weather.py)
                crop = weather.apply(crop, fx, name)
            cv2.imwrite(str(ip), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            tw, th = crop.shape[1], crop.shape[0]
            with open(out / "labels" / sp / f"{name}.txt", "w") as f:
                for cx, cy, bw, bh in labels:
                    f.write(f"0 {cx / tw:.6f} {cy / th:.6f} {bw / tw:.6f} {bh / th:.6f}\n")
            manifest.append(dict(tile=str(ip.relative_to(out)), split=sp, source=src["name"],
                                 group=smp.group, image=smp.image, scale=round(s, 4),
                                 x0=rect[0], y0=rect[1], x1=rect[2], y1=rect[3],
                                 people=len(labels), weather=fx or ""))
            if src.get("calib"):
                calib_pool.append(ip)

    # ---- val + test frames: whole rescaled frames (no jitter) + pose labels
    # Val frames let training pick checkpoints by mission recall; test frames
    # are the final, untouched gate.
    test_index = []
    for split_name in ("val", "test"):
        fdir = out / f"{split_name}_frames"
        fdir.mkdir(parents=True, exist_ok=True)
        index = []
        for smp, _, sp, src, s0 in jobs:
            if sp != split_name:
                continue
            img = _load_scaled(smp.image, s0)
            name = f"{src['name']}__{hashlib.md5(smp.image.encode()).hexdigest()[:10]}.jpg"
            cv2.imwrite(str(fdir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            index.append(dict(
                image=f"{split_name}_frames/{name}", source=src["name"], group=smp.group,
                width=img.shape[1], height=img.shape[0], gsd_cm=t["gsd_cm"],
                boxes=[[*(round(v, 2) for v in scale_box(b, s0).box), b.pose]
                       for b in smp.boxes],
                ignore=[[round(v, 2) for v in scale_box(b, s0).box] for b in smp.ignore]))
        (fdir / "index.json").write_text(json.dumps(index, indent=1))
        if split_name == "test":
            test_index = index

    # ---- INT8 calibration set: our own flights first ----------------------
    n_cal = t.get("calib_images", 1024)
    if len(calib_pool) < n_cal:
        others = [out / m["tile"] for m in manifest
                  if Path(out / m["tile"]) not in set(calib_pool)]
        rng.shuffle(others)
        if calib_pool or others:
            print(f"[warn] only {len(calib_pool)} own-flight tiles for calibration; "
                  f"topping up from public data")
        calib_pool += others[:max(0, n_cal - len(calib_pool))]
    rng.shuffle(calib_pool)
    for p in calib_pool[:n_cal]:
        (out / "calib" / "images" / p.name).write_bytes(p.read_bytes())

    # ---- data.yaml, manifest, report -------------------------------------
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "names": {0: "person"}}, sort_keys=False))
    (out / "calib.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "calib/images", "val": "calib/images",
        "names": {0: "person"}}, sort_keys=False))
    with open(out / "manifest.csv", "w", newline="") as f:
        if manifest:
            wr = csv.DictWriter(f, fieldnames=list(manifest[0]))
            wr.writeheader()
            wr.writerows(manifest)
    report = summarise(manifest, test_index, t)
    (out / "dataset_report.md").write_text(report)
    (out / "build_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if verbose:
        print(report)
    return out


def summarise(manifest, test_index, t):
    lines = ["# Dataset report", "",
             f"Target GSD {t['gsd_cm']} cm/px, tiles {t['tile']} px at "
             f"{int(t['overlap'] * 100)}% overlap, scale jitter "
             f"+/-{int(t.get('scale_jitter', 0) * 100)}%.", "",
             "| Split | Tiles | With people | Person labels | Groups |",
             "| --- | --- | --- | --- | --- |"]
    for sp in ("train", "val"):
        rows = [m for m in manifest if m["split"] == sp]
        lines.append(f"| {sp} | {len(rows)} | {sum(1 for m in rows if m['people'])} | "
                     f"{sum(m['people'] for m in rows)} | {len({m['group'] for m in rows})} |")
    lines.append(f"| test (full frames) | {len(test_index)} | "
                 f"{sum(1 for x in test_index if x['boxes'])} | "
                 f"{sum(len(x['boxes']) for x in test_index)} | "
                 f"{len({x['group'] for x in test_index})} |")
    lines += ["", "Person labels count a person once per tile they appear in "
              "(tiles overlap by 20 %); test rows count people per frame.", "",
              "| Source | Train tiles | Val tiles | Person labels |", "| --- | --- | --- | --- |"]
    by = Counter()
    for m in manifest:
        by[(m["source"], m["split"])] += 1
    for src in sorted({m["source"] for m in manifest}):
        ppl = sum(m["people"] for m in manifest if m["source"] == src)
        lines.append(f"| {src} | {by[(src, 'train')]} | {by[(src, 'val')]} | {ppl} |")
    if not test_index:
        lines += ["", "**No test groups configured.** The final evaluation needs at "
                  "least one held-out flight in `split.test_groups`."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--out", default="data/built")
    a = ap.parse_args()
    build(yaml.safe_load(Path(a.config).read_text()), a.out)


if __name__ == "__main__":
    main()
