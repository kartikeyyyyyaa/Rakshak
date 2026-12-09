"""Mission-level evaluation on held-out FULL frames, run exactly as flown.

    python -m rakshak_ml.evaluate --weights runs/sar/weights/best.pt \
        --frames data/built/test_frames --out reports/eval

Per-tile mAP (what Ultralytics reports while training) is not what decides a
rescue. This runs the flight pipeline (TiledDetector: GSD normalisation,
640 px tiles, seam-aware merge) on whole held-out frames and reports:

  * recall overall, per pose (lying / sitting / standing / dummy), per person
    size in pixels, per source and per group (flight);
  * precision and false alarms per frame and PER HECTARE of ground searched;
  * the scout threshold: highest recall whose false-alarm rate stays under the
    budget; the confirm threshold: lowest threshold reaching the precision
    target (the delivery drone must not drop on a decoy);
  * PASS / FAIL against the acceptance gates in configs/eval.yaml;
  * crops of every miss and every false alarm at the scout threshold, for
    the next labelling round.

Matching: a detection is a hit if IoU >= 0.3 with an unmatched person OR its
centre falls inside the person's box (location matters, box tightness does
not). Detections centred in an ignore region count as neither.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import yaml

from rakshak_ml.classes import POSE_NAMES

SIZE_BINS = [(0, 16), (16, 32), (32, 64), (64, 1e9)]


def _inside(px, py, b):
    return b[0] <= px <= b[2] and b[1] <= py <= b[3]


def match_frame(dets, gts, ignore, thr, iou_thr=0.3):
    """-> (hit flags per gt, list of FP detections) at threshold thr."""
    from rakshak_ml.boxes import iou
    hit = [False] * len(gts)
    fps = []
    for d in sorted((d for d in dets if d.conf >= thr), key=lambda d: -d.conf):
        best, best_score = -1, 0.0
        for gi, g in enumerate(gts):
            if hit[gi]:
                continue
            gb = g[:4]
            score = iou(d.box, gb)
            if score < iou_thr and _inside(d.cx, d.cy, gb):
                score = iou_thr          # centre inside counts as a hit
            if score >= iou_thr and score > best_score:
                best, best_score = gi, score
        if best >= 0:
            hit[best] = True
        elif not any(_inside(d.cx, d.cy, ig) for ig in ignore):
            fps.append(d)
    return hit, fps


def run_detector(det, frames_dir, index, conf_floor):
    import cv2
    out = []
    t0 = time.perf_counter()
    for i, fr in enumerate(index):
        img = cv2.imread(str(Path(frames_dir).parent / fr["image"])) \
            if not Path(fr["image"]).is_absolute() else cv2.imread(fr["image"])
        if img is None:
            raise IOError(f"cannot read {fr['image']}")
        out.append(det.detect(img, gsd_cm=None, conf=conf_floor))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(index)} frames")
    dt = time.perf_counter() - t0
    return out, dt


def sweep(index, all_dets, thresholds):
    rows = []
    for thr in thresholds:
        tp = fn = fp = 0
        ha = 0.0
        for fr, dets in zip(index, all_dets):
            hit, fps = match_frame(dets, fr["boxes"], fr.get("ignore", []), thr)
            tp += sum(hit)
            fn += len(hit) - sum(hit)
            fp += len(fps)
            ha += fr["width"] * fr["height"] * (fr["gsd_cm"] / 100) ** 2 / 1e4
        rec = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rows.append(dict(thr=round(thr, 3), tp=tp, fn=fn, fp=fp, recall=rec,
                         precision=prec, fp_per_frame=fp / max(1, len(index)),
                         fp_per_ha=fp / ha if ha else float("nan")))
    return rows


def breakdown(index, all_dets, thr):
    """Recall split by pose, size, source and group at one threshold."""
    agg = {k: defaultdict(lambda: [0, 0]) for k in ("pose", "size", "source", "group")}
    misses, falses = [], []
    for fi, (fr, dets) in enumerate(zip(index, all_dets)):
        hit, fps = match_frame(dets, fr["boxes"], fr.get("ignore", []), thr)
        for g, h in zip(fr["boxes"], hit):
            side = max(g[2] - g[0], g[3] - g[1])
            size = next(f"{lo}-{hi if hi < 1e8 else 'inf'} px" for lo, hi in SIZE_BINS
                        if lo <= side < hi)
            for k, key in (("pose", POSE_NAMES.get(int(g[4]), str(g[4]))), ("size", size),
                           ("source", fr["source"]), ("group", fr["group"])):
                agg[k][key][0] += int(h)
                agg[k][key][1] += 1
            if not h:
                misses.append((fi, g))
        falses += [(fi, d) for d in fps]
    return agg, misses, falses


def pick_thresholds(rows, fp_per_ha_budget, confirm_precision):
    ok = [r for r in rows if r["fp_per_ha"] <= fp_per_ha_budget]
    scout = max(ok, key=lambda r: (r["recall"], -r["thr"])) if ok else max(rows, key=lambda r: r["thr"])
    good = [r for r in rows if r["precision"] == r["precision"] and r["precision"] >= confirm_precision]
    confirm = min(good, key=lambda r: r["thr"]) if good else max(
        (r for r in rows if r["precision"] == r["precision"]),
        key=lambda r: r["precision"], default=rows[-1])
    return scout, confirm


def check_gates(gates, scout_row, agg):
    res = []

    def rec(k, key):
        h, n = agg[k].get(key, [0, 0])
        return (h / n if n else None), n

    for name, g in gates.items():
        if name == "recall_overall":
            val, n = scout_row["recall"], scout_row["tp"] + scout_row["fn"]
        elif name.startswith("recall_"):
            val, n = rec("pose", name[len("recall_"):])
        elif name == "fp_per_ha":
            val, n = scout_row["fp_per_ha"], 1
        else:
            continue
        if val is None or n == 0:
            res.append((name, g, None, "NO DATA"))
            continue
        ok = val <= g["max"] if "max" in g else val >= g["min"]
        res.append((name, g, val, "PASS" if ok else "FAIL"))
    return res


def save_crops(frames_dir, index, items, out_dir, kind, limit=200, pad=24):
    import cv2
    out_dir = Path(out_dir) / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for n, (fi, obj) in enumerate(items[:limit]):
        fr = index[fi]
        if fi not in cache:
            cache = {fi: cv2.imread(str(Path(frames_dir).parent / fr["image"]))}
        img = cache[fi]
        b = obj[:4] if isinstance(obj, (list, tuple)) else obj.box
        x0, y0 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
        x1, y1 = min(img.shape[1], int(b[2]) + pad), min(img.shape[0], int(b[3]) + pad)
        crop = img[y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (int(b[0]) - x0, int(b[1]) - y0), (int(b[2]) - x0, int(b[3]) - y0),
                      (0, 0, 255) if kind == "false_alarms" else (0, 255, 255), 1)
        tag = f"{getattr(obj, 'conf', 0):.2f}" if kind == "false_alarms" else POSE_NAMES.get(int(obj[4]), "")
        cv2.imwrite(str(out_dir / f"{n:04d}_{Path(fr['image']).stem}_{tag}.jpg"), crop)


def _fmt(v, pct=True):
    if v is None or v != v:
        return "n/a"
    return f"{v * 100:.1f}%" if pct else f"{v:.2f}"


def evaluate(weights, frames_dir, out, eval_cfg, deploy_cfg, backend=None, crops=True):
    from rakshak_ml.runtime.backends import load_backend
    from rakshak_ml.runtime.detector import TiledDetector
    frames_dir = Path(frames_dir)
    index = json.loads((frames_dir / "index.json").read_text())
    if not index:
        raise SystemExit(f"{frames_dir}/index.json has no frames")
    floor = eval_cfg.get("conf_floor", 0.05)
    be = backend or load_backend(weights, imgsz=deploy_cfg["tile"], conf_floor=floor)
    det = TiledDetector(be, train_gsd_cm=deploy_cfg["train_gsd_cm"], tile=deploy_cfg["tile"],
                        overlap=deploy_cfg["overlap"], iou=deploy_cfg.get("nms_iou", 0.5),
                        seam_ios=deploy_cfg.get("seam_ios", 0.6))
    print(f"[eval] {len(index)} frames, backend={be.name}")
    all_dets, secs = run_detector(det, frames_dir, index, floor)
    thrs = [round(floor + 0.05 * i, 3) for i in range(int((0.95 - floor) / 0.05) + 1)]
    rows = sweep(index, all_dets, thrs)
    scout, confirm = pick_thresholds(rows, eval_cfg["fp_per_ha_budget"],
                                     eval_cfg["confirm_precision"])
    agg, misses, falses = breakdown(index, all_dets, scout["thr"])
    gates = check_gates(eval_cfg.get("gates", {}), scout, agg)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pr_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    thresholds = {"scout_conf": scout["thr"], "confirm_conf": confirm["thr"],
                  "note": "chosen on held-out frames by rakshak_ml.evaluate; INT8 "
                          "models score ~0.05 lower -- re-run evaluate on the "
                          "exported model before flying"}
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    metrics = dict(weights=str(weights), frames=len(index), backend=be.name,
                   seconds=round(secs, 1), sec_per_frame=round(secs / len(index), 3),
                   scout=scout, confirm=confirm,
                   breakdown={k: {kk: {"hits": v[0], "n": v[1], "recall": v[0] / v[1]}
                                  for kk, v in d.items()} for k, d in agg.items()},
                   gates=[dict(name=n, gate=g, value=v, result=r) for n, g, v, r in gates])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    L = ["# Evaluation report", "",
         f"Model `{weights}` ({be.name}) on {len(index)} held-out frames "
         f"({sum(len(f['boxes']) for f in index)} people), "
         f"{metrics['sec_per_frame']} s/frame on this machine.", "",
         "## Operating points", "",
         "| Stage | Threshold | Recall | Precision | False alarms / ha | False alarms / frame |",
         "| --- | --- | --- | --- | --- | --- |"]
    for name, r in (("Scout (recall-first)", scout), ("Confirm (precision-first)", confirm)):
        L.append(f"| {name} | {r['thr']:.2f} | {_fmt(r['recall'])} | {_fmt(r['precision'])} | "
                 f"{_fmt(r['fp_per_ha'], False)} | {_fmt(r['fp_per_frame'], False)} |")
    L += ["", "## Acceptance gates (at the scout threshold)", "",
          "| Gate | Target | Value | Result |", "| --- | --- | --- | --- |"]
    for n, g, v, r in gates:
        tgt = f"<= {g['max']}" if "max" in g else f">= {g['min']}"
        L.append(f"| {n} | {tgt} | {_fmt(v, n != 'fp_per_ha')} | **{r}** |")
    for k, title in (("pose", "Recall by pose"), ("size", "Recall by person size"),
                     ("source", "Recall by source"), ("group", "Recall by flight / group")):
        L += ["", f"## {title}", "", "| | People | Found | Recall |", "| --- | --- | --- | --- |"]
        for key, (h, n) in sorted(agg[k].items()):
            L.append(f"| {key} | {n} | {h} | {_fmt(h / n if n else None)} |")
    L += ["", f"Misses at the scout threshold: {len(misses)}. False alarms: {len(falses)}. "
          f"Crops in `misses/` and `false_alarms/` -- label these first next round."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    if crops:
        save_crops(frames_dir, index, misses, out, "misses")
        save_crops(frames_dir, index, falses, out, "false_alarms")
    print("\n".join(L))
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Mission-level evaluation on full frames")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", default="data/built/test_frames")
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--eval-config", default="configs/eval.yaml")
    ap.add_argument("--deploy-config", default="configs/deploy.yaml")
    ap.add_argument("--no-crops", action="store_true")
    a = ap.parse_args()
    evaluate(a.weights, a.frames, a.out,
             yaml.safe_load(Path(a.eval_config).read_text()),
             yaml.safe_load(Path(a.deploy_config).read_text())["detector"],
             crops=not a.no_crops)


if __name__ == "__main__":
    main()
