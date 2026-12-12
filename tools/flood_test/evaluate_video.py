"""Score a person detector on the flood test video (decoded H.264 frames vs exact ground truth).

    python3 evaluate_video.py --video out/flood_test_clean.mp4 --labels out/labels.json \
        --weights selected.pt --name finetuned --step 6 --out out/eval

Matching: a detection counts as a person found when its centre falls inside the (10 % padded)
true box or IoU >= 0.3 -- for the brain what matters is a geotag on the person, not a tight box.
Detections centred in an `ignore` region (real objects in the photos we could not label) are dropped.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np


def frames(video, w, h, step):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    k = 0
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        if k % step == 0:
            yield k, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        k += 1
    p.wait()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def hit(p, g):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    pw, ph = (g[2] - g[0]) * 0.1, (g[3] - g[1]) * 0.1
    return (g[0] - pw <= cx <= g[2] + pw and g[1] - ph <= cy <= g[3] + ph) or iou(p, g) >= 0.3


def match(preds, gts, ignore, thr):
    """Greedy by confidence. Returns (tp list of gt idx, fp count, matched pred idx->gt idx)."""
    ps = [(i, p) for i, p in enumerate(preds) if p[4] >= thr]
    ps = [(i, p) for i, p in ps if not any(g[0] <= (p[0] + p[2]) / 2 <= g[2] and g[1] <= (p[1] + p[3]) / 2 <= g[3]
                                          for g in ignore)]
    ps.sort(key=lambda ip: -ip[1][4])
    used, pairs, fp = set(), {}, 0
    for i, p in ps:
        best, bi = -1, None
        for j, g in enumerate(gts):
            if j in used or not hit(p, g):
                continue
            s = iou(p, g) + 1
            if s > best:
                best, bi = s, j
        if bi is None:
            fp += 1
        else:
            used.add(bi)
            pairs[i] = bi
    return used, fp, pairs


def metrics(records, thresholds=(0.05, 0.10, 0.15, 0.25, 0.40)):
    out = {}
    n_gt = sum(len(r["gt"]) for r in records)
    for thr in thresholds:
        tp = fp = 0
        cat_tp, cat_n = {}, {}
        seen = {}
        for r in records:
            used, f, _ = match(r["pred"], r["gt"], r["ignore"], thr)
            tp += len(used)
            fp += f
            for j, g in enumerate(r["gt"]):
                cat_n[g[5]] = cat_n.get(g[5], 0) + 1
                seen.setdefault(g[4], [0, 0])
                seen[g[4]][1] += 1
                if j in used:
                    cat_tp[g[5]] = cat_tp.get(g[5], 0) + 1
                    seen[g[4]][0] += 1
        P = tp / max(1, tp + fp)
        R = tp / max(1, n_gt)
        out[f"{thr:.2f}"] = dict(
            precision=round(P, 3), recall=round(R, 3), f1=round(2 * P * R / max(1e-9, P + R), 3),
            tp=tp, fp=fp, gt=n_gt, fp_per_frame=round(fp / len(records), 3),
            recall_by_situation={c: round(cat_tp.get(c, 0) / cat_n[c], 3) for c in sorted(cat_n)},
            gt_by_situation=cat_n,
            people_found_once=round(sum(1 for v in seen.values() if v[0] >= 1) / max(1, len(seen)), 3),
            people_found_3plus=round(sum(1 for v in seen.values() if v[0] >= 3) / max(1, len(seen)), 3),
            people=len(seen))
    # AP over all confidences (same matching rule)
    allp = []
    for ri, r in enumerate(records):
        used, _, pairs = match(r["pred"], r["gt"], r["ignore"], 0.0)
        for i, p in enumerate(r["pred"]):
            if any(g[0] <= (p[0] + p[2]) / 2 <= g[2] and g[1] <= (p[1] + p[3]) / 2 <= g[3] for g in r["ignore"]):
                continue
            allp.append((p[4], i in pairs))
    allp.sort(key=lambda x: -x[0])
    tps = np.cumsum([1 if t else 0 for _, t in allp])
    fps = np.cumsum([0 if t else 1 for _, t in allp])
    rec = tps / max(1, n_gt)
    prec = tps / np.maximum(1, tps + fps)
    mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    curve = [(round(float(c), 3), round(float(r_), 3), round(float(p_), 3))
             for (c, _), r_, p_ in list(zip(allp, rec, prec))[:: max(1, len(allp) // 60)]]
    return dict(ap=round(ap, 3), thresholds=out, pr_curve=curve, frames=len(records), gt=n_gt)


def load_model(weights):
    """Ultralytics .pt, or a *_state.pt made by safe_load.py (weights only, no pickled code)."""
    from ultralytics import YOLO
    if not weights.endswith("_state.pt"):
        return YOLO(weights)
    import torch
    from ultralytics.nn.tasks import DetectionModel
    c = torch.load(weights, map_location="cpu", weights_only=True)
    net = DetectionModel(c["yaml"], nc=len(c["names"]), verbose=False)
    net.load_state_dict(c["state"])
    net.names = c["names"]
    net.args = dict(imgsz=640, task="detect")
    net.pt_path = weights
    y = YOLO("yolov8s.yaml", task="detect", verbose=False)
    y.model = net.eval()
    y.overrides.update(task="detect")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--imgsz", type=int, default=2304)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", action="store_true",
                    help="run the on-drone tiled detector (640 px tiles, 20 %% overlap) instead of one "
                         "whole-frame inference at --imgsz")
    ap.add_argument("--save-frames", action="store_true", help="also write rakshak-ml test_frames/ + index.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = json.load(open(a.labels))
    model = load_model(a.weights)
    records, index = [], []
    t0 = time.time()
    if a.save_frames:
        os.makedirs(os.path.join(a.out, "test_frames"), exist_ok=True)
    from PIL import Image
    tiled = None
    if a.tiles:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ml"))
        from rakshak_ml.runtime.backends import load_backend
        from rakshak_ml.runtime.detector import TiledDetector
        tiled = TiledDetector(load_backend(a.weights, imgsz=640, conf_floor=0.05), train_gsd_cm=2.25,
                              tile=640, overlap=0.2, conf=0.05)
    for k, fr in frames(a.video, L["width"], L["height"], a.step):
        lab = L["frames"][k]
        if tiled is not None:
            dets = tiled.detect(fr[..., ::-1].copy(), gsd_cm=None, conf=0.05)
            pred = [[round(d.cx - d.w / 2, 1), round(d.cy - d.h / 2, 1), round(d.cx + d.w / 2, 1),
                     round(d.cy + d.h / 2, 1), round(float(d.conf), 3)] for d in dets]
        else:
            r = model.predict(fr[..., ::-1].copy(), imgsz=a.imgsz, conf=0.05, classes=[0], verbose=False)[0]
            pred = [[round(float(v), 1) for v in b] + [round(float(c), 3)]
                    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        records.append(dict(frame=k, scene=lab["scene"], gt=lab["boxes"], ignore=lab["ignore"], pred=pred))
        if a.save_frames:
            name = f"flood_{k:05d}.jpg"
            Image.fromarray(fr).save(os.path.join(a.out, "test_frames", name), quality=92)
            index.append(dict(image=f"test_frames/{name}", source="flood_synthetic", group=f"flood/{lab['scene']}",
                              width=L["width"], height=L["height"], gsd_cm=2.25,
                              boxes=[g[:4] + [-1] for g in lab["boxes"]]))
        if len(records) % 50 == 0:
            print(f"  {a.name}: {len(records)} frames, {(time.time() - t0) / len(records):.2f} s/frame", flush=True)
    if a.save_frames:
        json.dump(index, open(os.path.join(a.out, "test_frames", "index.json"), "w"))
    m = metrics(records)
    m.update(model=a.name, weights=os.path.basename(a.weights), imgsz=a.imgsz, step=a.step,
             s_per_frame=round((time.time() - t0) / max(1, len(records)), 3))
    json.dump(records, open(os.path.join(a.out, f"preds_{a.name}.json"), "w"))
    json.dump(m, open(os.path.join(a.out, f"metrics_{a.name}.json"), "w"), indent=1)
    t = m["thresholds"]
    print(f"\n{a.name}: AP {m['ap']:.3f} over {m['frames']} frames / {m['gt']} person boxes")
    for thr, v in t.items():
        print(f"  conf {thr}: precision {v['precision']:.3f}  recall {v['recall']:.3f}  FP/frame {v['fp_per_frame']:.2f}  "
              f"people found >=1x {v['people_found_once']:.2f}  >=3x {v['people_found_3plus']:.2f}")
    print("  recall by situation @0.10:", t["0.10"]["recall_by_situation"])


if __name__ == "__main__":
    main()
