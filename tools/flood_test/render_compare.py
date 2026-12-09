"""Comparison film: pretrained rescue models vs ours on the flood test video."""
import json
import os
import subprocess
import sys

sys.path.insert(0, "/home/claude/video")
sys.path.insert(0, "/home/claude/flood")
import engine as E  # noqa: E402
from engine import W, H, PANEL, LINE, INK, INK2, INK3, ACC, OK, WARN, BAD  # noqa: E402
import render_results as RR  # noqa: E402
from evaluate_video import iou  # noqa: E402

OUT = "/home/claude/flood/out"
P = {n: {r["frame"]: r for r in json.load(open(f"{OUT}/eval/preds_{n}.json"))}
     for n in ("finetuned", "heridal_v8s", "seadronessee_v8s")}


def merge(names, iou_thr=0.4):
    out = []
    for k in sorted(P[names[0]]):
        r = dict(P[names[0]][k])
        allp = [p[:4] + [p[4], n] for n in names for p in P[n][k]["pred"]]
        allp.sort(key=lambda p: -p[4])
        keep = []
        for p in allp:
            dup = next((q for q in keep if iou(p, q) >= iou_thr or (
                abs((p[0] + p[2]) / 2 - (q[0] + q[2]) / 2) < 12 and abs((p[1] + p[3]) / 2 - (q[1] + q[3]) / 2) < 12)), None)
            if dup is None:
                keep.append(p + [1])
            else:
                dup[6] += 1
        r["pred"] = [q[:4] + [min(1.0, q[4] * (1 + 0.25 * (q[6] - 1)))] for q in keep]
        out.append(r)
    return out


def scene_table(path, rows):
    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Pretrained rescue models on the flood video", "Same frames, same scoring, at most 3 false alarms per ha")
        xs = [96, 640, 790, 960, 1130, 1300, 1470, 1640]
        hd = ["model", "AP", "recall", "people 3x", "in water", "swimming", "lying", "under trees"]
        c = E.appear(t, 0.3, 0.5)
        for i, h in enumerate(hd):
            E.text(d, (xs[i], 220), h, 20, "Bold", INK2, c)
        for j, r in enumerate(rows):
            a = E.appear(t, 0.6 + 0.35 * j, 0.5)
            y = 270 + j * 92
            hi = r.get("best")
            E.rrect(d, (80, y - 14, W - 80, y + 66), 12, fill=PANEL, outline=OK if hi else LINE, width=2 if hi else 1, alpha=a)
            E.text(d, (xs[0], y), r["name"], 24, "Bold", OK if hi else INK, a)
            E.text(d, (xs[0], y + 32), r["sub"], 16, "Regular", INK2, a)
            v = r["v"]
            vals = [f"{r['ap']:.2f}", f"{100 * v['recall']:.0f} %", f"{100 * v['people_found_3plus']:.0f} %"] + \
                   [f"{100 * v['recall_by_situation'].get(k, 0):.0f} %" for k in ("water", "swimming", "lying", "occluded")]
            for i, s in enumerate(vals):
                E.text(d, (xs[i + 1], y + 10), s, 26, "Bold", INK, a)
        c2 = E.appear(t, 3.0, 0.6)
        E.text(d, (96, 760), "Swimmers: 0 % -> 44 %. Lying: 0 % -> 61 %. People seen 3 times (what the brain needs): 35 % -> 63 %.", 24, "SemiBold", OK, c2)
        E.text(d, (96, 800), "But not yet the 90 % target: these models were trained for open sea (SeaDronesSee) and mountains (HERIDAL),", 22, "Regular", INK2, c2)
        E.text(d, (96, 834), "so they also fire on debris and trees. The fix is to train ONE YOLO26 on their datasets + ours (Colab recipe in the report),", 22, "Regular", INK2, c2)
        E.text(d, (96, 868), "not to fly three models: an ensemble triples the compute on the Pi.", 22, "Regular", INK2, c2)
        E.text(d, (96, 930), "Pretrained weights: anhtngc/SeaDronesSee_Object_Detection (YOLOv8s, SeaDronesSee) · asanaaa/People_detection (YOLOv8s, HERIDAL).",
               17, "Regular", INK3, c2)
        E.text(d, (96, 956), "Loaded with PyTorch's restricted loader after checking the files contain only standard YOLOv8 layers.", 17, "Regular", INK3, c2)
        E.footer(d)
        return img
    E.render_scene(path, 15.0, draw)


if __name__ == "__main__":
    from evaluate_video import metrics
    L = json.load(open(f"{OUT}/labels.json"))
    bud = json.load(open(f"{OUT}/eval/budget_summary.json"))
    ens = json.load(open(f"{OUT}/eval/ensembles.json"))
    stock = json.load(open(f"{OUT}/eval/metrics_stock.json"))
    sv = stock["thresholds"]["0.05"]
    rows = [
        dict(name="Stock YOLO26n", sub="COCO, not trained for drones", ap=stock["ap"], v=sv),
        dict(name="Ours: YOLO26n fine-tuned", sub="4 CPU epochs on 25 % of VisDrone", ap=bud["finetuned"]["ap"], v=bud["finetuned"]["best"]),
        dict(name="HERIDAL YOLOv8s", sub="mountain search & rescue, 300 epochs", ap=bud["heridal_v8s"]["ap"], v=bud["heridal_v8s"]["best"]),
        dict(name="SeaDronesSee YOLOv8s", sub="swimmers at sea, 50 epochs", ap=bud["seadronessee_v8s"]["ap"], v=bud["seadronessee_v8s"]["best"]),
        dict(name="All three combined", sub="boxes merged across models (study only)", ap=bud["finetuned+heridal_v8s+seadronessee_v8s"]["ap"],
             v=bud["finetuned+heridal_v8s+seadronessee_v8s"]["best"], best=True),
    ]
    scene_table(f"{OUT}/c1_table.mp4", rows)
    thr = bud["finetuned+heridal_v8s+seadronessee_v8s"]["best_thr"]
    RR.scene_live(f"{OUT}/c2_live.mp4", L, merge(["finetuned", "heridal_v8s", "seadronessee_v8s"]),
                  "ours + HERIDAL + SeaDronesSee combined", thr, max_s=60.0)
    with open(f"{OUT}/clist.txt", "w") as f:
        for n in ("c1_table.mp4", "c2_live.mp4"):
            f.write(f"file '{OUT}/{n}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{OUT}/clist.txt",
                    "-c", "copy", "-movflags", "+faststart", f"{OUT}/pretrained_models_comparison.mp4"], check=True)
    print("done")
