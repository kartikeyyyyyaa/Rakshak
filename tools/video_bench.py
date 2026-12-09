"""Bench-test a detector on a labelled flight video THROUGH OUR OWN STACK.

    python3 tools/video_bench.py --video flood_test_clean.mp4 --labels labels.json \
        --weights ../rakshak-ml/runs/.../selected.pt --rakshak-ml ../rakshak-ml --out results/video_bench

What runs is exactly what flies:
  1. rakshak-ml's on-drone perception service (`python -m rakshak_ml.runtime.service`) reads the
     video with its VideoFileSource at the camera rate in configs/deploy.yaml (3 frames/s), runs
     the tiled detector (640 px tiles, 20 % overlap, seam merge, GSD rescale from 40 m), and sends
     every frame's detections as schema-v1 UDP datagrams -- the same bytes the Pi sends in flight.
  2. This script receives them on a UDP socket and decodes them with the brain's own
     flight/perception_link.decode, keeping only person-class boxes (what PerceptionLink accepts).
  3. Each message's frame number is mapped back to the video frame and scored against labels.json.

The service runs with scout threshold 0.05 so the whole precision/recall curve can be read off;
the operating points are reported at 0.10 / 0.15 / 0.25 and at the team's thresholds.json if given.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from flight.perception_link import decode  # noqa: E402


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _hit(p, g):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    pw, ph = (g[2] - g[0]) * 0.1, (g[3] - g[1]) * 0.1
    return (g[0] - pw <= cx <= g[2] + pw and g[1] - ph <= cy <= g[3] + ph) or _iou(p, g) >= 0.3


def score(records, thresholds):
    """records: [{gt:[[x0,y0,x1,y1,id,situation]], ignore:[[...]], pred:[[x0,y0,x1,y1,conf]]}]"""
    out = {}
    for thr in thresholds:
        tp = fp = n_gt = 0
        by_sit, n_sit, per_person = {}, {}, {}
        for r in records:
            ps = sorted([p for p in r["pred"] if p[4] >= thr and not any(
                g[0] <= (p[0] + p[2]) / 2 <= g[2] and g[1] <= (p[1] + p[3]) / 2 <= g[3] for g in r["ignore"])],
                key=lambda p: -p[4])
            used = set()
            for p in ps:
                cand = [(j, _iou(p, g)) for j, g in enumerate(r["gt"]) if j not in used and _hit(p, g)]
                if cand:
                    used.add(max(cand, key=lambda c: c[1])[0])
                else:
                    fp += 1
            tp += len(used)
            n_gt += len(r["gt"])
            for j, g in enumerate(r["gt"]):
                n_sit[g[5]] = n_sit.get(g[5], 0) + 1
                per_person.setdefault(g[4], 0)
                if j in used:
                    by_sit[g[5]] = by_sit.get(g[5], 0) + 1
                    per_person[g[4]] += 1
        P, R = tp / max(1, tp + fp), tp / max(1, n_gt)
        out[f"{thr:.2f}"] = dict(
            recall=round(R, 3), precision=round(P, 3), tp=tp, fp=fp, gt=n_gt,
            fp_per_frame=round(fp / max(1, len(records)), 3),
            fp_per_ha=round(fp / max(1, len(records)) / FRAME_HA, 2),
            people=len(per_person),
            people_seen_once=round(sum(v >= 1 for v in per_person.values()) / max(1, len(per_person)), 3),
            people_seen_3x=round(sum(v >= config_hits() for v in per_person.values()) / max(1, len(per_person)), 3),
            recall_by_situation={k: round(by_sit.get(k, 0) / n, 3) for k, n in sorted(n_sit.items())})
    return out


def config_hits():
    return 3        # brain/registry: a track is confirmed after 3 sightings


FRAME_HA = (2304 * 0.0225) * (1296 * 0.0225) / 1e4      # one 40 m frame covers ~0.15 ha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", required=True, help=".pt / .onnx / Hailo dir, as rakshak-ml accepts")
    ap.add_argument("--rakshak-ml", required=True, help="path to the rakshak-ml checkout")
    ap.add_argument("--team-thresholds", help="models/deploy/thresholds.json to report the deployed operating point")
    ap.add_argument("--fps", type=float, help="override camera fps (default: deploy.yaml)")
    ap.add_argument("--port", type=int, default=14660, help="bench UDP port (not the flight one)")
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", default="results/video_bench")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import yaml
    rk = os.path.abspath(a.rakshak_ml)
    cfg = yaml.safe_load(open(os.path.join(rk, "configs/deploy.yaml")))
    tmp = tempfile.mkdtemp(prefix="bench_")
    thr_file = os.path.join(tmp, "thresholds.json")
    json.dump({"scout_conf": 0.05, "confirm_conf": 0.5}, open(thr_file, "w"))
    cfg["detector"]["thresholds"] = thr_file
    if a.fps:
        cfg["camera"]["fps"] = a.fps
    cfg["output"].update(udp_host="127.0.0.1", udp_port=a.port, preview_udp_port=None,
                         log_dir=os.path.join(tmp, "logs"), save_dir=os.path.join(tmp, "captures"),
                         save_frames_every=10 ** 9)
    cfg_path = os.path.join(tmp, "deploy_bench.yaml")
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    L = json.load(open(a.labels))
    step = max(1, round(L["fps"] / cfg["camera"]["fps"]))

    msgs, stop = [], threading.Event()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", a.port))
    sock.settimeout(0.5)

    def rx():
        while not stop.is_set():
            try:
                data, _ = sock.recvfrom(1 << 20)
            except socket.timeout:
                continue
            try:
                m = decode(data)
            except Exception:
                continue
            msgs.append(m)
    th = threading.Thread(target=rx, daemon=True)
    th.start()

    t0 = time.time()
    cmd = [sys.executable, "-m", "rakshak_ml.runtime.service", "--config", cfg_path, "--drone", "D1",
           "--role", "scout", "--source", os.path.abspath(a.video), "--weights", os.path.abspath(a.weights),
           "--height", str(L.get("altitude_m", 40))]
    print("running:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=rk, capture_output=True, text=True)
    time.sleep(1.0)
    stop.set()
    th.join()
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-4000:])
        raise SystemExit("perception service failed")
    dets = [m for m in msgs if m["type"] == "detections"]
    status = [m for m in msgs if m["type"] == "status"]
    records = []
    for m in dets:
        k = m["frame"] * step
        if k >= len(L["frames"]):
            continue
        lab = L["frames"][k]
        pred = [[d["cx"] - d["w"] / 2, d["cy"] - d["h"] / 2, d["cx"] + d["w"] / 2, d["cy"] + d["h"] / 2, d["conf"]]
                for d in m["detections"] if d.get("cls", 0) in config.PERSON_CLASSES]
        records.append(dict(frame=k, gt=lab["boxes"], ignore=lab["ignore"], pred=pred,
                            ms=m.get("timing_ms", {}).get("total")))
    thrs = [0.05, 0.10, 0.15, 0.25, 0.40]
    if a.team_thresholds and os.path.exists(a.team_thresholds):
        team = json.load(open(a.team_thresholds))["scout_conf"]
        thrs = sorted(set(thrs + [round(team, 2)]))
    res = dict(name=a.name, weights=os.path.basename(a.weights.rstrip("/")), video=os.path.basename(a.video),
               frames_scored=len(records), camera_fps=cfg["camera"]["fps"], video_step=step,
               ms_per_frame=round(sum(r["ms"] or 0 for r in records) / max(1, len(records)), 1),
               status_messages=len(status), wall_s=round(time.time() - t0, 1),
               thresholds=score(records, thrs))
    json.dump(res, open(os.path.join(a.out, f"bench_{a.name}.json"), "w"), indent=1)
    json.dump(records, open(os.path.join(a.out, f"bench_{a.name}_records.json"), "w"))
    print(f"\n{a.name}: {len(records)} frames through rakshak-ml runtime -> UDP -> brain decoder, "
          f"{res['ms_per_frame']} ms/frame")
    for thr, v in res["thresholds"].items():
        print(f"  conf {thr}: recall {v['recall']:.3f}  precision {v['precision']:.3f}  FP/ha {v['fp_per_ha']:.2f}  "
              f"people seen >=1x {v['people_seen_once']:.2f}  >=3x {v['people_seen_3x']:.2f}")
    print("  by situation @0.10:", res["thresholds"]["0.10"]["recall_by_situation"])


if __name__ == "__main__":
    main()
