"""Throughput benchmark: can this board keep up with the mission?

    python -m rakshak_ml.bench --weights models/deploy/rakshak_person_hailo_model \
        --width 2304 --height 1296 --seconds 120

Feeds synthetic frames of the flight size through the real TiledDetector
(same tiling and merging as in flight) and reports frames/s, per-stage
latency and SoC temperature. Run it on the Pi with the HAT, the cooler and
the case you will fly. Run it for the full 30 min mission once
(--seconds 1800) to see that the cooler holds the clock without throttling.

Pi 5 CPU (no AI HAT), NCNN export, compare both modes and keep the faster one
that still finds the people (tools/flood_test/evaluate_video.py, with and
without --tiles):

    python -m rakshak_ml.bench --weights models/deploy/rakshak_person_ncnn_model --whole-frame
    python -m rakshak_ml.bench --weights <640 px NCNN export>

The frame rate it needs depends on the search speed: every ground point must
be in config.VIEWS_MIN (3) frames, so fps >= 3 x speed / 29 m at 40 m
(10 m/s -> 1.03 fps). The report prints the fastest search speed this board allows.
"""

import argparse
import statistics
import time
from pathlib import Path


def soc_temp_c():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(p.read_text()) / 1000.0
    except Exception:
        return None


def throttled():
    """Raspberry Pi firmware throttle flags (vcgencmd), or None elsewhere."""
    import subprocess
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"], text=True)
        return int(out.strip().split("=")[1], 16)
    except Exception:
        return None


def bench(weights, width, height, seconds, gsd_cm=None, train_gsd_cm=2.25, backend=None,
          target_fps=None, whole_frame=False, speed_ms=10.0, views=3.0, along_m=29.2):
    import numpy as np
    from rakshak_ml.runtime.backends import load_backend
    from rakshak_ml.runtime.detector import TiledDetector
    be = backend or load_backend(weights, imgsz=640)
    det = TiledDetector(be, train_gsd_cm=train_gsd_cm, whole_frame=whole_frame)
    target_fps = target_fps or views * speed_ms / along_m
    rng = np.random.default_rng(0)
    frame = rng.integers(40, 200, (height, width, 3), dtype=np.uint8)
    det.detect(frame, gsd_cm=gsd_cm)               # warm-up (graph load, caches)
    totals, infers, temps = [], [], []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        det.detect(frame, gsd_cm=gsd_cm)
        totals.append(time.perf_counter() - t0)
        infers.append(det.last_stats["infer_ms"])
        t = soc_temp_c()
        if t is not None:
            temps.append(t)
    fps = len(totals) / sum(totals)
    p95 = sorted(totals)[int(0.95 * (len(totals) - 1))]
    res = dict(backend=be.name, frame=f"{width}x{height}", tiles=det.last_stats["tiles"],
               frames=len(totals), fps=round(fps, 2),
               ms_p50=round(statistics.median(totals) * 1e3, 1), ms_p95=round(p95 * 1e3, 1),
               infer_ms_per_tile=round(statistics.median(infers) / det.last_stats["tiles"], 2),
               temp_max_c=max(temps) if temps else None, throttled_flags=throttled(),
               mode="whole frame" if whole_frame else "tiles",
               max_search_speed_ms=round(fps * along_m / views, 1),
               passes=fps >= target_fps)
    for k, v in res.items():
        print(f"{k:>18}: {v}")
    print(f"\n{'PASS' if res['passes'] else 'FAIL'}: need >= {target_fps:.2f} frames/s for "
          f"{views:g} looks at every point at {speed_ms:g} m/s")
    return res


def main():
    ap = argparse.ArgumentParser(description="On-device throughput benchmark")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--width", type=int, default=2304)
    ap.add_argument("--height", type=int, default=1296)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--gsd-cm", type=float, help="frame GSD (default: training GSD)")
    ap.add_argument("--whole-frame", action="store_true", help="one inference per frame (CPU mode)")
    ap.add_argument("--speed", type=float, default=10.0, help="planned search speed, m/s")
    a = ap.parse_args()
    bench(a.weights, a.width, a.height, a.seconds, a.gsd_cm, whole_frame=a.whole_frame, speed_ms=a.speed)


if __name__ == "__main__":
    main()
