"""The on-drone perception service.

    # scout, in flight (Pi 5 + AI HAT+ + Camera Module 3)
    python -m rakshak_ml.runtime.service --config configs/deploy.yaml --drone D1 --role scout

    # delivery quad: same service, strict threshold, height follows the descent
    python -m rakshak_ml.runtime.service --config configs/deploy.yaml --drone D2 --role confirm

    # on a laptop, replaying images with the ONNX/PyTorch model
    python -m rakshak_ml.runtime.service --drone D1 --role scout \
        --source data/built/test_frames --weights runs/sar/weights/selected.pt --height 40

Loop: grab frame (+ mid-exposure timestamp) -> detect (tiles, merge) ->
send one JSON message per frame over UDP to the flight software -> log it ->
save some frames for the next training round -> send a small annotated JPEG
for the GCS live view.

Height above ground: the service converts it to GSD so the model always sees
people at the size it was trained on. Flight software sends updates as JSON
to the control port: {"height_agl_m": 15.2}. If no update arrives, the
configured height is used.

Failure behaviour: if the camera or the model throws, the service sends a
"failed" status every second and keeps retrying. It never sends a fake
"nobody here". Perception has no authority over the aircraft; the flight
software decides what to do when perception is down.
"""

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import yaml

from rakshak_ml.runtime import schema
from rakshak_ml.runtime.detector import TiledDetector, frame_gsd_cm


class HeightListener(threading.Thread):
    def __init__(self, port, initial):
        super().__init__(daemon=True)
        self.height = initial
        self.port = port
        self.updated = None

    def run(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", self.port))
        while True:
            data, _ = s.recvfrom(4096)
            try:
                h = float(json.loads(data)["height_agl_m"])
                if 1.0 <= h <= 200.0:
                    self.height, self.updated = h, time.monotonic()
            except Exception:
                pass


def _model_tag(weights):
    p = Path(weights)
    meta = (p if p.is_dir() else p.parent) / "BUNDLE.json"
    if meta.exists():
        return f"rakshak_person@{json.loads(meta.read_text())['model_sha256'][:8]}"
    return p.name


def _preview(frame, dets, width, quality):
    import cv2
    s = width / frame.shape[1]
    small = cv2.resize(frame, (width, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    for d in dets:
        x0, y0, x1, y1 = (int(v * s) for v in d.box)
        cv2.rectangle(small, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 0, 255), 2)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok and len(buf) < 60000 else None


def run(cfg, drone, role, source=None, weights=None, height=None, max_frames=None,
        backend=None, realtime=False, loop=False, footage_gsd_cm=None):
    """Run the loop; returns the number of frames processed (replay mode).

    realtime / loop: replay a video like a live camera (see VideoFileSource).
    footage_gsd_cm: the video's own ground sample distance, for footage shot at
    an unknown height; the frame role still follows the live height updates."""
    res = {}
    try:
        return _run(cfg, drone, role, source, weights, height, max_frames, backend, res,
                    realtime, loop, footage_gsd_cm)
    finally:
        for k in ("sock", "log"):
            try:
                res[k].close()
            except Exception:
                pass


def frame_role(role, height_agl_m, split=27.5):
    """Role to stamp on one frame: fixed for scout/confirm, by height for auto."""
    if role != "auto":
        return role
    return "confirm" if height_agl_m is not None and height_agl_m < split else "scout"


def _run(cfg, drone, role, source, weights, height, max_frames, backend, res,
         realtime=False, loop=False, footage_gsd_cm=None):
    import cv2
    from rakshak_ml.runtime.backends import load_backend
    from rakshak_ml.runtime.sources import ImageFolderSource, PiCameraSource, VideoFileSource

    dc, cc, oc = cfg["detector"], cfg["camera"], cfg["output"]
    weights = weights or dc["weights"]
    thr_file = Path(dc.get("thresholds", ""))
    thr = json.loads(thr_file.read_text()) if thr_file.is_file() else \
        {"scout_conf": 0.25, "confirm_conf": 0.5}
    # auto: one drone both searches (40 m) and confirms (15 m). Detect at the
    # recall-first scout threshold; each frame is labelled by the current height
    # and the flight software applies confirm_conf itself before releasing a kit.
    conf = thr["scout_conf"] if role in ("scout", "auto") else thr["confirm_conf"]
    split = cfg["flight"].get("confirm_below_m", 27.5)

    sock = res["sock"] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (oc["udp_host"], oc["udp_port"])
    prev_dest = (oc["udp_host"], oc["preview_udp_port"]) if oc.get("preview_udp_port") else None
    log_dir = Path(oc["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(oc["save_dir"]) / f"{drone}_{time.strftime('%Y%m%d_%H%M%S')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    log = res["log"] = open(log_dir / f"{drone}_{role}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", "a")

    def send(msg):
        b = schema.encode(msg)
        try:
            sock.sendto(b, dest)
        except OSError:
            pass
        log.write(b.decode())
        log.flush()

    hl = HeightListener(oc["udp_port"] + 2, height or cfg["flight"]["height_agl_m"])
    hl.start()

    det = None
    frame_no = 0
    last_status = 0.0
    failures = 0
    while True:
        stage = "model"
        try:
            if det is None:
                be = backend or load_backend(weights, imgsz=dc["tile"])
                det = TiledDetector(be, train_gsd_cm=dc["train_gsd_cm"], tile=dc["tile"],
                                    overlap=dc["overlap"], conf=conf, iou=dc["nms_iou"],
                                    seam_ios=dc["seam_ios"],
                                    whole_frame=bool(dc.get("whole_frame", False)))
                model = _model_tag(weights)
                # warm-up: the first inference loads graphs / allocates buffers
                # and can take seconds -- do it before reporting "ok"
                import numpy as np
                det.detect(np.zeros((cc["height"], cc["width"], 3), np.uint8),
                           gsd_cm=det.train_gsd_cm)
            stage = "camera"
            if source is None:
                src = PiCameraSource(cc["width"], cc["height"], cc["fps"], cc["exposure_us"],
                                     cc.get("analogue_gain"), cc.get("lens_position", 0.0))
            elif Path(source).is_dir():
                src = ImageFolderSource(source, fps=cc["fps"] if max_frames is None else None)
            else:
                src = VideoFileSource(source, fps=cc["fps"], realtime=realtime, loop=loop)
            send(schema.status_msg(drone, role, "ok", "started", time.monotonic()))
            for frame, t_exp in src:
                stage = "infer"
                t0 = time.perf_counter()
                gsd = footage_gsd_cm or frame_gsd_cm(hl.height, frame.shape[1], cc["hfov_deg"])
                dets = det.detect(frame, gsd_cm=gsd)
                st = dict(det.last_stats)
                st["total"] = round((time.perf_counter() - t0) * 1e3, 2)
                send(schema.detections_msg(drone, frame_role(role, hl.height, split), frame_no,
                                           t_exp, frame.shape[1],
                                           frame.shape[0], gsd, model, conf, dets, st))
                if dets or frame_no % max(1, oc.get("save_frames_every", 10)) == 0:
                    cv2.imwrite(str(save_dir / f"{frame_no:06d}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                if prev_dest:
                    jpg = _preview(frame, dets, oc.get("preview_width", 480),
                                   oc.get("preview_quality", 60))
                    if jpg:
                        try:
                            sock.sendto(jpg, prev_dest)
                        except OSError:
                            pass
                now = time.monotonic()
                if now - last_status >= 1.0:
                    send(schema.status_msg(drone, role, "ok", f"{st['total']} ms/frame", now))
                    last_status = now
                frame_no += 1
                failures = 0
                if max_frames and frame_no >= max_frames:
                    src.close()
                    log.close()
                    return frame_no
            src.close()
            if source is not None:          # replay finished
                log.close()
                return frame_no
        except KeyboardInterrupt:
            log.close()
            return frame_no
        except Exception as e:            # keep telling the flight software
            failures += 1
            send(schema.status_msg(drone, role, "failed", f"{stage}: {repr(e)[:200]}",
                                   time.monotonic()))
            # reload the model if it failed to load, or inference keeps failing
            # (e.g. the accelerator dropped off the PCIe bus)
            if stage == "model" or (stage == "infer" and failures >= 3):
                det = None
            if source is not None and failures >= 5:
                log.close()
                raise
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description="On-drone perception service")
    ap.add_argument("--config", default="configs/deploy.yaml")
    ap.add_argument("--drone", required=True)
    ap.add_argument("--role", choices=["scout", "confirm", "auto"], default="scout",
                    help="auto: search + confirm on one drone, chosen per frame by height")
    ap.add_argument("--source", help="image folder or video file instead of the Pi camera")
    ap.add_argument("--weights", help="override detector.weights")
    ap.add_argument("--height", type=float, help="height above ground, m (override)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--realtime", action="store_true", help="video: play at the camera fps in real time")
    ap.add_argument("--loop", action="store_true", help="video: start again at the end")
    ap.add_argument("--footage-gsd", type=float, metavar="CM",
                    help="video shot at an unknown height: its cm/px (the role still follows height)")
    ap.add_argument("--port", type=int, help="override output.udp_port (detections); "
                    "height on port+2, preview on port+1")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.port:
        cfg["output"]["udp_port"] = a.port
        cfg["output"]["preview_udp_port"] = a.port + 1
    n = run(cfg, a.drone, a.role, a.source, a.weights, a.height, a.max_frames,
            realtime=a.realtime, loop=a.loop, footage_gsd_cm=a.footage_gsd)
    print(f"processed {n} frames")


if __name__ == "__main__":
    main()
