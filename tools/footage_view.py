"""What the drone camera recognises in a recorded flood video.

    python tools/footage_view.py footage/clip.mp4 --weights <model>.pt --gsd 2.0 --out runs/footage_view

Runs rakshak-ml's on-drone detector (same tiling, GSD rescale, NMS and
threshold as the perception service) on the video at the camera rate (3 fps by
default) and writes:
  annotated.mp4   the frames with every person box and its confidence
  frames.jsonl    detections per frame (as the service would send them)
  summary.json    frames, frames with a person, boxes, confidence spread
--gsd is the footage's cm per pixel (estimate it from a person's size: a
standing adult seen from above is about 45 cm across the shoulders). The
detector rescales the frame so people look the size it was trained on.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gsd", type=float, default=2.25, help="footage cm per pixel")
    ap.add_argument("--conf", type=float, default=0.25, help="scout threshold (service default)")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    ap.add_argument("--seconds", type=float, help="only this much of the video")
    ap.add_argument("--width", type=int, default=1280, help="annotated video width")
    ap.add_argument("--label", default="", help="text in the corner, e.g. the source")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", time.strftime("footage_view_%Y%m%d_%H%M%S")))
    a = ap.parse_args(argv)
    import cv2
    from rakshak_ml.runtime.backends import load_backend
    from rakshak_ml.runtime.detector import TiledDetector
    os.makedirs(a.out, exist_ok=True)
    det = TiledDetector(load_backend(a.weights, imgsz=640), train_gsd_cm=2.25, tile=640,
                        overlap=0.2, conf=a.conf, iou=0.5, seam_ios=0.6)
    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / a.fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * src_fps))
    last = n_src if a.seconds is None else int((a.start + a.seconds) * src_fps)
    writer = None
    log = open(os.path.join(a.out, "frames.jsonl"), "w")
    frames = with_person = boxes = 0
    confs, ms = [], []
    i = int(a.start * src_fps)
    while i < last:
        ok, frame = cap.read()
        if not ok:
            break
        if (i - int(a.start * src_fps)) % step == 0:
            t0 = time.perf_counter()
            dets = det.detect(frame, gsd_cm=a.gsd)
            ms.append((time.perf_counter() - t0) * 1000)
            frames += 1
            boxes += len(dets)
            with_person += bool(dets)
            confs += [d.conf for d in dets]
            log.write(json.dumps({"frame": i, "t": round(i / src_fps, 2), "detections": [
                dict(box=[round(v, 1) for v in d.box], conf=round(d.conf, 3)) for d in dets]}) + "\n")
            s = a.width / frame.shape[1]
            img = cv2.resize(frame, (a.width, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
            for d in dets:
                x0, y0, x1, y1 = (int(v * s) for v in d.box)
                cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 0, 255), 2)
                cv2.putText(img, f"person {d.conf:.2f}", (x0 - 3, max(14, y0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            hud = f"t={i / src_fps:5.1f}s  {len(dets)} person(s)  {ms[-1]:.0f} ms"
            for (txt, y) in ((hud, 26), (a.label, img.shape[0] - 14)):
                if txt:
                    cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                tmp = os.path.join(a.out, "annotated_raw.mp4")
                writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        i += 1
    cap.release()
    log.close()
    if writer is not None:
        writer.release()
        os.system(f"ffmpeg -y -loglevel error -i '{os.path.join(a.out, 'annotated_raw.mp4')}' "
                  f"-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "
                  f"'{os.path.join(a.out, 'annotated.mp4')}' && rm '{os.path.join(a.out, 'annotated_raw.mp4')}'")
    confs.sort()
    s = dict(video=os.path.basename(a.video), weights=os.path.basename(a.weights), gsd_cm=a.gsd,
             conf_threshold=a.conf, frames=frames, frames_with_person=with_person, boxes=boxes,
             conf_median=round(confs[len(confs) // 2], 3) if confs else None,
             conf_max=round(confs[-1], 3) if confs else None,
             ms_per_frame=round(sum(ms) / len(ms)) if ms else None)
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    main()
