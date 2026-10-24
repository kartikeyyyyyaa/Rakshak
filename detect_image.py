"""Run the detector on real images -- your first proof it works.

Point it at an image or a folder. With no fine-tuned weights yet, it uses
pretrained YOLO26 (COCO "person" class), so you get real detections on
aerial photos on day one; after training, pass --weights runs/.../best.pt.

    python3 detect_image.py path/to/aerial.jpg
    python3 detect_image.py path/to/folder --weights train/runs/sar/weights/best.pt
    python3 detect_image.py img.jpg --no-tile --conf 0.3

Outputs annotated copies to ./out/ and prints a JSON line per image.
Requires: pip install -r requirements.txt  (ultralytics + opencv).
"""

import json
import os
import sys

from detector.yolo_detector import YoloDetector


def _images(path):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    if os.path.isdir(path):
        return [os.path.join(path, f) for f in sorted(os.listdir(path))
                if f.lower().endswith(exts)]
    return [path]


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("-")]
    if not args:
        print(__doc__)
        return
    src = args[0]

    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    weights = opt("--weights", "yolo26s.pt")
    conf = float(opt("--conf", "0.25"))
    tile = "--no-tile" not in argv

    try:
        import cv2
    except ImportError:
        print("opencv not installed -> pip install -r requirements.txt")
        return

    det = YoloDetector(weights=weights, conf=conf, tile=tile)
    os.makedirs("out", exist_ok=True)

    for path in _images(src):
        frame = cv2.imread(path)
        if frame is None:
            print(f"skip (unreadable): {path}")
            continue
        dets = det.predict(frame)
        for d in dets:
            x0, y0 = int(d.cx - d.w / 2), int(d.cy - d.h / 2)
            x1, y1 = int(d.cx + d.w / 2), int(d.cy + d.h / 2)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 255), 2)
            cv2.putText(frame, f"{d.conf:.2f}", (x0, max(0, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        out_path = os.path.join("out", os.path.basename(path))
        cv2.imwrite(out_path, frame)
        print(json.dumps({"image": os.path.basename(path),
                          "people": len(dets),
                          "annotated": out_path}))


if __name__ == "__main__":
    main(sys.argv)
