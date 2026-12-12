"""Export the trained detector and assemble the deploy bundle.

    # any machine: ONNX (CPU fallback, e.g. a delivery quad without a HAT)
    python -m rakshak_ml.export onnx  --weights runs/sar/weights/selected.pt

    # Raspberry Pi 5 WITHOUT an AI HAT (our parts list): NCNN, the fastest CPU
    # format on ARM, at the whole-frame size (one inference per frame, no tiles)
    python -m rakshak_ml.export ncnn  --weights runs/sar/weights/selected.pt

    # Linux x86_64 with the Hailo Dataflow Compiler installed: INT8 HEF
    python -m rakshak_ml.export hailo --weights runs/sar/weights/selected.pt \
        --calib data/built/calib.yaml --arch hailo8      # hailo8l = 13 TOPS board

    # gather model + thresholds + metadata into models/deploy/ for the drones
    python -m rakshak_ml.export bundle --model <exported> --thresholds reports/eval/thresholds.json

The Hailo AI HAT+ runs INT8 only. Calibration uses tiles from OUR flights
(prepare.py writes them to calib/), because out-of-domain calibration costs
accuracy. After exporting, re-run rakshak_ml.evaluate on the exported model
-- on the Pi for a HEF -- and accept it only if recall drops by <= 3 points.
"""

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path


def export_onnx(weights, imgsz=640):
    from ultralytics import YOLO
    out = YOLO(str(weights)).export(format="onnx", imgsz=imgsz, batch=1, dynamic=False,
                                    simplify=True)
    print(f"[export] ONNX: {out}")
    return Path(out)


def whole_frame_size(cam_w=2304, cam_h=1296, max_alt_m=43.0, train_alt_m=40.0):
    """(h, w) input that holds a whole camera frame rescaled to the training GSD,
    up to the highest cruise layer (43 m: 3 drones, 3 m apart), rounded up to 32."""
    s = max(1.0, max_alt_m / train_alt_m)
    return (-(-round(cam_h * s) // 32) * 32, -(-round(cam_w * s) // 32) * 32)


def export_ncnn(weights, imgsz=None):
    """NCNN for the Pi 5 CPU. imgsz None = whole_frame_size(); 640 = per-tile model."""
    from ultralytics import YOLO
    size = imgsz or whole_frame_size()
    out = YOLO(str(weights)).export(format="ncnn", imgsz=size, batch=1)
    print(f"[export] NCNN {size}: {out}  (deploy.yaml: weights = this folder, whole_frame: true)")
    return out


def export_hailo(weights, calib, arch="hailo8", imgsz=640):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise SystemExit("Hailo compilation needs Linux x86_64 with the Hailo Dataflow "
                         "Compiler (DFC v3.x for Hailo-8/8L). It cannot run on the Pi. "
                         "Install the DFC wheel from the Hailo Developer Zone.")
    import importlib.util
    if importlib.util.find_spec("hailo_sdk_client") is None:
        raise SystemExit("hailo_sdk_client not importable: pip install the Hailo Dataflow "
                         "Compiler wheel (hailo_dataflow_compiler-3.x) first.")
    from ultralytics import YOLO
    out = YOLO(str(weights)).export(format="hailo", name=arch, imgsz=imgsz, data=str(calib))
    print(f"[export] Hailo ({arch}): {out}")
    return Path(out)


def _sha(path):
    p = Path(path)
    h = hashlib.sha256()
    files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def bundle(model, thresholds, out="models/deploy", meta=None, name="rakshak_person"):
    """Copy an exported model + thresholds + metadata into one folder.

    Hailo exports are directories (HEF + metadata.yaml); keep them whole.
    """
    model, out = Path(model), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if model.is_dir():
        # Ultralytics recognises an exported folder by its suffix: keep the kind
        kind = "ncnn" if model.name.endswith("_ncnn_model") else "hailo"
        dst = out / f"{name}_{kind}_model"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(model, dst)
    else:
        dst = out / f"{name}{model.suffix}"
        shutil.copy2(model, dst)
    shutil.copy2(thresholds, out / "thresholds.json")
    meta_src = Path(meta) if meta else model.parent / "model_meta.json"
    if meta_src.exists():
        shutil.copy2(meta_src, out / "model_meta.json")
    manifest = {"model": dst.name, "model_sha256": _sha(dst),
                "thresholds": json.loads(Path(thresholds).read_text())}
    (out / "BUNDLE.json").write_text(json.dumps(manifest, indent=2))
    print(f"[bundle] {out}: {dst.name}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Export and bundle the detector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("onnx")
    o.add_argument("--weights", required=True)
    o.add_argument("--imgsz", type=int, default=640)
    n = sub.add_parser("ncnn")
    n.add_argument("--weights", required=True)
    n.add_argument("--imgsz", type=int, nargs="+", help="h w (default: whole frame up to 43 m); 640 = tiles")
    h = sub.add_parser("hailo")
    h.add_argument("--weights", required=True)
    h.add_argument("--calib", default="data/built/calib.yaml")
    h.add_argument("--arch", default="hailo8", choices=["hailo8", "hailo8l"])
    h.add_argument("--imgsz", type=int, default=640)
    b = sub.add_parser("bundle")
    b.add_argument("--model", required=True)
    b.add_argument("--thresholds", required=True)
    b.add_argument("--meta")
    b.add_argument("--out", default="models/deploy")
    a = ap.parse_args()
    if a.cmd == "onnx":
        export_onnx(a.weights, a.imgsz)
    elif a.cmd == "ncnn":
        export_ncnn(a.weights, tuple(a.imgsz) if a.imgsz and len(a.imgsz) == 2 else
                    (a.imgsz[0] if a.imgsz else None))
    elif a.cmd == "hailo":
        export_hailo(a.weights, a.calib, a.arch, a.imgsz)
    else:
        bundle(a.model, a.thresholds, a.out, a.meta)


if __name__ == "__main__":
    main()
