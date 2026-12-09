"""Fine-tune YOLO26 for aerial prone-human detection.

Run this on a machine with a GPU (or Google Colab / Kaggle free GPU). It
starts from pretrained YOLO26 and fine-tunes on your SAR dataset. The
hyperparameters are chosen for THIS problem, not COCO defaults:

  * imgsz=1280  -- survivors are tiny from altitude; more pixels = more recall
  * mosaic + copy_paste + scale -- synthesise more small, scattered targets
  * flipud=0.5  -- aerial imagery has no "up", so vertical flips are valid
  * close_mosaic -- turn mosaic off for the last epochs to fine-tune cleanly
  * cos_lr       -- smoother convergence on a small dataset

Usage:
    python train_detector.py                 # defaults below
    python train_detector.py --model yolo26n.pt --epochs 80 --imgsz 1280

After training, the best weights land in runs/detect/sar/weights/best.pt.
Point detect_image.py and the brain adapter at that file.
"""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt",
                    help="pretrained weights to start from (n/s/m/l/x)")
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto")
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU 0, or cpu")
    ap.add_argument("--name", default="sar")
    args = ap.parse_args()

    from ultralytics import YOLO   # heavy; only imported when actually training

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        # --- augmentation tuned for small, scattered, orientation-free targets
        mosaic=1.0,
        close_mosaic=10,      # disable mosaic for the final 10 epochs
        copy_paste=0.3,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,           # valid for nadir aerial imagery
        hsv_v=0.4,            # brightness variation (glare, shadow on water)
        degrees=10.0,
        # --- schedule
        cos_lr=True,
        patience=30,
        # Mixed precision (AMP) is on by default for training. The deployed
        # model runs INT8 on the Hailo HAT -- see docs/history/PHASE1.md "Deployment
        # precision" for export and calibration.
    )
    metrics = model.val(data=args.data)
    print("\nValidation summary:")
    print(f"  mAP50    : {metrics.box.map50:.3f}")
    print(f"  mAP50-95 : {metrics.box.map:.3f}")
    print(f"  recall   : {metrics.box.mr:.3f}   (recall matters most for SAR)")


if __name__ == "__main__":
    main()
