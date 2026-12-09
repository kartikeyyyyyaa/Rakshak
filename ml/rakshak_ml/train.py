"""Train the survivor detector.

    python -m rakshak_ml.train --config configs/train.yaml
    python -m rakshak_ml.train --config configs/train.yaml --epochs 3 --device cpu   # smoke

Runs Ultralytics on the tiled dataset from rakshak_ml.data.prepare, then
(optionally) scores best.pt and last.pt with the mission evaluator on the
validation groups' full frames and keeps the one with higher recall at the
false-alarm budget as weights/selected.pt. Ultralytics' own "best" is chosen
by tile mAP, which rewards tight boxes; a rescue rewards finding people.

Writes weights/model_meta.json: everything needed to reproduce the model.
"""

import argparse
import datetime
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import yaml


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _hash_file(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def _val_frames_index(data_yaml):
    """Build a full-frame index for the validation groups, if the dataset has one."""
    root = Path(yaml.safe_load(Path(data_yaml).read_text())["path"])
    vf = root / "val_frames" / "index.json"
    return vf if vf.exists() else None


def checkpoint_state(path):
    """None (no checkpoint), "running" (resumable) or "finished".

    Ultralytics strips the optimiser and sets epoch = -1 when a run ends.
    """
    path = Path(path)
    if not path.exists():
        return None
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    running = ck.get("optimizer") is not None and ck.get("epoch", -1) >= 0
    return "running" if running else "finished"


def train(cfg, overrides=None):
    from ultralytics import YOLO
    cfg = {**cfg, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    aug = cfg.get("augment", {})
    wdir = Path(cfg.get("project", "runs")).resolve() / cfg["name"] / "weights"
    state = checkpoint_state(wdir / "last.pt") if cfg.get("resume") else None
    if state == "running":
        # Colab disconnected mid-run: continue it. Ultralytics restores the
        # epoch, optimiser and every training argument from the checkpoint.
        print(f"[train] resuming {wdir / 'last.pt'}")
        results = YOLO(str(wdir / "last.pt")).train(resume=True)
        return _finish(cfg, results)
    if state == "finished":
        # Run-all after training already completed. Do NOT call train(resume=True)
        # here: Ultralytics then silently starts a NEW run on its default
        # dataset (coco8) and that model would be picked up as ours.
        print(f"[train] {cfg['name']} already finished")
        if (wdir / "selected.pt").exists():
            return wdir / "selected.pt"
        return _finish(cfg, None)
    model = YOLO(cfg["model"])
    results = model.train(
        data=cfg["data"], epochs=cfg["epochs"], patience=cfg["patience"],
        imgsz=cfg["imgsz"], batch=cfg["batch"], device=cfg.get("device"),
        workers=cfg.get("workers", 8), seed=cfg.get("seed", 0),
        project=str(Path(cfg.get("project", "runs")).resolve()), name=cfg["name"],
        exist_ok=True, cos_lr=cfg.get("cos_lr", True),
        close_mosaic=cfg.get("close_mosaic", 10), fraction=cfg.get("fraction", 1.0),
        plots=True, **aug)
    return _finish(cfg, results)


def _finish(cfg, results):
    import ultralytics
    run_dir = Path(results.save_dir) if getattr(results, "save_dir", None) else \
        Path(cfg.get("project", "runs")).resolve() / cfg["name"]
    wdir = run_dir / "weights"
    best, last = wdir / "best.pt", wdir / "last.pt"
    selected = best if best.exists() else last

    data_root = Path(yaml.safe_load(Path(cfg["data"]).read_text())["path"])
    chosen_by = "ultralytics fitness (tile mAP)"
    if cfg.get("select_by_mission_metrics") and (data_root / "val_frames" / "index.json").exists():
        from rakshak_ml.evaluate import evaluate
        ev = yaml.safe_load(Path(cfg.get("eval_config", "configs/eval.yaml")).read_text())
        dp = yaml.safe_load(Path(cfg.get("deploy_config", "configs/deploy.yaml"))
                            .read_text())["detector"]
        scores = {}
        for w in (best, last):
            if w.exists():
                m = evaluate(w, data_root / "val_frames", run_dir / f"val_{w.stem}", ev, dp,
                             crops=False)
                scores[w] = m["scout"]["recall"]
        if scores:
            selected = max(scores, key=scores.get)
            chosen_by = "mission recall on val frames: " + ", ".join(
                f"{k.name}={v:.3f}" for k, v in scores.items())
    shutil.copy2(selected, wdir / "selected.pt")

    meta = dict(
        model="rakshak_person", created=datetime.datetime.now().isoformat(timespec="seconds"),
        base_model=cfg["model"], selected_from=selected.name, chosen_by=chosen_by,
        code_git_sha=_git_sha(), ultralytics=ultralytics.__version__,
        python=platform.python_version(), train_config=cfg,
        dataset=dict(data_yaml=str(cfg["data"]),
                     build_config_sha=_hash_file(data_root / "build_config.yaml"),
                     manifest_sha=_hash_file(data_root / "manifest.csv")),
        imgsz=cfg["imgsz"], classes={0: "person"})
    (wdir / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[train] selected weights: {wdir / 'selected.pt'} ({chosen_by})")
    return wdir / "selected.pt"


def main():
    ap = argparse.ArgumentParser(description="Train the survivor detector")
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--data")
    ap.add_argument("--model")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--device")
    ap.add_argument("--name")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--fraction", type=float, help="train on this share of tiles (smoke tests)")
    ap.add_argument("--project", help="where runs are saved (e.g. a Google Drive folder)")
    ap.add_argument("--resume", action="store_true", help="continue <project>/<name> if it exists")
    ap.add_argument("--eval-config", default="configs/eval.yaml")
    ap.add_argument("--deploy-config", default="configs/deploy.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    train(cfg, dict(data=a.data, model=a.model, epochs=a.epochs, batch=a.batch,
                    device=a.device, name=a.name, workers=a.workers, fraction=a.fraction,
                    eval_config=a.eval_config, deploy_config=a.deploy_config,
                    project=a.project, resume=a.resume or None))


if __name__ == "__main__":
    main()
