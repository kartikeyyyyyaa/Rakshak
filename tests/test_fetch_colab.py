"""Roboflow reader, format detection, training-only caps, compare, publish."""

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from rakshak_ml.data.fetch import coco_sources, detect_sources
from rakshak_ml.data.formats import read_roboflow


def _img(p, w=320, h=240):
    import cv2
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), np.full((h, w, 3), 90, np.uint8))


def make_roboflow(root, test_labels=True):
    root = Path(root)
    (root).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": ["boat", "swimmer", "buoy"]}))
    for sp in ("train", "valid", "test"):
        for i in range(3):
            _img(root / sp / "images" / f"{sp}{i}.jpg")
            lbl = root / sp / "labels" / f"{sp}{i}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            content = "1 0.5 0.5 0.1 0.2\n0 0.2 0.2 0.1 0.1\n"
            lbl.write_text(content if (sp != "test" or test_labels) else "")
    return root


class TestRoboflow(unittest.TestCase):
    def test_names_matched_and_splits_become_groups(self):
        root = make_roboflow(Path(tempfile.mkdtemp()) / "seadronessee")
        smp = list(read_roboflow(root, "match", "source", "seadronessee"))
        self.assertEqual(len(smp), 9)
        self.assertEqual({s.group for s in smp},
                         {"seadronessee/train", "seadronessee/valid", "seadronessee/test"})
        self.assertTrue(all(len(s.boxes) == 1 for s in smp))     # swimmer yes, boat no

    def test_unlabelled_split_is_skipped(self):
        root = make_roboflow(Path(tempfile.mkdtemp()) / "x", test_labels=False)
        groups = {s.group for s in read_roboflow(root, "match", "source", "x")}
        self.assertNotIn("x/test", groups)

    def test_detect_roboflow_layout(self):
        root = make_roboflow(Path(tempfile.mkdtemp()) / "sard")
        (src,) = detect_sources(root, "sard")
        self.assertEqual(src["format"], "roboflow")


class TestCocoDetection(unittest.TestCase):
    def test_kios_like_layout(self):
        root = Path(tempfile.mkdtemp())
        for sp in ("train", "val", "test"):
            _img(root / "Images" / sp / f"{sp}_0.jpg")
            js = root / "Annotations" / "COCO" / f"{sp}.json"
            js.parent.mkdir(parents=True, exist_ok=True)
            js.write_text(json.dumps({
                "images": [{"id": 1, "file_name": f"{sp}_0.jpg", "width": 320, "height": 240}],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 8, 20]}]}))
        srcs = coco_sources(root, "kios")
        self.assertEqual(sorted(s["split"] for s in srcs), ["test", "train", "val"])
        from rakshak_ml.data.formats import read_source
        for s in srcs:
            (smp,) = read_source(s)
            self.assertEqual(len(smp.boxes), 1)


class TestCapAndCompare(unittest.TestCase):
    def test_cap_touches_training_images_only(self):
        from rakshak_ml.data.prepare import build
        root = make_roboflow(Path(tempfile.mkdtemp()) / "heridal")
        cfg = {"target": dict(gsd_cm=2.25, person_length_m=1.7, tile=640, overlap=0.2,
                              scale_jitter=0, max_upscale=2.0, min_visible=0.4, min_box_px=4,
                              empty_tile_ratio=0.3, calib_images=2, seed=0),
               "split": {"val_groups": ["heridal/valid"], "test_groups": ["heridal/test"]},
               "sources": [dict(name="heridal", path=str(root), format="roboflow",
                                classes="match", group="source", gsd_cm=2.25, max_images=1)]}
        out = build(cfg, Path(tempfile.mkdtemp()) / "b", verbose=False)
        with open(out / "manifest.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["image"] for r in rows if r["split"] == "train"}), 1)
        self.assertEqual(len({r["image"] for r in rows if r["split"] == "val"}), 3)
        self.assertEqual(len(json.loads((out / "test_frames" / "index.json").read_text())), 3)

    def test_compare_and_publish(self):
        from rakshak_ml.colab import publish
        from rakshak_ml.compare import compare
        tmp = Path(tempfile.mkdtemp())
        for name, rec in (("baseline", 0.4), ("trained", 0.8)):
            d = tmp / name
            d.mkdir()
            (d / "metrics.json").write_text(json.dumps({
                "scout": {"thr": 0.3, "recall": rec, "fp_per_ha": 1.0},
                "breakdown": {"source": {"s": {"hits": int(rec * 10), "n": 10, "recall": rec}}}}))
            (d / "thresholds.json").write_text('{"scout_conf": 0.3, "confirm_conf": 0.6}')
            with open(d / "pr_sweep.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["thr", "tp", "fn", "fp", "recall", "precision", "fp_per_frame", "fp_per_ha"])
                w.writerow([0.3, 4, 6, 1, rec, 0.8, 0.5, 1.0])
        md = compare([tmp / "baseline", tmp / "trained"])
        self.assertIn("| trained | 0.30 | 80.0% |", md)
        repo = tmp / "repo"
        subprocess.check_call(["git", "init", "-q", str(repo)])
        wdir = tmp / "w"
        wdir.mkdir()
        (wdir / "selected.pt").write_bytes(b"x")
        publish(repo, "public_v1", wdir, {"baseline": tmp / "baseline", "trained": tmp / "trained"},
                md, push=False)
        files = subprocess.check_output(["git", "ls-files"], cwd=repo, text=True).split()
        self.assertIn("models/public_pretrain/public_v1/selected.pt", files)
        from rakshak_ml.colab import is_better
        ok, _, _ = is_better(tmp / "trained", tmp / "baseline")
        self.assertTrue(ok)
        self.assertFalse(is_better(tmp / "baseline", tmp / "trained")[0])
        publish(repo, "bad_run", wdir, {"baseline": tmp / "baseline", "trained": tmp / "trained"},
                md, push=False, accepted=False)
        files = subprocess.check_output(["git", "ls-files"], cwd=repo, text=True).split()
        self.assertNotIn("models/public_pretrain/bad_run/selected.pt", files)
        self.assertIn("docs/results/bad_run/comparison.md", files)
        self.assertIn("models/public_pretrain/public_v1/thresholds.json", files)
        self.assertIn("docs/results/public_v1/comparison.md", files)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "needs torch")
class TestCheckpointState(unittest.TestCase):
    def test_running_vs_finished(self):
        import torch
        from rakshak_ml.train import checkpoint_state
        tmp = Path(tempfile.mkdtemp())
        torch.save({"epoch": 3, "optimizer": {"state": {}}}, tmp / "running.pt")
        torch.save({"epoch": -1, "optimizer": None}, tmp / "done.pt")
        self.assertEqual(checkpoint_state(tmp / "running.pt"), "running")
        self.assertEqual(checkpoint_state(tmp / "done.pt"), "finished")
        self.assertIsNone(checkpoint_state(tmp / "missing.pt"))


class TestFloodSources(unittest.TestCase):
    """AFO-style multi-class YOLO zips and FloodNet-style negative-only zips."""

    def _yolo(self, root, classes_txt=True):
        root = Path(root)
        for i in range(2):
            _img(root / "images" / f"f{i}.jpg")
            lbl = root / "labels" / f"f{i}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("0 0.5 0.5 0.05 0.05\n3 0.2 0.2 0.2 0.1\n")     # human + boat
        if classes_txt:
            (root / "classes.txt").write_text("human\nwind_sup_board\nkayak\nboat\nbuoy\nsailboat\n")
        return root

    def test_afo_like_zip_keeps_only_humans(self):
        from rakshak_ml.data.formats import read_source
        root = self._yolo(Path(tempfile.mkdtemp()) / "afo")
        (src,) = detect_sources(root, "afo")
        self.assertEqual(src["classes"], "match")
        smp = read_source(src)
        self.assertEqual(sum(len(s.boxes) for s in smp), 2, "boats must not become people")

    def test_multiclass_yolo_without_names_is_refused(self):
        root = self._yolo(Path(tempfile.mkdtemp()) / "nonames", classes_txt=False)
        with self.assertRaises(RuntimeError):
            detect_sources(root, "nonames")

    def test_images_only_zip_is_negatives(self):
        from rakshak_ml.data.formats import read_source
        root = Path(tempfile.mkdtemp()) / "floodnet"
        for i in range(3):
            _img(root / "images" / f"n{i}.jpg")
        (src,) = detect_sources(root, "floodnet")
        smp = read_source(src)
        self.assertEqual(len(smp), 3)
        self.assertTrue(all(not s.boxes for s in smp))

    def test_train_recipe_rotates_fully(self):
        cfg = yaml.safe_load(Path("configs/train.yaml").read_text())
        self.assertEqual(cfg["augment"]["degrees"], 180.0)
