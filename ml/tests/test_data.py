"""Dataset readers and the scale-matched tile builder."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rakshak_ml.classes import LYING, STANDING
from rakshak_ml.data.formats import group_of, read_coco, read_visdrone, read_voc, read_yolo
from rakshak_ml.data.prepare import build, plan_tiles
from rakshak_ml.boxes import GTBox


def _img(path, w=200, h=100):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 100, np.uint8))


class TestReaders(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_yolo_own_classes_and_ignore(self):
        _img(self.tmp / "images" / "siteA_s1" / "a.jpg")
        lbl = self.tmp / "labels" / "siteA_s1" / "a.txt"
        lbl.parent.mkdir(parents=True)
        lbl.write_text("0 0.5 0.5 0.1 0.2\n2 0.2 0.2 0.05 0.05\n3 0.8 0.8 0.1 0.1\n")
        (s,) = read_yolo(self.tmp, "own", "parent", "own")
        self.assertEqual([b.pose for b in s.boxes], [LYING, STANDING])
        self.assertEqual(len(s.ignore), 1)
        self.assertEqual(s.group, "own/siteA_s1")
        self.assertAlmostEqual(s.boxes[0].x0, 90.0)
        self.assertAlmostEqual(s.boxes[0].y1, 60.0)

    def test_voc(self):
        _img(self.tmp / "x.jpg")
        (self.tmp / "x.xml").write_text(
            "<annotation><object><name>human</name><bndbox><xmin>1</xmin><ymin>2</ymin>"
            "<xmax>11</xmax><ymax>22</ymax></bndbox></object><object><name>car</name>"
            "<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>5</xmax><ymax>5</ymax></bndbox>"
            "</object></annotation>")
        (s,) = read_voc(self.tmp, ["person", "human"], "source", "voc")
        self.assertEqual(len(s.boxes), 1)
        self.assertEqual(s.boxes[0].box, (1, 2, 11, 22))

    def test_coco(self):
        _img(self.tmp / "img" / "a.jpg")
        (self.tmp / "ann.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}],
            "categories": [{"id": 1, "name": "sea_person"}, {"id": 2, "name": "boat"}],
            "annotations": [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 5, 8]},
                            {"image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5]},
                            {"image_id": 1, "category_id": 1, "bbox": [50, 50, 5, 5],
                             "ignore": 1}]}))
        (s,) = read_coco(self.tmp, ["sea_person"], "source", "c",
                         annotation_file="ann.json", images_dir="img")
        self.assertEqual([b.box for b in s.boxes], [(10, 10, 15, 18)])
        self.assertEqual(len(s.ignore), 1)

    def test_visdrone(self):
        _img(self.tmp / "images" / "0000001_02999_d_0000005.jpg")
        a = self.tmp / "annotations" / "0000001_02999_d_0000005.txt"
        a.parent.mkdir(parents=True)
        a.write_text("10,10,5,12,1,1,0,0\n30,30,8,8,1,4,0,0\n50,50,9,9,0,0,0,0\n")
        (s,) = read_visdrone(self.tmp, None, r"regex:^(\d{7})_", "vd")
        self.assertEqual([b.box for b in s.boxes], [(10, 10, 15, 22)])
        self.assertEqual(len(s.ignore), 1)
        self.assertEqual(s.group, "vd/0000001")

    def test_group_rules(self):
        self.assertEqual(group_of("site/sess/a.jpg", "parent:2", "o"), "o/site")
        self.assertEqual(group_of("a.jpg", "source", "o"), "o")


class TestTilePlanning(unittest.TestCase):
    T = dict(tile=640, overlap=0.2, min_visible=0.4, min_box_px=4)

    def test_person_on_a_seam_is_labelled_once_and_masked_where_cut(self):
        # tiles of a 1152-wide frame start at x=0 and x=512; a person spanning
        # 600..660 is fully in tile 2 and 66% in tile 1 (to 640)
        b = GTBox(600, 100, 660, 120, LYING)
        plan = plan_tiles([b], [], 1152, 640, self.T)
        labels = [len(l) for _, l, _ in plan]
        self.assertEqual(sorted(labels), [1, 1])
        b2 = GTBox(620, 100, 700, 120, LYING)     # only 25 % inside tile 1
        plan = plan_tiles([b2], [], 1152, 640, self.T)
        (r1, l1, m1), (r2, l2, m2) = plan
        self.assertEqual((len(l1), len(m1)), (0, 1))     # sliver masked, not labelled
        self.assertEqual((len(l2), len(m2)), (1, 0))

    def test_tiny_people_are_masked(self):
        plan = plan_tiles([GTBox(10, 10, 12, 13, LYING)], [], 640, 640, self.T)
        self.assertEqual(plan[0][1], [])
        self.assertEqual(len(plan[0][2]), 1)


class TestBuild(unittest.TestCase):
    def test_end_to_end_build_on_synthetic_data(self):
        from rakshak_ml.data.synthetic import generate
        tmp = Path(tempfile.mkdtemp())
        generate(tmp / "raw", sessions=4, frames=2, w=1280, h=720, gsd_cm=1.5, seed=1)
        cfg = {"target": dict(gsd_cm=2.25, person_length_m=1.7, tile=640, overlap=0.2,
                              scale_jitter=0.0, max_upscale=2.0, min_visible=0.4,
                              min_box_px=4, empty_tile_ratio=0.35, calib_images=5, seed=0),
               "split": {"val_groups": ["own/sess1"], "test_groups": ["own/sess3"]},
               "sources": [dict(name="own", path=str(tmp / "raw"), format="yolo",
                                classes="own", group="parent", gsd_cm=1.5, calib=True)]}
        out = build(cfg, tmp / "built", verbose=False)
        with open(out / "manifest.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertEqual({r["split"] for r in rows}, {"train", "val"})
        self.assertNotIn("own/sess3", {r["group"] for r in rows})   # test never tiled
        # scale: 1.5 cm source -> 2.25 cm target = 0.6667
        self.assertAlmostEqual(float(rows[0]["scale"]), 1.5 / 2.25, places=3)
        # every label line is valid YOLO
        for lf in (out / "labels" / "train").glob("*.txt"):
            for line in lf.read_text().split("\n"):
                if line:
                    c, *v = line.split()
                    self.assertEqual(c, "0")
                    self.assertTrue(all(0 <= float(x) <= 1 for x in v))
        idx = json.loads((out / "test_frames" / "index.json").read_text())
        self.assertEqual(len(idx), 2)
        self.assertEqual(idx[0]["width"], round(1280 * 1.5 / 2.25))
        self.assertTrue(all(len(b) == 5 for f in idx for b in f["boxes"]))
        self.assertTrue(json.loads((out / "val_frames" / "index.json").read_text()))
        self.assertEqual(len(list((out / "calib" / "images").glob("*.jpg"))), 5)
        self.assertTrue((out / "data.yaml").exists())


class TestWeather(unittest.TestCase):
    def _build(self, share):
        from rakshak_ml.data.synthetic import generate
        tmp = Path(tempfile.mkdtemp())
        generate(tmp / "raw", sessions=4, frames=2, w=1280, h=720, gsd_cm=1.5, seed=1)
        cfg = {"target": dict(gsd_cm=2.25, person_length_m=1.7, tile=640, overlap=0.2,
                              scale_jitter=0.0, max_upscale=2.0, min_visible=0.4, min_box_px=4,
                              empty_tile_ratio=0.35, calib_images=5, seed=0, weather_aug=share),
               "split": {"val_groups": ["own/sess1"], "test_groups": ["own/sess3"]},
               "sources": [dict(name="own", path=str(tmp / "raw"), format="yolo",
                                classes="own", group="parent", gsd_cm=1.5, calib=True)]}
        out = build(cfg, tmp / "built", verbose=False)
        with open(out / "manifest.csv") as f:
            return out, list(csv.DictReader(f))

    def test_only_train_tiles_get_weather_and_labels_stay(self):
        out0, rows0 = self._build(0.0)
        out1, rows1 = self._build(1.0)
        self.assertTrue(all(r["weather"] == "" for r in rows0))
        self.assertTrue(all(r["weather"] for r in rows1 if r["split"] == "train"))
        self.assertTrue(all(r["weather"] == "" for r in rows1 if r["split"] == "val"))
        self.assertEqual(len(rows0), len(rows1))
        for r0, r1 in zip(rows0, rows1):              # same tiles, same order, same labels
            self.assertEqual((r0["split"], r0["x0"], r0["y0"]), (r1["split"], r1["x0"], r1["y0"]))
            l0 = out0 / "labels" / r0["split"] / f"{Path(r0['tile']).stem}.txt"
            l1 = out1 / "labels" / r1["split"] / f"{Path(r1['tile']).stem}.txt"
            self.assertEqual(l0.read_text(), l1.read_text())

    def test_every_effect_runs_and_is_repeatable(self):
        import numpy as np
        from rakshak_ml.data import weather
        img = (np.random.default_rng(0).random((400, 640, 3)) * 255).astype(np.uint8)
        for fx in weather.EFFECTS:
            a = weather.apply(img, fx, "tile_1")
            b = weather.apply(img, fx, "tile_1")
            self.assertEqual(a.shape, img.shape)
            self.assertEqual(a.dtype, img.dtype)
            self.assertTrue((a == b).all())
            self.assertFalse((a == img).all())
        picks = [weather.pick(f"t{i}", 0.25) for i in range(2000)]
        share = sum(p is not None for p in picks) / len(picks)
        self.assertAlmostEqual(share, 0.25, delta=0.04)


if __name__ == "__main__":
    unittest.main()
