"""Pi 5 CPU mode (parts list of 12 Dec 2026: no AI HAT): whole-frame inference,
the NCNN export size and the deploy bundle name."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rakshak_ml.runtime.backends import FakeBackend
from rakshak_ml.runtime.detector import TiledDetector


class SizeBackend(FakeBackend):
    def __init__(self, fn):
        super().__init__(fn)
        self.sizes = []

    def predict(self, tiles, imgsz=None):
        self.sizes.append((len(tiles), imgsz))
        return super().predict(tiles, imgsz)


class TestWholeFrame(unittest.TestCase):
    def test_one_call_per_frame_and_boxes_in_frame_pixels(self):
        be = SizeBackend(lambda t: [(1000, 600, 1030, 680, 0.9, 0)])
        det = TiledDetector(be, train_gsd_cm=2.25, whole_frame=True, conf=0.25)
        frame = np.zeros((1296, 2304, 3), np.uint8)
        d = det.detect(frame, gsd_cm=2.25)
        self.assertEqual(be.sizes, [(1, (1312, 2304))])               # rounded up to /32
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0].cx, 1015)
        self.assertEqual(det.last_stats["tiles"], 1)

    def test_scaled_frame_maps_back(self):
        be = SizeBackend(lambda t: [(500, 300, 520, 340, 0.9, 0)])
        det = TiledDetector(be, train_gsd_cm=2.25, whole_frame=True, conf=0.25)
        d = det.detect(np.zeros((1296, 2304, 3), np.uint8), gsd_cm=2.25 * 0.5)   # half the GSD -> frame halved
        self.assertEqual(be.sizes[0][1], (672, 1152))
        self.assertAlmostEqual(d[0].cx, 1020)                         # 510 / 0.5

    def test_tiles_mode_unchanged(self):
        be = SizeBackend(lambda t: [])
        TiledDetector(be, whole_frame=False).detect(np.zeros((1296, 2304, 3), np.uint8), gsd_cm=2.25)
        self.assertEqual(be.sizes, [(15, None)])


class TestExport(unittest.TestCase):
    def test_whole_frame_size_covers_the_highest_layer(self):
        from rakshak_ml.export import whole_frame_size
        h, w = whole_frame_size()
        self.assertEqual((h % 32, w % 32), (0, 0))
        self.assertGreaterEqual(w, 2304 * 43 / 40)
        self.assertGreaterEqual(h, 1296 * 43 / 40)
        self.assertEqual(whole_frame_size(max_alt_m=40), (1312, 2304))

    def test_bundle_keeps_the_ncnn_folder_suffix(self):
        from rakshak_ml.export import bundle
        tmp = Path(tempfile.mkdtemp())
        m = tmp / "selected_ncnn_model"
        m.mkdir()
        (m / "model.ncnn.param").write_text("x")
        (m / "metadata.yaml").write_text("imgsz: [1408, 2496]\n")
        th = tmp / "thresholds.json"
        th.write_text(json.dumps({"scout_conf": 0.2, "confirm_conf": 0.5}))
        out = bundle(m, th, out=tmp / "deploy")
        self.assertTrue((out / "rakshak_person_ncnn_model" / "metadata.yaml").exists())
        self.assertEqual(json.loads((out / "BUNDLE.json").read_text())["model"], "rakshak_person_ncnn_model")


if __name__ == "__main__":
    unittest.main()
