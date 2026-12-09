"""Tiling, merging, GSD scaling and the message schema."""

import json
import socket
import unittest

import numpy as np

from rakshak_ml.boxes import Detection, ios, iou, nms, tiles
from rakshak_ml.runtime import schema
from rakshak_ml.runtime.backends import FakeBackend
from rakshak_ml.runtime.detector import ConfirmDetector, TiledDetector, frame_gsd_cm


class TestBoxes(unittest.TestCase):
    def test_tiles_cover_every_pixel(self):
        for w, h in [(2304, 1296), (4608, 2592), (1920, 1080), (641, 641)]:
            cov = np.zeros((h, w), bool)
            for x0, y0, x1, y1 in tiles(w, h, 640, 0.2):
                self.assertLessEqual(x1 - x0, 640)
                cov[y0:y1, x0:x1] = True
            self.assertTrue(cov.all(), (w, h))

    def test_tile_counts_match_the_compute_budget(self):
        self.assertEqual(len(tiles(2304, 1296)), 15)
        self.assertEqual(len(tiles(4608, 2592)), 45)

    def test_iou_ios(self):
        a, b = (0, 0, 10, 10), (5, 0, 10, 10)
        self.assertAlmostEqual(iou(a, b), 0.5)
        self.assertAlmostEqual(ios(a, b), 1.0)

    def test_seam_duplicate_merged_but_neighbours_kept(self):
        full = Detection(600, 300, 20, 60, 0.8, tile=0)
        sliver = Detection(593.5, 300, 7, 60, 0.6, tile=1)
        self.assertEqual(nms([full, sliver]), [full])
        same_tile = Detection(593.5, 300, 7, 60, 0.6, tile=0)
        self.assertEqual(len(nms([full, same_tile])), 2)


class TestDetector(unittest.TestCase):
    def test_gsd_formula(self):
        self.assertAlmostEqual(frame_gsd_cm(40, 2304), 2.25, delta=0.01)
        self.assertAlmostEqual(frame_gsd_cm(15, 2304), 0.84, delta=0.01)

    def test_tile_coordinates_map_back_to_the_frame_with_gsd_scaling(self):
        # Frame at 15 m (0.84 cm/px). The detector shrinks it to 2.25 cm/px,
        # tiles it, and must report boxes in ORIGINAL pixels.
        frame = np.zeros((1296, 2304, 3), np.uint8)
        gsd = frame_gsd_cm(15, 2304)
        s = gsd / 2.25
        person = (1500, 700, 1700, 760)                    # original px
        sp = tuple(v * s for v in person)                  # scaled px
        seen = []

        def fn(tile_img):
            seen.append(tile_img.shape)
            return []

        det = TiledDetector(FakeBackend(fn), train_gsd_cm=2.25)
        det.detect(frame, gsd_cm=gsd)
        h, w = round(1296 * s), round(2304 * s)
        self.assertEqual(det.last_stats["tiles"], len(tiles(w, h)))

        # now a backend returning the person wherever it falls in a tile
        rects = tiles(w, h)
        calls = iter(range(len(rects)))

        def fn2(tile_img):
            x0, y0, x1, y1 = rects[next(calls)]
            if sp[0] >= x0 and sp[2] <= x1 and sp[1] >= y0 and sp[3] <= y1:
                return [(sp[0] - x0, sp[1] - y0, sp[2] - x0, sp[3] - y0, 0.9, 0)]
            return []

        out = TiledDetector(FakeBackend(fn2), train_gsd_cm=2.25).detect(frame, gsd_cm=gsd)
        self.assertEqual(len(out), 1)
        d = out[0]
        self.assertAlmostEqual(d.cx, 1600, delta=0.5)
        self.assertAlmostEqual(d.cy, 730, delta=0.5)
        self.assertAlmostEqual(d.w, 200, delta=0.5)

    def test_threshold_and_class_filter(self):
        fn = lambda t: [(10, 10, 30, 40, 0.2, 0), (50, 50, 70, 90, 0.9, 0),
                        (100, 100, 120, 130, 0.95, 3)]
        out = TiledDetector(FakeBackend(fn), conf=0.25).detect(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual([round(d.conf, 2) for d in out], [0.9])

    def test_confirm_respects_radius(self):
        fn = lambda t: [(100, 100, 140, 200, 0.9, 0)]
        tiled = TiledDetector(FakeBackend(fn), train_gsd_cm=2.25)
        conf = ConfirmDetector(tiled, conf=0.5, radius_m=3.0)
        frame = np.zeros((640, 640, 3), np.uint8)
        ok, best = conf.confirm(frame, gsd_cm=2.25, expected_px=(120, 150))
        self.assertTrue(ok)
        ok, _ = conf.confirm(frame, gsd_cm=2.25, expected_px=(600, 600))   # ~6.8 m away
        self.assertFalse(ok)


class TestSchemaAndService(unittest.TestCase):
    def test_round_trip(self):
        m = schema.detections_msg("D1", "scout", 3, 12.5, 2304, 1296, 2.25, "m", 0.3,
                                  [Detection(1, 2, 3, 4, 0.5)], {"total": 1})
        back = schema.decode(schema.encode(m))
        self.assertEqual(back["detections"][0]["cx"], 1)
        with self.assertRaises(ValueError):
            schema.decode(json.dumps({"v": 99}))

    def test_service_replays_a_folder_and_sends_udp(self):
        import tempfile, cv2, yaml
        from pathlib import Path
        from rakshak_ml.runtime.service import run
        tmp = Path(tempfile.mkdtemp())
        (tmp / "frames").mkdir()
        for i in range(3):
            cv2.imwrite(str(tmp / "frames" / f"{i}.jpg"), np.full((1296, 2304, 3), 90, np.uint8))
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(5)
        port = rx.getsockname()[1]
        cfg = yaml.safe_load(Path("configs/deploy.yaml").read_text())
        cfg["output"].update(udp_port=port, log_dir=str(tmp / "logs"),
                             save_dir=str(tmp / "cap"), preview_udp_port=None)
        cfg["detector"]["thresholds"] = ""
        fn = lambda t: [(10, 10, 30, 60, 0.9, 0)]
        n = run(cfg, "D1", "scout", source=str(tmp / "frames"), height=40,
                backend=FakeBackend(fn), max_frames=3)
        self.assertEqual(n, 3)
        kinds = []
        for _ in range(4):
            kinds.append(schema.decode(rx.recvfrom(65536)[0])["type"])
        self.assertIn("detections", kinds)
        self.assertEqual(kinds[0], "status")
        rx.close()
        logs = list((tmp / "logs").glob("*.jsonl"))
        self.assertEqual(len(logs), 1)
        self.assertGreaterEqual(len(logs[0].read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()


class TestAutoRole(unittest.TestCase):
    """One all-rounder drone searches at 40 m and confirms at 15 m with one service."""

    def test_frame_role_by_height(self):
        from rakshak_ml.runtime.service import frame_role
        self.assertEqual(frame_role("scout", 15.0), "scout")        # fixed roles stay fixed
        self.assertEqual(frame_role("confirm", 40.0), "confirm")
        self.assertEqual(frame_role("auto", 40.0), "scout")
        self.assertEqual(frame_role("auto", 37.0), "scout")         # lowest cruise layer
        self.assertEqual(frame_role("auto", 15.0), "confirm")
        self.assertEqual(frame_role("auto", 27.4), "confirm")
        self.assertEqual(frame_role("auto", None), "scout")
