"""Matching, threshold choice, gates, and a full evaluate() run with an oracle."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rakshak_ml.boxes import Detection
from rakshak_ml.evaluate import check_gates, evaluate, match_frame, pick_thresholds


class TestMatching(unittest.TestCase):
    def test_hit_by_iou_or_centre_inside(self):
        gts = [[100, 100, 120, 160, 0]]
        loose = Detection(110, 130, 60, 80, 0.9)      # IoU < 0.3, centre inside
        hit, fps = match_frame([loose], gts, [], 0.5)
        self.assertEqual((hit, fps), ([True], []))

    def test_duplicates_and_ignore(self):
        gts = [[100, 100, 120, 160, 0]]
        a = Detection(110, 130, 20, 60, 0.9)
        b = Detection(111, 131, 20, 60, 0.8)          # second box on same person -> FP
        c = Detection(500, 500, 10, 10, 0.9)          # in ignore region -> neither
        hit, fps = match_frame([a, b, c], gts, [[490, 490, 510, 510]], 0.5)
        self.assertEqual(hit, [True])
        self.assertEqual(fps, [b])

    def test_threshold_filters(self):
        gts = [[100, 100, 120, 160, 0]]
        hit, _ = match_frame([Detection(110, 130, 20, 60, 0.3)], gts, [], 0.5)
        self.assertEqual(hit, [False])


class TestThresholds(unittest.TestCase):
    def test_pick(self):
        rows = [dict(thr=0.1, recall=0.99, precision=0.5, fp_per_ha=9, tp=99, fn=1),
                dict(thr=0.3, recall=0.95, precision=0.8, fp_per_ha=2, tp=95, fn=5),
                dict(thr=0.6, recall=0.80, precision=0.97, fp_per_ha=0.2, tp=80, fn=20)]
        scout, confirm = pick_thresholds(rows, 3.0, 0.95)
        self.assertEqual((scout["thr"], confirm["thr"]), (0.3, 0.6))

    def test_gates(self):
        agg = {"pose": {"lying": [9, 10], "standing": [0, 0]}}
        scout = dict(recall=0.9, tp=9, fn=1, fp_per_ha=1.0)
        res = {n: r for n, _, _, r in check_gates(
            {"recall_overall": {"min": 0.9}, "recall_lying": {"min": 0.95},
             "recall_standing": {"min": 0.8}, "fp_per_ha": {"max": 3}}, scout, agg)}
        self.assertEqual(res, {"recall_overall": "PASS", "recall_lying": "FAIL",
                               "recall_standing": "NO DATA", "fp_per_ha": "PASS"})


class TestEvaluateEndToEnd(unittest.TestCase):
    def test_oracle_backend_scores_perfectly(self):
        import cv2
        from rakshak_ml.boxes import tiles
        from rakshak_ml.runtime.backends import FakeBackend
        tmp = Path(tempfile.mkdtemp())
        fdir = tmp / "test_frames"
        fdir.mkdir()
        W, H = 1280, 720
        people = [[100, 100, 175, 120, 0], [700, 400, 720, 470, 2]]
        cv2.imwrite(str(fdir / "a.jpg"), np.zeros((H, W, 3), np.uint8))
        (fdir / "index.json").write_text(json.dumps([dict(
            image="test_frames/a.jpg", source="s", group="g", width=W, height=H,
            gsd_cm=2.25, boxes=people, ignore=[])]))
        rects = tiles(W, H)
        state = {"i": 0}

        def oracle(_):
            x0, y0, x1, y1 = rects[state["i"] % len(rects)]
            state["i"] += 1
            return [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0, 0.9, 0) for b in people
                    if b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1]

        ev = dict(conf_floor=0.05, fp_per_ha_budget=3.0, confirm_precision=0.95,
                  gates={"recall_overall": {"min": 0.9}})
        dp = dict(train_gsd_cm=2.25, tile=640, overlap=0.2)
        m = evaluate("oracle", fdir, tmp / "out", ev, dp, backend=FakeBackend(oracle),
                     crops=True)
        self.assertEqual(m["scout"]["recall"], 1.0)
        self.assertEqual(m["scout"]["fp"], 0)
        self.assertEqual(m["gates"][0]["result"], "PASS")
        self.assertTrue((tmp / "out" / "report.md").exists())
        self.assertTrue(json.loads((tmp / "out" / "thresholds.json").read_text())["scout_conf"])


if __name__ == "__main__":
    unittest.main()


class TestDemo(unittest.TestCase):
    def test_demo_renders_video_stills_and_summary(self):
        import cv2
        from rakshak_ml.boxes import tiles
        from rakshak_ml.demo import run_demo
        from rakshak_ml.runtime.backends import FakeBackend
        tmp = Path(tempfile.mkdtemp())
        fdir = tmp / "test_frames"
        fdir.mkdir()
        W, H = 1280, 720
        people = [[100, 100, 175, 120, 0], [700, 400, 720, 470, 2]]
        index = []
        for i in range(3):
            cv2.imwrite(str(fdir / f"f{i}.jpg"), np.full((H, W, 3), 70, np.uint8))
            index.append(dict(image=f"test_frames/f{i}.jpg", source="s", group="g", width=W,
                              height=H, gsd_cm=2.25, boxes=people, ignore=[]))
        (fdir / "index.json").write_text(json.dumps(index))
        rects = tiles(W, H)

        def make(found_both, false_alarm):
            st = {"i": 0}

            def fn(_):
                x0, y0, x1, y1 = rects[st["i"] % len(rects)]
                st["i"] += 1
                out = [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0, 0.9, 0)
                       for b in people[:2 if found_both else 1]
                       if b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1]
                if false_alarm and x0 == 0 and y0 == 0:
                    out.append((300, 300, 320, 340, 0.8, 0))
                return out
            return FakeBackend(fn)

        dp = dict(train_gsd_cm=2.25, tile=640, overlap=0.2)
        totals = run_demo("a", fdir, tmp / "out", compare="b", conf=0.5, deploy=dp,
                          names=("before", "after"), width=960,
                          backends=(make(False, True), make(True, False)))
        before, after = totals
        self.assertEqual((before["found"], before["missed"], before["false_alarms"]), (3, 3, 3))
        self.assertEqual((after["found"], after["missed"], after["false_alarms"]), (6, 0, 0))
        out = tmp / "out"
        self.assertEqual(len(list((out / "frames").glob("*.jpg"))), 3)
        self.assertGreater((out / "demo.mp4").stat().st_size, 0)
        self.assertTrue((out / "summary.png").exists())
        s = json.loads((out / "summary.json").read_text())
        self.assertEqual(s["models"][1]["recall"], 1.0)
        self.assertEqual(s["per_frame"][0]["after"]["found"], 2)
        frame = cv2.imread(str(next((out / "frames").glob("*.jpg"))))
        self.assertEqual(frame.shape[1], 960)
