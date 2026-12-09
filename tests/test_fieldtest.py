"""Field-test tools recover known answers from synthetic data."""

import csv
import importlib.util
import math
import os
import random
import tempfile
import threading
import unittest

import config
from brain import drop_model
from fieldtest import drop_score, flight_log, geotag_score, range_test
from flight.geo import ArenaFrame

ORIGIN = (23.2596, 77.4116)


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class TestGeotagScore(unittest.TestCase):
    def test_bias_misses_and_false_tags(self):
        fr = ArenaFrame(*ORIGIN)
        rng = random.Random(1)
        markers, tags = [], []
        for i in range(10):
            x, y = rng.uniform(20, 300), rng.uniform(20, 300)
            la, lo = fr.to_gps(x, y)
            markers.append(dict(id=f"M{i}", lat=la, lon=lo))
            if i == 9:
                continue                                   # one miss
            # 1.5 m east bias + 0.3 m noise
            tx, ty = x + 1.5 + rng.gauss(0, 0.3), y + rng.gauss(0, 0.3)
            la, lo = fr.to_gps(tx, ty)
            tags.append(dict(survivor_id=f"S{i}", status="DELIVERED", lat=la, lon=lo, r95_m=2.5))
        la, lo = fr.to_gps(5, 5)
        tags.append(dict(survivor_id="S99", status="CONFIRMED", lat=la, lon=lo, r95_m=2.0))
        tags.append(dict(survivor_id="S98", status="REJECTED", lat=la, lon=lo, r95_m=2.0))
        r = geotag_score.score(markers, tags)
        self.assertEqual(r["matched"], 9)
        self.assertEqual(r["missed"], ["M9"])
        self.assertEqual(r["false_tags"], ["S99"])
        self.assertAlmostEqual(r["bias"]["east_m"], 1.5, delta=0.3)
        self.assertAlmostEqual(r["bias"]["north_m"], 0.0, delta=0.3)
        self.assertLess(r["after_bias_removed"]["mean_m"], 0.6)
        self.assertTrue(any("Systematic offset" in d for d in r["diagnosis"]))

    def test_arena_metres_input(self):
        m = [dict(id="A", x_m=10, y_m=10)]
        t = [dict(survivor_id="S0", status="CONFIRMED", x_m=10.6, y_m=10.8, r95_m=2)]
        r = geotag_score.score(m, t)
        self.assertAlmostEqual(r["errors"]["mean_m"], 1.0, places=3)
        self.assertEqual(r["pairs"][0]["north_m"], -0.8)


class TestDropScore(unittest.TestCase):
    def test_points_and_cd_fit(self):
        fr = ArenaFrame(*ORIGIN)
        rng = random.Random(2)
        true_cd, rows = 1.4, []
        for i in range(12):
            wind_speed, wind_from = rng.uniform(1, 6), rng.uniform(0, 360)
            w = drop_score.wind_vec(wind_speed, wind_from)
            rx, ry = rng.uniform(50, 250), rng.uniform(50, 250)
            dx, dy, _ = drop_model.fall(4.0, 0, 0, w, cd=true_cd)
            lx, ly = rx + dx + rng.gauss(0, 0.05), ry + dy + rng.gauss(0, 0.05)
            tx, ty = rx + dx + rng.gauss(0, 1.0), ry + dy + rng.gauss(0, 1.0)
            row = dict(id=f"D{i}")
            for k, (x, y) in (("target", (tx, ty)), ("landed", (lx, ly)), ("release", (rx, ry))):
                row[f"{k}_lat"], row[f"{k}_lon"] = fr.to_gps(x, y)
            row.update(release_alt_m=4.0, wind_mps=wind_speed, wind_from_deg=wind_from)
            rows.append(row)
        r = drop_score.score(rows)
        self.assertEqual(r["drops"], 12)
        self.assertAlmostEqual(r["fit"]["kit_drag_cd"], true_cd, delta=0.15)
        self.assertLess(r["fit"]["release_jitter_m"], 0.15)
        self.assertTrue(0 <= r["mean_points"] <= 20)

    def test_wind_direction_convention(self):
        # wind FROM the north blows the kit SOUTH (+y in the arena frame)
        wx, wy = drop_score.wind_vec(5.0, 0.0)
        self.assertAlmostEqual(wx, 0.0, places=6)
        self.assertAlmostEqual(wy, 5.0, places=6)
        self.assertEqual(drop_model.score_for_error(0.9), 20)


class TestFlightLog(unittest.TestCase):
    def _trace(self):
        """take off to 40, descend to 15 (10 s), to 4 (5 s), climb (12 s), land (30 s)."""
        alt, t = [], 0.0
        def ramp(a, b, dur, hold=3.0):
            nonlocal t
            n = int(dur * 10)
            for i in range(n):
                alt.append((t, a + (b - a) * i / n)); t += 0.1
            for _ in range(int(hold * 10)):
                alt.append((t, b)); t += 0.1
        ramp(0, 40, 16)
        ramp(40, 15, 10)
        ramp(15, 4, 5)
        ramp(4, 40, 12)
        ramp(40, 0, 30, hold=5)
        return alt

    def test_leg_times(self):
        alt = self._trace()
        self.assertEqual(len(flight_log.airborne(alt)), 1)
        d = flight_log.leg_time(alt, 40, 15)
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0], 10.0, delta=1.0)
        self.assertAlmostEqual(flight_log.leg_time(alt, 15, 4)[0], 5.0, delta=1.0)
        self.assertAlmostEqual(flight_log.leg_time(alt, 4, 40)[0], 12.0, delta=1.0)
        land = flight_log.leg_time(alt, 40, 0.3)
        self.assertEqual(len(land), 1)               # the dip to 15/4 does not count as landing
        self.assertAlmostEqual(land[0], 30.0, delta=1.5)

    def test_phase(self):
        self.assertEqual(flight_log.phase(0.2, -1.0), "climb")
        self.assertEqual(flight_log.phase(0.2, 1.0), "descend")
        self.assertEqual(flight_log.phase(8.0, 0.0), "cruise")
        self.assertEqual(flight_log.phase(0.1, 0.0), "hover")

    SITL_BIN = "/home/claude/sitl/run/i1/logs/00000001.BIN"

    @unittest.skipUnless(os.path.exists(SITL_BIN) and importlib.util.find_spec("pymavlink"),
                         "SITL log or pymavlink not on this machine")
    def test_real_sitl_log(self):
        r = flight_log.analyse(self.SITL_BIN)
        self.assertGreater(r["airborne_s"], 60)
        self.assertIn("measured_s", r["legs"]["CLIMB_AFTER_DROP_S"])
        self.assertGreater(r["battery"]["drain_pct_per_s"], 0)


class TestCalibrateCamera(unittest.TestCase):
    def test_recovers_fov(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("opencv not installed")
        from fieldtest import calibrate_camera as cc
        W, H, hfov = 1280, 720, 70.0
        f = W / 2 / math.tan(math.radians(hfov / 2))
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        cols, rows, sq = 9, 6, 0.025
        # a board image: (cols+1) x (rows+1) squares, 60 px each, white margin
        px = 60
        board = np.full(((rows + 3) * px, (cols + 3) * px), 255, np.uint8)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    board[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
        # board pixel -> board metres (inner corner (0,0) is at pixel (2px, 2px))
        B = np.array([[sq / px, 0, -2 * sq], [0, sq / px, -2 * sq], [0, 0, 1]])
        rng = np.random.default_rng(0)
        imgs = []
        for i in range(14):
            rv = rng.uniform(-0.45, 0.45, 3)
            R, _ = cv2.Rodrigues(rv)
            t = np.array([rng.uniform(-0.12, 0.05), rng.uniform(-0.08, 0.03), rng.uniform(0.35, 0.6)])
            Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ B
            img = cv2.warpPerspective(board, Hm, (W, H), borderValue=255)
            imgs.append((f"v{i}", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
        found, size = cc.find_corners(imgs, cols, rows)
        self.assertGreaterEqual(len(found), 8)
        cal = cc.calibrate(found, size, cols, rows, 25.0)
        s = cc.summarise(cal, size)
        self.assertAlmostEqual(s["hfov_deg"], hfov, delta=1.0)
        self.assertLess(cal["rms_px"], 0.5)


class TestRangeTest(unittest.TestCase):
    def test_loopback_no_loss(self):
        th = threading.Thread(target=range_test.echo, args=(14799, 2.5), daemon=True)
        th.start()
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "r.csv")
            range_test.send("127.0.0.1:14799", log, rate=20, seconds=1.5, timeout=0.5)
            s = range_test.summary(log)
        th.join(3)
        self.assertGreater(s["rows"], 15)
        self.assertEqual(s["overall_loss_pct"], 0.0)

    def test_summary_bands(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "r.csv")
            rows = []
            for i in range(400):
                dist = i * 1.0
                lost = 1 if (dist > 300 and i % 3 == 0) or dist > 375 else 0
                rows.append(dict(seq=i, t_send=i, lat="", lon="", alt_m="", dist_m=dist,
                                 lost=lost, rtt_ms="" if lost else 20))
            _write(log, rows)
            s = range_test.summary(log)
        self.assertEqual(s["loss_over_10pct_from_m"], 300.0)
        self.assertEqual(s["link_up_to_m"], 375.0)
        self.assertEqual(round(range_test.dist_m(ORIGIN, ORIGIN[0] + 0.001, ORIGIN[1]), 0), 111.0)


if __name__ == "__main__":
    unittest.main()
