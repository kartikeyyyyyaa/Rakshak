"""Phase 1-2: tiling, camera projection, geolocation."""

import math
import unittest

from detector.tiling import tiles, nms
from detector.yolo_detector import PixelDetection
from brain.camera import CameraModel, DronePose
from flight.geo import ArenaFrame
import config


class TestTiling(unittest.TestCase):
    def test_tiles_cover_every_pixel(self):
        w, h = 1920, 1080
        covered = [[False] * w for _ in range(0, h, 60)]
        for (x0, y0, x1, y1) in tiles(w, h, 640, 0.2):
            self.assertLessEqual(x1, w)
            self.assertLessEqual(y1, h)
            for ri, y in enumerate(range(0, h, 60)):
                if y0 <= y < y1:
                    for x in range(x0, x1):
                        covered[ri][x] = True
        self.assertTrue(all(all(r) for r in covered))

    def test_small_frame_is_one_tile(self):
        self.assertEqual(list(tiles(500, 400, 640)), [(0, 0, 500, 400)])

    def test_nms_keeps_best_of_overlapping_duplicates(self):
        a = PixelDetection(100, 100, 40, 50, 0.9)
        b = PixelDetection(103, 101, 40, 50, 0.6)      # same person, other tile
        c = PixelDetection(400, 300, 40, 50, 0.7)      # someone else
        kept = nms([b, a, c])
        self.assertEqual(len(kept), 2)
        self.assertIn(a, kept)
        self.assertIn(c, kept)


class TestCamera(unittest.TestCase):
    def setUp(self):
        self.cam = CameraModel(1920, 1080, hfov_deg=66.0)

    def test_gsd_at_50m_matches_mission_physics(self):
        self.assertAlmostEqual(self.cam.gsd(50.0) * 100, 3.38, delta=0.05)   # cm/px

    def test_centre_pixel_is_directly_below(self):
        f = self.cam.project(PixelDetection(960, 540, 40, 50, 0.9), DronePose(100, 120, 50))
        self.assertAlmostEqual(f.x, 100, places=6)
        self.assertAlmostEqual(f.y, 120, places=6)

    def test_yaw_rotates_the_offset(self):
        det = PixelDetection(960 + 300, 540, 40, 50, 0.9)          # right of centre
        f0 = self.cam.project(det, DronePose(0, 0, 50, yaw=0.0))
        f90 = self.cam.project(det, DronePose(0, 0, 50, yaw=math.pi / 2))
        self.assertGreater(f0.x, 5)
        self.assertAlmostEqual(f0.y, 0, places=6)
        self.assertGreater(f90.y, 5)
        self.assertAlmostEqual(f90.x, 0, places=6)

    def test_tilt_stretches_error_along_the_look_direction(self):
        det = PixelDetection(960, 540, 40, 50, 0.9)
        nadir = self.cam.project(det, DronePose(0, 0, 50, yaw=0.0, tilt=0.0))
        tilted = self.cam.project(det, DronePose(0, 0, 50, yaw=0.0, tilt=math.radians(40)))
        self.assertAlmostEqual(nadir.sxx, nadir.syy, places=9)
        self.assertGreater(tilted.sxx, tilted.syy)


class TestGeo(unittest.TestCase):
    def test_round_trip_is_millimetre_exact(self):
        fr = ArenaFrame.from_home(23.2599, 77.4126)
        for (x, y) in [(0, 0), (158, 302), (316, 316), (41.5, 207.25)]:
            lat, lon = fr.to_gps(x, y)
            x2, y2 = fr.to_local(lat, lon)
            self.assertAlmostEqual(x, x2, delta=1e-3)
            self.assertAlmostEqual(y, y2, delta=1e-3)

    def test_home_maps_to_the_pad(self):
        fr = ArenaFrame.from_home(23.2599, 77.4126)
        lat, lon = fr.to_gps(*config.HOME)
        self.assertAlmostEqual(lat, 23.2599, places=7)
        self.assertAlmostEqual(lon, 77.4126, places=7)

    def test_axes_point_east_and_south(self):
        fr = ArenaFrame(23.0, 77.0)
        lat_e, lon_e = fr.to_gps(100, 0)
        lat_s, lon_s = fr.to_gps(0, 100)
        self.assertGreater(lon_e, 77.0)
        self.assertLess(lat_s, 23.0)


if __name__ == "__main__":
    unittest.main()
