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

    def test_seam_truncated_box_is_merged_across_tiles(self):
        # same person: full box in tile 0, a 7 px sliver cut by the seam in
        # tile 1. IoU is only 0.35, so plain NMS kept both (a phantom survivor).
        full = PixelDetection(600, 300, 20, 60, 0.8, tile=0)
        sliver = PixelDetection(593.5, 300, 7, 60, 0.6, tile=1)
        self.assertEqual(nms([full, sliver]), [full])

    def test_overlapping_people_in_one_tile_are_kept(self):
        # two real people, one box mostly inside the other, SAME tile:
        # the seam rule must not fire
        a = PixelDetection(600, 300, 20, 60, 0.8, tile=3)
        b = PixelDetection(593.5, 300, 7, 60, 0.6, tile=3)
        self.assertEqual(len(nms([a, b])), 2)

    def test_seam_duplicate_no_longer_reaches_registry_as_two(self):
        from brain.registry import SurvivorRegistry
        cam = CameraModel(1920, 1080)
        reg = SurvivorRegistry()
        pose = DronePose(100, 100, 50)
        for _ in range(4):
            dets = nms([PixelDetection(600, 300, 20, 60, 0.8, tile=0),
                        PixelDetection(593.5, 300, 7, 60, 0.6, tile=1)])
            reg.update([cam.project(d, pose) for d in dets])
        self.assertEqual(len(reg.tracks), 1)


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

    def test_image_top_points_along_the_heading(self):
        # world y is SOUTH; heading 0 is north, so the top of the image must
        # land at smaller y. (The old projection mirrored this to the south.)
        top = PixelDetection(960, 100, 20, 20, 0.9)
        north = self.cam.project(top, DronePose(100, 100, 50, yaw=0.0))
        self.assertLess(north.y, 95)
        self.assertAlmostEqual(north.x, 100, places=6)
        east = self.cam.project(top, DronePose(100, 100, 50, yaw=math.pi / 2))
        self.assertGreater(east.x, 105)
        self.assertAlmostEqual(east.y, 100, places=6)

    def test_roll_moves_the_fix_sideways(self):
        # right wing down -> a belly camera looks left (west at heading 0)
        centre = PixelDetection(960, 540, 20, 20, 0.9)
        f = self.cam.project(centre, DronePose(0, 0, 50, yaw=0.0, roll=math.radians(10)))
        self.assertAlmostEqual(f.x, -50 * math.tan(math.radians(10)), places=6)
        self.assertAlmostEqual(f.y, 0, places=6)

    def test_pitch_and_mount_tilt_move_the_fix_forward(self):
        centre = PixelDetection(960, 540, 20, 20, 0.9)
        expect = -50 * math.tan(math.radians(20))           # north = -y
        nose_up = self.cam.project(centre, DronePose(0, 0, 50, pitch=math.radians(20)))
        mount = self.cam.project(centre, DronePose(0, 0, 50, tilt=math.radians(20)))
        self.assertAlmostEqual(nose_up.y, expect, places=6)
        self.assertAlmostEqual(mount.y, expect, places=6)

    def test_round_trip_under_combined_attitude(self):
        # forward-project known ground points into the image through an
        # independent pinhole model, then check project() recovers them
        import random
        from brain.camera import _body_to_ned, _cam_to_body, _matmul
        rng = random.Random(7)
        for _ in range(200):
            roll, pitch = rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25)
            yaw, tilt = rng.uniform(-math.pi, math.pi), rng.uniform(0, 0.4)
            pose = DronePose(30.0, -20.0, 50.0, yaw=yaw, tilt=tilt,
                             roll=roll, pitch=pitch)
            r = _matmul(_body_to_ned(roll, pitch, yaw), _cam_to_body(tilt))
            gx, gy = 30.0 + rng.uniform(-25, 25), -20.0 + rng.uniform(-25, 25)
            ned = (-(gy - pose.y), gx - pose.x, pose.alt)     # world -> NED offset
            cam = [sum(r[k][i] * ned[k] for k in range(3)) for i in range(3)]
            if cam[2] <= 0:
                continue
            u = self.cam.img_w / 2 + self.cam.fx * cam[0] / cam[2]
            v = self.cam.img_h / 2 + self.cam.fy * cam[1] / cam[2]
            if not (0 <= u < self.cam.img_w and 0 <= v < self.cam.img_h):
                continue
            f = self.cam.project(PixelDetection(u, v, 10, 10, 0.9), pose)
            if f is None:
                continue
            self.assertAlmostEqual(f.x, gx, places=6)
            self.assertAlmostEqual(f.y, gy, places=6)

    def test_ray_near_the_horizon_is_rejected(self):
        centre = PixelDetection(960, 540, 20, 20, 0.9)
        self.assertIsNone(self.cam.project(centre, DronePose(0, 0, 50, roll=math.radians(80))))

    def test_tilt_stretches_error_along_the_look_direction(self):
        det = PixelDetection(960, 540, 40, 50, 0.9)
        nadir = self.cam.project(det, DronePose(0, 0, 50, yaw=0.0, tilt=0.0))
        tilted = self.cam.project(det, DronePose(0, 0, 50, yaw=0.0, tilt=math.radians(40)))
        self.assertAlmostEqual(nadir.sxx, nadir.syy, delta=0.05 * nadir.sxx)
        # heading 0 looks north, i.e. along world y
        self.assertGreater(tilted.syy, 1.5 * tilted.sxx)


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
