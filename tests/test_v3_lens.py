"""Lens calibration from fieldtest/calibrate_camera.py is applied when projecting boxes."""

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brain.camera import (CameraModel, DronePose, distort_normalised, load_calibration,  # noqa: E402
                          undistort_normalised)
from detector.yolo_detector import PixelDetection  # noqa: E402

W, H = 2304, 1296
DIST = [-0.28, 0.11, 0.0012, -0.0008, -0.02]       # a wide-angle action-camera lens


def det(u, v):
    return PixelDetection(cx=u, cy=v, w=60, h=25, conf=0.9)


class TestLens(unittest.TestCase):
    def test_undistort_inverts_the_lens_model(self):
        for x, y in [(0.0, 0.0), (0.3, -0.2), (0.6, 0.35), (-0.5, 0.3)]:
            xd, yd = distort_normalised(x, y, DIST)
            xu, yu = undistort_normalised(xd, yd, DIST)
            self.assertAlmostEqual(xu, x, places=4)
            self.assertAlmostEqual(yu, y, places=4)

    def test_zero_distortion_calibration_equals_the_pinhole_model(self):
        ideal = CameraModel(W, H, hfov_deg=70)
        calib = dict(K=[[ideal.fx, 0, W / 2], [0, ideal.fy, H / 2], [0, 0, 1]], dist=[0] * 5,
                     size=[W, H])
        cal = CameraModel(W, H, hfov_deg=10, calib=calib)       # hfov ignored when calibrated
        pose = DronePose(0, 0, 40.0)
        a, b = ideal.project(det(1900, 300), pose), cal.project(det(1900, 300), pose)
        self.assertAlmostEqual(a.x, b.x, places=6)
        self.assertAlmostEqual(a.y, b.y, places=6)

    def test_distorted_corner_pixel_lands_where_the_person_really_is(self):
        fx = (W / 2) / math.tan(math.radians(35))
        K = [[fx, 0, W / 2 + 7], [0, fx, H / 2 - 4], [0, 0, 1]]
        pose = DronePose(10, 20, 40.0)
        # where an ideal camera would image a person near the frame corner...
        xn, yn = (2100 - K[0][2]) / fx, (1150 - K[1][2]) / fx
        truth = CameraModel(W, H, calib=dict(K=K, dist=[0] * 5, size=[W, H])).project(
            det(2100, 1150), pose)
        # ...and where the real (distorting) lens puts it in the image
        xd, yd = distort_normalised(xn, yn, DIST)
        u, v = K[0][2] + xd * fx, K[1][2] + yd * fx
        lens = CameraModel(W, H, calib=dict(K=K, dist=DIST, size=[W, H]))
        naive = CameraModel(W, H, calib=dict(K=K, dist=[0] * 5, size=[W, H]))
        got, bad = lens.project(det(u, v), pose), naive.project(det(u, v), pose)
        self.assertLess(math.hypot(got.x - truth.x, got.y - truth.y), 0.02)
        self.assertGreater(math.hypot(bad.x - truth.x, bad.y - truth.y), 1.0)   # ignoring it costs metres

    def test_calibration_file_from_the_field_tool(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "camera_calib.json")
            with open(p, "w") as f:
                json.dump(dict(K=[[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], dist=DIST,
                               summary=dict(image_size=[1280, 720])), f)
            c = load_calibration(p)
        cam = CameraModel(W, H, calib=c)            # flying at 2304 x 1296, calibrated at 1280 x 720
        self.assertAlmostEqual(cam.fx, 1000 * W / 1280)
        self.assertAlmostEqual(cam.cy, 360 * H / 720)


if __name__ == "__main__":
    unittest.main()
