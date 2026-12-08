"""Frame-time pose lookup: interpolation, heading wrap, and refusing to guess."""

import math
import unittest

from flight.pose_buffer import PoseBuffer, PoseSample


def _s(t, x=0.0, yaw=0.0, roll=0.0):
    return PoseSample(t=t, x=x, y=0.0, alt=50.0, roll=roll, pitch=0.0, yaw=yaw)


class TestPoseBuffer(unittest.TestCase):
    def test_interpolates_position_and_attitude(self):
        b = PoseBuffer()
        b.add(_s(1.0, x=0.0, roll=0.0))
        b.add(_s(1.1, x=1.5, roll=math.radians(10)))
        p = b.pose_at(1.05)
        self.assertAlmostEqual(p.x, 0.75, places=9)
        self.assertAlmostEqual(p.roll, math.radians(5), places=9)

    def test_heading_wraps_the_short_way(self):
        b = PoseBuffer()
        b.add(_s(0.0, yaw=math.radians(179)))
        b.add(_s(0.1, yaw=math.radians(-179)))
        p = b.pose_at(0.05)
        self.assertAlmostEqual(abs(math.degrees(p.yaw)), 180, places=6)

    def test_exact_sample_time(self):
        b = PoseBuffer()
        b.add(_s(2.0, x=7.0))
        self.assertAlmostEqual(b.pose_at(2.0).x, 7.0)

    def test_refuses_outside_history_or_across_gaps(self):
        b = PoseBuffer(max_gap=0.25)
        b.add(_s(1.0))
        b.add(_s(2.0))                      # 1 s gap: telemetry dropped
        self.assertIsNone(b.pose_at(0.5))   # before history
        self.assertIsNone(b.pose_at(2.5))   # after history
        self.assertIsNone(b.pose_at(1.5))   # inside the gap

    def test_offset_and_horizon(self):
        b = PoseBuffer(horizon=1.0, offset=0.1)
        for i in range(30):
            b.add(_s(i * 0.1, x=float(i)))
        self.assertIsNone(b.pose_at(0.5))           # trimmed away
        self.assertAlmostEqual(b.pose_at(2.65).x, 27.5, places=9)   # 2.75 s

    def test_out_of_order_samples_ignored(self):
        b = PoseBuffer()
        b.add(_s(1.0, x=1.0))
        b.add(_s(0.5, x=99.0))
        b.add(_s(1.1, x=2.0))
        self.assertAlmostEqual(b.pose_at(1.05).x, 1.5, places=9)


if __name__ == "__main__":
    unittest.main()
