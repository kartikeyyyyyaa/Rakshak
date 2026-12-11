"""VideoFileSource replay modes used to test the whole system on recorded
footage (tools/footage_mission.py): real-time pacing and looping."""
import os
import tempfile
import time
import unittest

try:
    import cv2
    import numpy as np
except ImportError:          # pragma: no cover
    cv2 = None

from rakshak_ml.runtime.sources import VideoFileSource


@unittest.skipIf(cv2 is None, "needs opencv")
class TestVideoReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.path = os.path.join(cls.dir, "clip.avi")
        w = cv2.VideoWriter(cls.path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
        for i in range(30):                       # 1 s of video at 30 fps
            w.write(np.full((48, 64, 3), i * 8, np.uint8))
        w.release()

    def test_plain_replay_ends_with_the_file(self):
        frames = list(VideoFileSource(self.path, fps=10))
        self.assertEqual(len(frames), 3 * 10 // 3)   # every 3rd frame of 30

    def test_loop_keeps_going_past_the_end(self):
        src = iter(VideoFileSource(self.path, fps=10, loop=True))
        frames = [next(src)[0] for _ in range(25)]   # 2.5 passes of a 10-frame clip
        self.assertEqual(len(frames), 25)
        self.assertEqual(int(frames[0][0, 0, 0]), int(frames[10][0, 0, 0]))   # restarted

    def test_realtime_paces_frames_at_the_camera_rate(self):
        src = iter(VideoFileSource(self.path, fps=20, realtime=True, loop=True))
        t0 = time.monotonic()
        stamps = [next(src)[1] for _ in range(11)]
        self.assertGreater(time.monotonic() - t0, 0.45)         # 10 periods of 50 ms
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        self.assertAlmostEqual(sum(gaps) / len(gaps), 0.05, delta=0.015)


if __name__ == "__main__":
    unittest.main()
