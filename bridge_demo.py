"""Prove the Phase 1 seam without a GPU, a model, or any images.

We fake three YOLO outputs (PixelDetection) as if a drone at 50 m had seen
two people -- one of them twice, in overlapping tiles -- then run them
through the real camera projection and the real Phase 0 registry. The
registry should fuse the double sighting into ONE track and open a second
track for the other person. This is the exact path a trained detector will
travel; only the source of the pixel boxes differs.

    python3 bridge_demo.py
"""

from detector.yolo_detector import PixelDetection
from brain.camera import CameraModel, DronePose
from detector.adapter import RealPerception
from brain.registry import SurvivorRegistry


class _FakeDetector:
    """Stands in for YoloDetector so the demo needs no ultralytics/torch."""
    def __init__(self, dets):
        self._dets = dets

    def predict(self, frame):
        return self._dets


def main():
    img_w, img_h = 1920, 1080
    cam = CameraModel(img_w, img_h, hfov_deg=66.0)
    pose = DronePose(x=150.0, y=120.0, alt=50.0, yaw=0.0)

    print(f"Ground sample distance at {pose.alt:.0f} m: "
          f"{cam.gsd(pose.alt)*100:.1f} cm/px")

    # person A seen twice (slightly different pixels), person B once
    frame1 = [PixelDetection(cx=1200, cy=300, w=40, h=55, conf=0.82)]
    frame2 = [PixelDetection(cx=1207, cy=305, w=41, h=54, conf=0.77),   # A again
              PixelDetection(cx=520,  cy=760, w=38, h=52, conf=0.69)]   # B

    registry = SurvivorRegistry()
    percep = RealPerception(_FakeDetector([]), cam)

    for name, dets in (("frame 1", frame1), ("frame 2", frame2)):
        percep.detector = _FakeDetector(dets)
        n = percep.observe_into(None, pose, registry)
        print(f"{name}: {n} detection(s) projected")

    print("\nRegistry tracks (fused):")
    for t in registry.tracks:
        print(f"  {t.id}: world=({t.x:.1f}, {t.y:.1f}) m  "
              f"hits={t.hits}  confirmed={t.confirmed}  "
              f"sigma={t.sxx**0.5:.2f} m")
    assert len(registry.tracks) == 2, "expected the double sighting to fuse"
    print("\nOK: 3 detections -> 2 survivors. The dedupe seam works.")


if __name__ == "__main__":
    main()
