"""The seam: real detections -> the Phase 0 brain, unchanged.

`RealPerception` is the drop-in replacement for `MockDetector`. Where the
mock read survivor ground truth, this runs YOLO on a real frame and projects
each box to a world Fix through the camera model. The Fixes go straight into
the same `SurvivorRegistry`, so coverage, allocation, the executor and the
safety supervisor never know the detector changed.

Feed it frames from real footage, from the drones' cameras, or from a
renderer later. The Phase 0 sim has no images, so it keeps using the mock;
this path is exercised by `detect_image.py` and `bridge_demo.py`.
"""

from brain.camera import CameraModel, DronePose


class RealPerception:
    def __init__(self, detector, camera: CameraModel):
        self.detector = detector          # a YoloDetector
        self.camera = camera

    def fixes_from_frame(self, frame, pose: DronePose):
        """Run the detector on one frame and return world Fixes.

        `pose` must be the drone's pose at the frame's exposure time (see
        flight/pose_buffer.py), including roll and pitch. Detections whose
        ray never reaches the ground at a usable angle are dropped.
        """
        fixes = (self.camera.project(d, pose)
                 for d in self.detector.predict(frame))
        return [f for f in fixes if f is not None]

    def observe_into(self, frame, pose: DronePose, registry):
        """Detect, project, and fold the Fixes into a shared registry.

        Returns the number of fixes produced this frame.
        """
        fixes = self.fixes_from_frame(frame, pose)
        registry.update(fixes)
        return len(fixes)
