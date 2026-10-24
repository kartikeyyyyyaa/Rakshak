"""Phase 1 perception: a real detector behind the same seam the mock used.

Pipeline: camera frame -> YoloDetector (tiled) -> PixelDetection list ->
camera projection (brain/camera.py) -> world Fix -> registry. Everything
downstream of the registry is unchanged from Phase 0.
"""
from detector.yolo_detector import YoloDetector, PixelDetection  # noqa: F401
