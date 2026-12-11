"""Frame sources: the Pi camera in flight, files for replay and testing.

Every source yields (frame_bgr, t_exposure_s) where t_exposure is the MIDDLE
of the exposure on CLOCK_MONOTONIC, the clock the flight software stamps
MAVLink poses with.
"""

import time
from pathlib import Path


class PiCameraSource:
    """Raspberry Pi Camera Module 3 via picamera2 (apt install python3-picamera2).

    Fixed shutter (motion blur), fixed focus (no AF hunting over water),
    2304x1296 full-field binned mode. Hardware-only: not exercised in CI.
    """

    def __init__(self, width=2304, height=1296, fps=3, exposure_us=1000,
                 analogue_gain=None, lens_position=0.0):
        from picamera2 import Picamera2
        from libcamera import controls
        self.period = 1.0 / fps
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},   # BGR byte order
            sensor={"output_size": (width, height)},
            buffer_count=4)
        self.cam.configure(cfg)
        ctl = {"AeEnable": analogue_gain is None, "ExposureTime": int(exposure_us),
               "AfMode": controls.AfModeEnum.Manual, "LensPosition": float(lens_position),
               "FrameDurationLimits": (int(1e6 / 30), int(1e6 / 30))}
        if analogue_gain is not None:
            ctl["AnalogueGain"] = float(analogue_gain)
        self.cam.set_controls(ctl)
        self.cam.start()
        self._next = time.monotonic()

    def __iter__(self):
        while True:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
            self._next += self.period
            req = self.cam.capture_request()
            try:
                frame = req.make_array("main")
                md = req.get_metadata()
            finally:
                req.release()
            # SensorTimestamp: ns on the kernel's monotonic/boottime base.
            # Add half the exposure to reach mid-exposure. Any constant left
            # over is the bench-measured offset the flight software applies.
            ts = md.get("SensorTimestamp")
            exp = md.get("ExposureTime", 0) * 1e-6
            t = (ts * 1e-9 + exp / 2) if ts else time.monotonic()
            yield frame, t

    def close(self):
        self.cam.stop()


class ImageFolderSource:
    """Replay a folder of images (sorted) at a fixed rate -- bench and laptop tests."""

    def __init__(self, folder, fps=None, loop=False):
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)
        if not self.files:
            raise FileNotFoundError(f"no images in {folder}")
        self.period = 1.0 / fps if fps else 0.0
        self.loop = loop

    def __iter__(self):
        import cv2
        while True:
            for f in self.files:
                t0 = time.monotonic()
                img = cv2.imread(str(f))
                if img is not None:
                    yield img, t0
                if self.period:
                    time.sleep(max(0.0, self.period - (time.monotonic() - t0)))
            if not self.loop:
                return

    def close(self):
        pass


class VideoFileSource:
    """Replay a recorded flight video.

    realtime: deliver frames at `fps` of wall-clock time, like a live camera
    (otherwise as fast as they can be read). loop: start again at the end, so
    a short clip can stand in for a camera during a whole (SITL) mission."""

    def __init__(self, path, fps=None, realtime=False, loop=False):
        import cv2
        self.path, self.realtime, self.loop = str(path), realtime, loop
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(path)
        src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.step = max(1, round(src_fps / fps)) if fps else 1
        self.period = 1.0 / fps if (fps and realtime) else 0.0

    def __iter__(self):
        import cv2
        i = 0
        nxt = time.monotonic()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if not self.loop:
                    return
                self.cap.release()
                self.cap = cv2.VideoCapture(self.path)
                i = 0
                continue
            if i % self.step == 0:
                if self.period:
                    now = time.monotonic()
                    if nxt > now:
                        time.sleep(nxt - now)
                    nxt = max(nxt + self.period, time.monotonic() - self.period)
                yield frame, time.monotonic()
            i += 1

    def close(self):
        self.cap.release()
