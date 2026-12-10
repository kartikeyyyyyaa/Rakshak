"""Pose history so each camera frame is projected with the pose it was taken at.

The camera and the autopilot run on different clocks and at different rates.
Projecting a frame with "the latest telemetry" mixes a pose from tens of
milliseconds later: at 15 m/s and 20 deg/s of roll rate that is ~0.5 m of
position and ~0.4 m of ground error at 50 m. So we keep a short history of
timestamped poses and interpolate at the frame's exposure time.

Timestamps are seconds on ONE clock, the companion computer's monotonic clock:
  * poses: stamp each MAVLink message with time.monotonic() on receipt, minus
    the measured link latency (or map ATTITUDE.time_boot_ms through
    TIMESYNC for better accuracy);
  * frames: libcamera's SensorTimestamp is CLOCK_BOOTTIME in nanoseconds;
    convert it to the same clock and use the MIDDLE of the exposure.
Measure the residual offset once on the bench (spin the camera past a known
target) and pass it as `offset`.
"""

import bisect
import math
from dataclasses import dataclass

from brain.camera import DronePose


@dataclass
class PoseSample:
    t: float          # seconds, companion monotonic clock
    x: float          # world metres east
    y: float          # world metres south
    alt: float        # height above ground, metres
    roll: float       # radians
    pitch: float      # radians
    yaw: float        # radians, heading (0 = north)


def _lerp_angle(a, b, f):
    d = math.atan2(math.sin(b - a), math.cos(b - a))     # shortest way round
    return a + f * d


class PoseBuffer:
    def __init__(self, horizon=3.0, max_gap=0.25, offset=0.0):
        """
        horizon  seconds of history kept
        max_gap  refuse to interpolate across a telemetry gap longer than this
        offset   seconds added to frame timestamps (bench-measured clock offset)
        """
        self.horizon = horizon
        self.max_gap = max_gap
        self.offset = offset
        self._t = []
        self._s = []

    def add(self, sample: PoseSample):
        if self._t and sample.t <= self._t[-1]:
            return                      # out-of-order or duplicate: ignore
        self._t.append(sample.t)
        self._s.append(sample)
        cut = bisect.bisect_left(self._t, sample.t - self.horizon)
        if cut:
            del self._t[:cut]
            del self._s[:cut]

    def newest(self):
        """Time of the latest pose sample (None if empty)."""
        return self._t[-1] if self._t else None

    def pose_at(self, t_frame, tilt=0.0, gps_sigma=1.2):
        """Interpolated DronePose at a frame's exposure time, or None.

        None means the frame cannot be geolocated safely (no samples on both
        sides of it, or a telemetry gap) -- drop the frame, don't guess.
        """
        t = t_frame + self.offset
        i = bisect.bisect_left(self._t, t)
        if i < len(self._t) and self._t[i] == t:
            return self._to_pose(self._s[i], tilt, gps_sigma)
        if i == 0 or i == len(self._t):
            return None                 # frame outside the pose history
        a, b = self._s[i - 1], self._s[i]
        if b.t - a.t > self.max_gap:
            return None
        f = (t - a.t) / (b.t - a.t)
        s = PoseSample(
            t=t,
            x=a.x + f * (b.x - a.x),
            y=a.y + f * (b.y - a.y),
            alt=a.alt + f * (b.alt - a.alt),
            roll=_lerp_angle(a.roll, b.roll, f),
            pitch=_lerp_angle(a.pitch, b.pitch, f),
            yaw=_lerp_angle(a.yaw, b.yaw, f),
        )
        return self._to_pose(s, tilt, gps_sigma)

    @staticmethod
    def _to_pose(s, tilt, gps_sigma):
        return DronePose(x=s.x, y=s.y, alt=s.alt, yaw=s.yaw, tilt=tilt,
                         gps_sigma=gps_sigma, roll=s.roll, pitch=s.pitch)
