"""Camera model: a pixel detection -> a world coordinate with uncertainty.

A pixel defines a ray. We rotate that ray from the camera into the world using
the camera's mount on the airframe and the airframe's attitude (roll, pitch,
yaw) at the moment the frame was exposed, then intersect it with flat ground
`alt` metres below the drone. Ignoring roll and pitch is not an option on a
real aircraft: an unmodelled 10 deg bank at 50 m moves a fix ~8.8 m.

Frames (all right-handed):

  camera  x = image right, y = image down, z = optical axis (out of the lens)
  body    FRD: x forward, y right, z down (ArduPilot convention)
  NED     x north, y east, z down
  world   the brain's arena frame: x = EAST, y = SOUTH (see flight/geo.py)

Mount: with tilt = 0 the camera looks straight down and the TOP of the image
points toward the nose. `tilt` pitches the optical axis forward off nadir.

`DronePose.yaw` is the compass heading (0 = north, +pi/2 = east), i.e.
ArduPilot ATTITUDE.yaw. At yaw 0 image-right points east, matching the old
convention, so callers keep working; what changed is that image-UP now maps
north (the old code mirrored it south) and roll/pitch/tilt move the fix.

Covariance is linearised: pixel noise, attitude noise and altitude noise are
pushed through the projection by finite differences, plus isotropic GPS
noise. The ellipse therefore stretches along the look direction on its own
when the camera or the aircraft is tilted.

Assumptions: flat ground, square pixels, no lens distortion. Calibrate the
intrinsics and the mount angles before trusting fixes from real frames.
"""

import math
from dataclasses import dataclass

from brain.geolocation import Fix


@dataclass
class DronePose:
    x: float          # world position, metres (east)
    y: float          # world position, metres (south)
    alt: float        # height above ground, metres
    yaw: float = 0.0  # heading, radians, 0 = north, +pi/2 = east
    tilt: float = 0.0 # camera mount pitch forward off nadir, radians
    gps_sigma: float = 1.2   # drone position 1-sigma, metres
    roll: float = 0.0        # airframe roll, radians, right wing down = +
    pitch: float = 0.0       # airframe pitch, radians, nose up = +
    att_sigma: float = math.radians(1.0)   # attitude 1-sigma per axis
    alt_sigma: float = 1.0                 # height-above-ground 1-sigma, m


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def _matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def _body_to_ned(roll, pitch, yaw):
    """ZYX Euler rotation (yaw, then pitch, then roll), body FRD -> NED."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def _cam_to_body(tilt):
    """Camera -> body for a nadir mount pitched forward by `tilt`.

    At tilt 0: cam x (right) = body y (right), cam y (down the image) =
    body -x (toward the tail), cam z (optical axis) = body z (down).
    Tilting forward rotates the optical axis toward +x (the nose).
    """
    ct, st = math.cos(tilt), math.sin(tilt)
    # columns are the camera axes expressed in body coordinates
    x_c = (0.0, 1.0, 0.0)
    y_c = (-ct, 0.0, st)
    z_c = (st, 0.0, ct)
    return [[x_c[i], y_c[i], z_c[i]] for i in range(3)]


def load_calibration(path):
    """camera_calib.json from fieldtest/calibrate_camera.py -> dict(K, dist, size)."""
    import json
    with open(path) as f:
        c = json.load(f)
    size = c.get("summary", {}).get("image_size") or c.get("image_size")
    return dict(K=c["K"], dist=list(c.get("dist", [])) + [0.0] * 5, size=size)


def undistort_normalised(xd, yd, dist, iters=8):
    """Invert the Brown-Conrady lens model (OpenCV k1 k2 p1 p2 k3) for one
    normalised image point, the same fixed-point iteration cv2.undistortPoints
    uses. Pure Python so the brain keeps no OpenCV dependency."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    x, y = xd, yd
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return x, y


def distort_normalised(x, y, dist):
    """Forward lens model (for tests and simulation)."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


class CameraModel:
    # rays flatter than this (deg below the horizon) are rejected: their
    # ground intersection is too far away and too sensitive to attitude error
    MIN_DEPRESSION_DEG = 20.0

    def __init__(self, img_w, img_h, hfov_deg=66.0, pixel_sigma=2.0, calib=None):
        """calib: load_calibration() result (or None for an ideal pinhole from
        hfov_deg). Its K is scaled from the calibration resolution to img_w x
        img_h, and lens distortion is removed from every pixel before the ray
        is cast."""
        self.img_w = img_w
        self.img_h = img_h
        self.hfov = math.radians(hfov_deg)
        self.pixel_sigma = pixel_sigma
        self.fx = (img_w / 2.0) / math.tan(self.hfov / 2.0)
        self.fy = self.fx
        self.cx, self.cy = img_w / 2.0, img_h / 2.0
        self.dist = None
        if calib:
            cw, ch = calib.get("size") or (img_w, img_h)
            sx, sy = img_w / float(cw), img_h / float(ch)
            K = calib["K"]
            self.fx, self.fy = K[0][0] * sx, K[1][1] * sy
            self.cx, self.cy = K[0][2] * sx, K[1][2] * sy
            self.hfov = 2 * math.atan(img_w / (2 * self.fx))
            if any(abs(v) > 1e-12 for v in calib.get("dist", [])):
                self.dist = calib["dist"]

    def gsd(self, alt):
        """Ground sample distance at nadir, metres per pixel."""
        return alt / self.fx

    def _ground(self, u, v, x, y, alt, roll, pitch, yaw, tilt):
        """Pixel (u, v) -> (world_x, world_y), or None if the ray misses."""
        xn, yn = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        if self.dist is not None:
            xn, yn = undistort_normalised(xn, yn, self.dist)
        ray_c = [xn, yn, 1.0]
        r = _matmul(_body_to_ned(roll, pitch, yaw), _cam_to_body(tilt))
        n, e, d = _matvec(r, ray_c)
        norm = math.sqrt(n * n + e * e + d * d)
        if d / norm < math.sin(math.radians(self.MIN_DEPRESSION_DEG)):
            return None
        s = alt / d
        return x + s * e, y - s * n          # world: x east, y south

    def project(self, det, pose: DronePose):
        """PixelDetection + DronePose -> world Fix with 2x2 covariance.

        Returns None when the pixel's ray does not reach the ground at a
        usable angle (near or above the horizon in a steep bank).
        """
        args = dict(u=det.cx, v=det.cy, x=pose.x, y=pose.y, alt=pose.alt,
                    roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw,
                    tilt=pose.tilt)
        centre = self._ground(**args)
        if centre is None:
            return None
        wx, wy = centre

        # linearised error propagation: one column per noise source
        sources = [("u", self.pixel_sigma), ("v", self.pixel_sigma),
                   ("roll", pose.att_sigma), ("pitch", pose.att_sigma),
                   ("yaw", pose.att_sigma), ("alt", pose.alt_sigma)]
        gps_var = pose.gps_sigma ** 2
        sxx, syy, sxy = gps_var, gps_var, 0.0
        for name, sigma in sources:
            if sigma <= 0:
                continue
            p, m = dict(args), dict(args)
            p[name] += sigma
            m[name] -= sigma
            gp, gm = self._ground(**p), self._ground(**m)
            if gp is None or gm is None:
                return None        # too close to the horizon to trust
            jx = (gp[0] - gm[0]) / 2.0      # d(world)/d(source) * sigma
            jy = (gp[1] - gm[1]) / 2.0
            sxx += jx * jx
            syy += jy * jy
            sxy += jx * jy
        return Fix(wx, wy, sxx, syy, sxy, det.conf)
