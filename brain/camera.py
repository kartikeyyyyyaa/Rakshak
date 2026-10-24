"""Camera model: a pixel detection -> a world coordinate with uncertainty.

Phase 1 gave the projection; Phase 2 gives it a real 2x2 covariance. A nadir
(straight-down) camera has a roughly isotropic ground error. Tilt the camera
off nadir and the error stretches along the look (range) direction because a
pixel there covers more ground -- so the covariance becomes an ellipse, not a
circle. The registry's fusion consumes that ellipse directly.

    ground_offset = (pixel_offset / focal_px) * alt        (nadir)

Assumptions: flat ground, square pixels, no lens distortion. Good for Phase
1-2; a DEM and full calibration come with real flight data.
"""

import math
from dataclasses import dataclass

from brain.geolocation import Fix


@dataclass
class DronePose:
    x: float          # world position, metres
    y: float
    alt: float        # altitude above ground, metres
    yaw: float = 0.0  # radians, 0 = camera-right points world +x (east)
    tilt: float = 0.0 # radians off nadir (0 = straight down)
    gps_sigma: float = 1.2   # drone position 1-sigma, metres


class CameraModel:
    def __init__(self, img_w, img_h, hfov_deg=66.0, pixel_sigma=2.0):
        self.img_w = img_w
        self.img_h = img_h
        self.hfov = math.radians(hfov_deg)
        self.pixel_sigma = pixel_sigma
        self.fx = (img_w / 2.0) / math.tan(self.hfov / 2.0)
        self.fy = self.fx

    def gsd(self, alt):
        """Ground sample distance, metres per pixel, at this altitude."""
        return alt / self.fx

    def project(self, det, pose: DronePose) -> Fix:
        """PixelDetection + DronePose -> world Fix with 2x2 covariance."""
        du = det.cx - self.img_w / 2.0
        dv = det.cy - self.img_h / 2.0
        gx_cam = (du / self.fx) * pose.alt
        gy_cam = (-dv / self.fy) * pose.alt
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        wx = pose.x + gx_cam * c - gy_cam * s
        wy = pose.y + gx_cam * s + gy_cam * c

        # covariance: cross-range from pixel error; along-range stretched by tilt
        gps_var = pose.gps_sigma ** 2
        sigma_cross = self.pixel_sigma * self.gsd(pose.alt)
        cos_t = max(math.cos(pose.tilt), 0.2)
        sigma_along = sigma_cross / cos_t
        va = sigma_along ** 2 + gps_var     # along the look direction (= yaw)
        vc = sigma_cross ** 2 + gps_var     # cross
        phi = pose.yaw
        cp, sp = math.cos(phi), math.sin(phi)
        sxx = va * cp * cp + vc * sp * sp
        syy = va * sp * sp + vc * cp * cp
        sxy = (va - vc) * sp * cp
        return Fix(wx, wy, sxx, syy, sxy, det.conf)
