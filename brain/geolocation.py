"""Geolocation layer (Phase 2).

Turns a detection into a world Fix carrying a full 2x2 positional
covariance. A nadir camera gives a roughly isotropic error; a tilted or
forward-looking camera stretches the error along the look direction, so the
covariance is genuinely 2x2, not a single number. `brain/camera.py` builds
the geometric version from real pixels; `locate()` here is the sim path,
where the mock detector already reports a world position and we only need to
attach a plausible covariance.

Fix covariance is [[sxx, sxy], [sxy, syy]] in m^2. Downstream fusion in the
registry consumes exactly this.
"""

from dataclasses import dataclass, field

import config


@dataclass
class Fix:
    x: float
    y: float
    sxx: float          # var x  (m^2)
    syy: float          # var y  (m^2)
    sxy: float = 0.0    # covariance xy
    confidence: float = 1.0
    # provenance (optional): who saw it, when, and the evidence to show a judge
    drone_id: str = None
    t: float = None             # exposure time (s, mission clock)
    evidence: str = None        # e.g. "D1/frame812@rakshak_person@1a2b3c4d"
    decoy: bool = field(default=False, repr=False)   # sim only: ground truth says not a person

    @property
    def trace(self):
        return self.sxx + self.syy

    @property
    def sigma(self):
        """Rough positional 1-sigma, m (mean of the two axes)."""
        return ((self.sxx + self.syy) / 2.0) ** 0.5


def locate(det, drone, world) -> Fix:
    """Sim path: mock detection (already in world coords) -> Fix + covariance.

    Sigma grows with weather; at nominal altitude the error is isotropic.
    """
    sigma = 2.0 + world.wind * 7.0
    var = sigma * sigma
    return Fix(det.x, det.y, var, var, 0.0, getattr(det, "confidence", 1.0),
               drone_id=drone.id, t=round(world.t, 2),
               evidence=f"{drone.id}/t{world.t:.1f}",
               decoy=getattr(det, "decoy", False))
