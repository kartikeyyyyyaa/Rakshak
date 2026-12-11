"""How high should the drone be when it lets the kit go?

RELEASE_ALT (4 m) is the most accurate height, but it costs time: the drone
has to come down from the 15 m confirm height and climb back. And sometimes
it cannot get down there at all (a tree or a roof under it, a descent the
autopilot will not finish). So instead of one fixed height, the brain picks
the height that is worth the most:

    value(h) = expected kit points at h  -  DROP_TIME_VALUE x seconds spent below 15 m

Expected kit points use the NIDAR rings (20 / 14 / 8 points within 1 / 2 / 3 m)
and the drop physics in brain/drop_model.py. The release point is already
moved upwind by the predicted drift, so what costs accuracy is what we do
NOT know about the drift, and that grows with height and wind:

  * wind estimate error (EKF WIND message; WIND_EST_SIGMA, or
    WIND_UNKNOWN_SIGMA when no wind has been reported),
  * kit drag uncertainty until drop tests fit it (KIT_CD_SIGMA),
  * gusts (GUST_FRAC of the drift),
  * plus the hover hold error (RELEASE_JITTER) and the confirm fix error
    (CONFIRM_SIGMA), which do not depend on height.

In calm air a 200 g kit from 15 m lands nearly as well as from 4 m, so the
drone saves the descent and the climb. In wind the drift error grows fast
and the brain goes down to 4 m. Heights are metres above the surface under
the survivor (water or ground), never below RELEASE_ALT.
"""

import math
import random
from dataclasses import dataclass

import config
from brain import drop_model

# fixed standard-normal pairs: the same inputs always give the same height
_RNG = random.Random(7)
_Z = [(_RNG.gauss(0, 1), _RNG.gauss(0, 1)) for _ in range(1500)]


@dataclass
class Choice:
    height: float            # m above the surface under the survivor
    points: float            # expected kit points at that height
    points_floor: float      # expected kit points at the lowest allowed height
    seconds_saved: float     # vs releasing at the lowest allowed height
    sigma_along: float       # m, 1-sigma landing error along the wind
    sigma_cross: float       # m, across the wind
    wind_ms: float
    reason: str = ""


def _fall(h, wind, cd=None):
    kw = {} if cd is None else {"cd": cd}
    return drop_model.fall(h, wind=wind, dt=0.01, **kw)


def landing_sigma(h, wind=(0.0, 0.0), wind_sigma=None):
    """1-sigma landing error (along wind, across wind) in metres after the
    release point has been corrected for the predicted drift."""
    ws = config.WIND_EST_SIGMA if wind_sigma is None else wind_sigma
    w = math.hypot(*wind)
    ux, uy = (wind[0] / w, wind[1] / w) if w > 1e-6 else (1.0, 0.0)
    base = (w * ux, w * uy)
    dx, dy, _ = _fall(h, base)
    d0 = math.hypot(dx, dy)
    dw = math.hypot(*_fall(h, ((w + ws) * ux, (w + ws) * uy))[:2]) - d0
    dc = d0 - math.hypot(*_fall(h, base, cd=config.KIT_DRAG_CD * (1 + config.KIT_CD_SIGMA))[:2])
    cx, cy, _ = _fall(h, (base[0] - ws * uy, base[1] + ws * ux))   # wind error across
    cross_drift = abs((cx - dx) * -uy + (cy - dy) * ux)
    fixed = config.RELEASE_JITTER ** 2 + config.CONFIRM_SIGMA ** 2
    along = math.sqrt(fixed + dw ** 2 + dc ** 2 + (config.GUST_FRAC * d0) ** 2)
    across = math.sqrt(fixed + cross_drift ** 2)
    return along, across


def expected_points(h, wind=(0.0, 0.0), wind_sigma=None):
    a, c = landing_sigma(h, wind, wind_sigma)
    tot = 0
    for z1, z2 in _Z:
        tot += drop_model.score_for_error(math.hypot(a * z1, c * z2))
    return tot / len(_Z)


def _rates():
    """Descent and climb rates (m/s) from the measured leg times, or typical
    values when the simulator runs without vertical leg times."""
    span = config.CONFIRM_ALT - config.RELEASE_ALT
    down = span / config.DESCEND_TO_RELEASE_S if config.DESCEND_TO_RELEASE_S > 0 else 1.6
    up_span = config.SCOUT_ALT - config.RELEASE_ALT
    up = up_span / config.CLIMB_AFTER_DROP_S if config.CLIMB_AFTER_DROP_S > 0 else 2.5
    return max(0.3, down), max(0.3, up)


def seconds_below_confirm(h):
    """Extra seconds a release at `h` costs vs releasing at the confirm height:
    the descent to h and the climb back to the confirm height."""
    down, up = _rates()
    dh = max(0.0, config.CONFIRM_ALT - h)
    return dh / down + dh / up


def choose(wind=(0.0, 0.0), wind_sigma=None, floor=None, ceiling=None,
           time_value=None):
    """Best release height between `floor` (default RELEASE_ALT) and `ceiling`
    (default CONFIRM_ALT), both metres above the surface."""
    floor = config.RELEASE_ALT if floor is None else max(config.RELEASE_ALT, floor)
    ceiling = config.CONFIRM_ALT if ceiling is None else ceiling
    lam = config.DROP_TIME_VALUE if time_value is None else time_value
    w = math.hypot(*wind)
    if not config.RELEASE_ADAPTIVE or ceiling <= floor:
        h = floor
        a, c = landing_sigma(h, wind, wind_sigma)
        p = expected_points(h, wind, wind_sigma)
        why = "fixed height" if not config.RELEASE_ADAPTIVE else "lowest safe height"
        return Choice(h, round(p, 2), round(p, 2), 0.0, round(a, 2), round(c, 2), round(w, 2), why)
    step = config.RELEASE_STEP
    n = int(round((ceiling - floor) / step))
    hs = [round(floor + i * step, 2) for i in range(n + 1)]
    if hs[-1] < ceiling - 1e-6:
        hs.append(ceiling)
    best = None
    p_floor = None
    for h in hs:
        p = expected_points(h, wind, wind_sigma)
        if p_floor is None:
            p_floor = p
        v = p - lam * seconds_below_confirm(h)
        if best is None or v >= best[0] - 1e-9:      # ties go to the higher, faster height
            best = (v, h, p)
    _, h, p = best
    a, c = landing_sigma(h, wind, wind_sigma)
    saved = seconds_below_confirm(floor) - seconds_below_confirm(h)
    why = (f"{p:.1f} of 20 pts expected (vs {p_floor:.1f} at {floor:.0f} m), "
           f"{saved:.0f} s saved, wind {w:.1f} m/s")
    return Choice(h, round(p, 2), round(p_floor, 2), round(saved, 1), round(a, 2), round(c, 2),
                  round(w, 2), why)
