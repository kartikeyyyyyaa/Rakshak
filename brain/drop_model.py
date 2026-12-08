"""Where will the kit land? -- a ballistic drop model with drag and wind.

Kit delivery is scored on distance from the survivor (NIDAR 2.0 rulebook:
20 points within 1 m, 14 within 2 m, 8 within 3 m). A 200 g box released
from a hovering drone does not land straight below it: it keeps the drone's
horizontal velocity, and the wind pushes it sideways the whole way down.
So we predict the impact point and move the release point UPWIND by the
predicted drift.

Model (per axis, integrated numerically, quadratic drag):

    m dv/dt = m g_vec - 1/2 rho Cd A |v_rel| v_rel,   v_rel = v - wind

Defaults describe the NIDAR kit (200 g, 20 x 10 x 5 cm) falling flat side
down (the worst case for drift). Cd and the orientation are ESTIMATES: run
10+ drop tests with the real kit at RELEASE_ALT in measured wind, fit
`KIT_DRAG_CD`, and record the residual spread as `RELEASE_JITTER`.
"""

import math

import config

G = 9.81


def fall(height, vx=0.0, vy=0.0, wind=(0.0, 0.0), mass=config.KIT_MASS_KG,
         cd=config.KIT_DRAG_CD, area=config.KIT_AREA_M2, rho=config.AIR_RHO,
         dt=0.005):
    """Simulate the drop. Returns (dx, dy, t_fall): horizontal displacement
    of the impact point from the release point (m) and the fall time (s).

    `vx, vy` is the drone's ground velocity at release; `wind` is the wind
    velocity over the ground (m/s), both in the arena frame.
    """
    k = 0.5 * rho * cd * area / mass
    x = y = 0.0
    z = float(height)              # height above ground
    vz = 0.0                       # downward positive
    t = 0.0
    while z > 0.0 and t < 30.0:
        rx, ry, rz = vx - wind[0], vy - wind[1], vz
        vrel = math.sqrt(rx * rx + ry * ry + rz * rz)
        ax = -k * vrel * rx
        ay = -k * vrel * ry
        az = G - k * vrel * rz
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        x += vx * dt
        y += vy * dt
        z -= vz * dt
        t += dt
    return x, y, t


def release_point(target_x, target_y, height, wind=(0.0, 0.0), vx=0.0, vy=0.0, iters=3):
    """Where to release (hovering, or at velocity vx, vy) so the kit lands on
    the target. Fixed-point iteration: shift the release point against the
    predicted drift (drift barely depends on the release position)."""
    dx, dy, _ = fall(height, vx, vy, wind)
    rx, ry = target_x - dx, target_y - dy
    for _ in range(iters - 1):
        dx2, dy2, _ = fall(height, vx, vy, wind)
        rx, ry = target_x - dx2, target_y - dy2
    return rx, ry


def impact_point(release_x, release_y, height, wind=(0.0, 0.0), vx=0.0, vy=0.0):
    dx, dy, _ = fall(height, vx, vy, wind)
    return release_x + dx, release_y + dy


def terminal_velocity(mass=config.KIT_MASS_KG, cd=config.KIT_DRAG_CD,
                      area=config.KIT_AREA_M2, rho=config.AIR_RHO):
    return math.sqrt(2 * mass * G / (rho * cd * area))


def score_for_error(err_m):
    """NIDAR 2.0 kit-delivery points for a landing `err_m` from the survivor."""
    if err_m is None:
        return 0
    if err_m <= 1.0:
        return 20
    if err_m <= 2.0:
        return 14
    if err_m <= 3.0:
        return 8
    return 0
