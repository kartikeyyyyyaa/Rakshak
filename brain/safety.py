"""Safety supervisor -- deterministic, no learning, and it wins (Phase 4).

Runs below the executor every step. It enforces the two per-drone failsafes
that keep a mission physically safe:

  * BATTERY  -> return-to-home before the drone can't make it back
  * GEOFENCE -> return-to-home if it strays outside the arena margin
  * (dead battery) -> the drone is lost, freed from its tasks

The mission-level failsafes (link loss, separation, mission clock) and the
operator commands (abort, recall) live in failsafes.py. Together they are the
six required failsafes. Because authority only flows down, a learned policy
added later can never overrule this layer.
"""

import config
from mission import geometry as geo


def _boundary():
    from brain.coverage import boundary
    return boundary()


def outside_fence(x, y, margin=None):
    """True if (x, y) is outside the mission polygon shrunk by `margin`."""
    m = config.GEOFENCE_MARGIN if margin is None else margin
    if not config.BOUNDARY:
        return (x < m or x > config.WORLD_W - m or y < m or y > config.WORLD_H - m)
    return not geo.inside_with_margin(_boundary(), x, y, m)


def approve_target(drone, world, x, y):
    """Veto gate between intent and flight: may the drone be sent to (x, y)?

    Rejects targets outside the planned geofence margin and targets the drone
    cannot reach AND still get home from with the battery reserve. Returns
    (ok, reason). The executor's requests pass through this; the flight
    controller's own fence and battery failsafes remain underneath."""
    if outside_fence(x, y, margin=config.GEOFENCE_MARGIN):
        return False, "target outside geofence"
    from sim.world import dist
    leg = dist(drone.x, drone.y, x, y) + dist(x, y, config.HOME[0], config.HOME[1])
    need = (leg / config.SPEED) * world.drain_rate() + config.RESERVE
    if world.drain_rate() and drone.battery < need:
        return False, "not enough battery for target + return"
    return True, ""


def supervise(drone, world):
    """Return True if the drone is still operable; force RTH / DEAD as needed."""
    if drone.state in ("DEAD", "LANDED"):
        return drone.state != "DEAD"

    if drone.battery <= 0:
        drone.battery = 0.0
        drone.state = "DEAD"
        drone.act = "Battery depleted -- down"
        _free(drone)
        world._log("loss", f"{drone.id} lost: battery depleted")
        return False

    # geofence: outside the boundary margin -> come home (and log the breach:
    # each one costs 20 points, so the planner keeps routes well inside)
    outside = outside_fence(drone.x, drone.y)
    if outside and drone.state != "RTH":
        _free(drone)
        drone.state = "RTH"
        drone.failsafe = "GEOFENCE: back inside boundary"
        if hasattr(world, "geofence_breaches"):
            world.geofence_breaches.append((round(world.t, 1), drone.id))
        world._log("safety", f"{drone.id} geofence breach -> return-to-home")
        return True

    # battery reserve: can we still get home?
    if drone.state != "RTH" and drone.battery < world.battery_to_home(drone) + config.RESERVE:
        _free(drone)
        drone.state = "RTH"
        drone.failsafe = "LOW BATTERY: returning"
        world._log("safety", f"{drone.id} low battery -> auto return-to-home")
    return True


def _free(drone):
    """Drop this drone's tasks; the swarm reconciles the registry next step."""
    drone.queue = []
    drone.assigned = None
