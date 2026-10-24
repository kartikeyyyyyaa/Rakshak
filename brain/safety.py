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

    # geofence: outside the arena margin -> come home
    m = config.GEOFENCE_MARGIN
    outside = (drone.x < m or drone.x > config.WORLD_W - m or
               drone.y < m or drone.y > config.WORLD_H - m)
    if outside and drone.state != "RTH":
        _free(drone)
        drone.state = "RTH"
        drone.failsafe = "GEOFENCE: back inside boundary"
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
