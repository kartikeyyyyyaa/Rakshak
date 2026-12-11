"""Payload inventory and closed-loop delivery records.

A servo moving is not a delivery. This module keeps the books the
competition (and the safety case) needs:

  * inventory -- kits loaded per drone, kits reserved by accepted tasks,
    bay health. The allocator asks `can_accept()` so a drone holding 2 kits
    is never handed 3 survivors (the "mathematically right, physically
    impossible" assignment).
  * release events -- every release gets a unique nonce (drone, sequence).
    A retried radio message carrying the same nonce cannot fire a second kit.
  * outcomes -- each release ends as DELIVERED (kit seen on the ground near
    the survivor), UNVERIFIED (released, landing not observed) or FAILED
    (bay jammed / kit landed far away). UNVERIFIED never triggers an
    automatic second kit: the first one may well be there.

Pure bookkeeping, no flight authority.
"""

from dataclasses import dataclass, field

import config

DELIVERED, UNVERIFIED, FAILED = "DELIVERED", "UNVERIFIED", "FAILED"


@dataclass
class ReleaseEvent:
    nonce: str                 # "D2#3" -- unique per drone and release
    drone: str
    track: str
    t: float
    target: tuple              # (x, y) the kit was aimed at (fused survivor fix)
    release_at: tuple          # (x, y) where the drone actually released
    predicted: tuple           # (x, y) predicted impact
    observed: tuple = None     # (x, y) impact seen by the camera, if seen
    outcome: str = None
    error_est: float = None    # m, observed impact vs target (what we can know)
    error_true: float = None   # m, sim only: impact vs the real person
    reason: str = ""
    release_h: float = None    # m above the surface the kit was released from


@dataclass
class Bay:
    kits: int
    reserved: int = 0
    healthy: bool = True
    seq: int = 0
    jams: int = 0


class PayloadManager:
    def __init__(self, drone_ids, kits_each=config.KITS_EACH):
        self.bays = {d: Bay(kits=kits_each) for d in drone_ids}
        self.events = []
        self.released = 0          # kits that actually left a bay
        self._nonces = set()

    # --- inventory ---------------------------------------------------
    def free_kits(self, drone_id):
        b = self.bays.get(drone_id)
        if b is None or not b.healthy:
            return 0
        return max(0, b.kits - b.reserved)

    def can_accept(self, drone_id, n=1):
        return self.free_kits(drone_id) >= n

    def reserve(self, drone_id):
        b = self.bays[drone_id]
        if not self.can_accept(drone_id):
            return False
        b.reserved += 1
        return True

    def unreserve(self, drone_id):
        b = self.bays.get(drone_id)
        if b and b.reserved > 0:
            b.reserved -= 1

    def sync_reservations(self, drones):
        """Reservations = queued tasks. Called each tick so a queue change
        anywhere (merge, reassignment, failsafe) can never leak a kit."""
        for d in drones:
            b = self.bays.get(d.id)
            if b:
                b.reserved = min(b.kits, len(d.queue))

    def mark_unhealthy(self, drone_id, why="jam"):
        b = self.bays[drone_id]
        b.healthy = False
        b.jams += 1

    # --- releases ----------------------------------------------------
    def new_nonce(self, drone_id):
        b = self.bays[drone_id]
        b.seq += 1
        return f"{drone_id}#{b.seq}"

    def record_release(self, ev: ReleaseEvent, kit_left_bay=True):
        """Book a release. Returns False if this nonce was already used
        (duplicate command): the caller must NOT actuate again."""
        if ev.nonce in self._nonces:
            return False
        self._nonces.add(ev.nonce)
        b = self.bays[ev.drone]
        if kit_left_bay:
            self.released += 1
            b.kits = max(0, b.kits - 1)
            b.reserved = max(0, b.reserved - 1)
        self.events.append(ev)
        return True

    def release_failed(self, ev: ReleaseEvent):
        """Mechanism feedback said the kit never left: undo the booking."""
        b = self.bays[ev.drone]
        self.released = max(0, self.released - 1)
        b.kits += 1

    def classify(self, ev: ReleaseEvent, kit_left_bay, observed):
        """Closed-loop outcome from mechanism feedback + camera observation."""
        if not kit_left_bay:
            ev.outcome, ev.reason = FAILED, "bay did not release (mechanism feedback)"
            return ev.outcome
        if observed is None:
            ev.outcome, ev.reason = UNVERIFIED, "landing not observed"
            return ev.outcome
        ev.observed = observed
        ex, ey = observed[0] - ev.target[0], observed[1] - ev.target[1]
        ev.error_est = (ex * ex + ey * ey) ** 0.5
        if ev.error_est <= config.VERIFY_RADIUS:
            ev.outcome, ev.reason = DELIVERED, f"kit seen {ev.error_est:.1f} m from target"
        else:
            ev.outcome, ev.reason = FAILED, f"kit seen {ev.error_est:.1f} m from target"
        return ev.outcome

    # --- summaries ---------------------------------------------------
    def counts(self):
        c = {DELIVERED: 0, UNVERIFIED: 0, FAILED: 0}
        for e in self.events:
            if e.outcome in c:
                c[e.outcome] += 1
        return c

    def inventory(self):
        return {d: dict(kits=b.kits, reserved=b.reserved, healthy=b.healthy)
                for d, b in self.bays.items()}
