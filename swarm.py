"""The swarm loop -- wires every brain layer to the world and steps it.

Order each tick mirrors the architecture: information rises, then authority
falls, and everything the drones must agree on goes over the mesh.
    0. mesh: heartbeats, and peers noticing a silent (lost) drone
    1. perception + geolocation + registry      (information) -> SIGHT/CONFIRM/MERGE
    2. task auction                              (decision)    -> BID/AWARD
    3. mission failsafes (link/separation/clock) (safety)      -> LINK/CMD
    4. per-drone safety supervisor, then executor (action)     -> FS/DROP
    5. reconcile tasks, re-plan after a loss                   -> PLAN
    6. periodic track + coverage syncs                         -> SYNC/COV
"""

import config
from sim.world import dist
from brain.perception import MockDetector
from brain.geolocation import locate
from brain.registry import SurvivorRegistry
from brain.coverage import CoverageLedger
from brain.failsafes import FailsafeMonitor
from brain.policy import RuleBasedPolicy
from brain.mesh import MeshBus
from brain.payload import PayloadManager
from brain.traffic import TrafficManager
from brain import traffic as traffic_mod
from brain import allocator, executor, safety, scoring


class Swarm:
    def __init__(self, world, kill_events=None, policy=None, perceive=None):
        """`perceive(world, drone) -> [Fix]` replaces the sim's mock detector
        when flying real hardware (camera + RealPerception), or the fake flight
        controller's synthetic sensor. None = sim mock detector."""
        self.world = world
        self.registry = SurvivorRegistry()
        self.coverage = CoverageLedger()
        self.detector = MockDetector()
        self.perceive = perceive
        self.monitor = FailsafeMonitor()
        self.policy = policy or RuleBasedPolicy()
        self.mesh = MeshBus(world)
        self.payload = PayloadManager([d.id for d in world.drones])
        for d in world.drones:                       # scenarios may load different counts
            self.payload.bays[d.id].kits = d.kits
        self._kits0 = {d.id: d.kits for d in world.drones}
        self.traffic = TrafficManager(world.drones)
        self.kill_events = list(kill_events or [])
        self._alloc_t = 0.0
        self._link_latched = False
        self._recall_seen = False
        self._abort_seen = False
        self.ended = False
        self.outcome = None
        self._replan("PLAN", "mission start")
        world._log("start",
                   f"Mission armed: {len(world.survivors)} possible survivors, "
                   f"{len(world.drones)} drones")

    def _replan(self, kind, why):
        known = self.mesh.alive_known()
        self.coverage.partition(known)
        r = self.world.detect_radius()
        for d in known:
            if d.state != "DEAD" and getattr(d, "role", "both") != "deliver":
                self.coverage.plan_route(d, r)
        bands = " ".join(f"{d.id}[{d.band[0]*100:.0f}-{d.band[1]*100:.0f}%]" for d in known)
        if self.mesh.leader:
            self.mesh.send(self.mesh.leader, "ALL", kind, f"{why}: {bands}")

    # --- operator commands (the two red buttons) --------------------
    def abort(self):
        via = "" if self.world.comms else " (via RC link)"
        self.mesh.send("GCS", "ALL", "CMD", f"ABORT -- land now{via}")
        self._abort_seen = True
        self.monitor.abort(self.world)

    def recall(self):
        via = "" if self.world.comms else " (via RC link)"
        self.mesh.send("GCS", "ALL", "CMD", f"RECALL -- return to pad{via}")
        self._recall_seen = True
        self.monitor.recall(self.world)

    # --- one simulation step ----------------------------------------
    def step(self, dt):
        w, mesh, reg = self.world, self.mesh, self.registry
        w.t += dt

        for (t_kill, did) in list(self.kill_events):
            if w.t >= t_kill:
                self._kill(did)
                self.kill_events.remove((t_kill, did))

        # 0. heartbeats; peers notice silent drones
        newly_lost = mesh.tick()

        # 1. information rises: every flying drone perceives and shares
        for d in w.drones:
            if not d.flying:
                continue
            if self.perceive is not None:
                fixes = self.perceive(w, d)
            else:
                fixes = [locate(det, d, w) for det in self.detector.observe(w, d)]
            if not fixes:
                continue
            before = {t.id: t.confirmed for t in reg.tracks}
            merges = reg.update(fixes)
            mesh.fixes_since[d.id] += len(fixes)
            for t in reg.tracks:
                if t.id not in before:
                    mesh.send(d.id, "ALL", "SIGHT",
                              f"new contact {t.id} ({t.x:.0f},{t.y:.0f}) ±{t.sigma:.1f} m")
                elif not before[t.id] and t.confirmed:
                    mesh.send(d.id, "ALL", "CONFIRM",
                              f"{t.id} confirmed, {t.hits} sightings ±{t.sigma:.1f} m")
            for gone, keep in merges:
                self._remap(gone, keep)
                mesh.send(d.id, "ALL", "MERGE", f"{gone} is {keep} (same person)")

        # 2. decision: auction over the mesh
        self._alloc_t += dt
        if self._alloc_t >= 0.4:
            self._alloc_t = 0.0
            allocator.expire_leases(reg, w.drones, w, mesh=mesh)
            allocator.allocate(reg, w.drones, w, mesh=mesh, payload=self.payload,
                               coverage=self.coverage)

        # 3. mission-level failsafes
        self.monitor.step(w)
        if self.monitor.link_latched != self._link_latched:
            self._link_latched = self.monitor.link_latched
            if mesh.leader:
                mesh.send(mesh.leader, "ALL", "LINK",
                          "GCS link lost -- continuing on mesh" if self._link_latched
                          else "GCS link restored")
        if self.monitor.recalled and not self._recall_seen:
            self._recall_seen = True
            if mesh.leader:
                mesh.send(mesh.leader, "ALL", "CMD", "RECALL -- mission clock limit")

        # 4. traffic (CPA conflicts, right of way, pad slots), per-drone
        #    safety, then executor
        orders = self.traffic.step(w, lost=mesh.lost)
        self.payload.sync_reservations(w.drones)
        for d in w.drones:
            st0, kits0 = d.state, d.kits
            head = d.queue[0] if d.queue else None
            x0, y0 = d.x, d.y
            if safety.supervise(d, w):
                order = orders.get(d.id)
                executor.step(d, w, reg, self.coverage, dt, self.policy,
                              payload=self.payload, hold=order is not None)
                if order and order[0] == "SIDESTEP" and d.state in ("SWEEP", "DELIVER", "RTH"):
                    w.move_toward(d, order[1][0], order[1][1], dt)
                    d.act = "Side-stepping traffic"
            # velocity actually flown this tick (shared in heartbeats; feeds CPA)
            d.vx, d.vy = (d.x - x0) / dt, (d.y - y0) / dt
            if d.state == "RTH" and st0 not in ("RTH", "LANDED", "DEAD"):
                if d.failsafe:
                    mesh.send(d.id, "ALL", "FS", f"{d.failsafe} ({d.battery:.0f}%)")
                else:
                    mesh.send(d.id, "ALL", "RTB", f"search done, returning ({d.battery:.0f}%)")
            if d.kits < kits0:
                mesh.send(d.id, "ALL", "DROP",
                          f"kit released for {head or '?'}, {d.kits} left")

        traffic_mod.update_low(w.drones, w.t)      # who has climbed back to cruise height

        # 5. reconcile tasks; re-plan when peers declare a drone lost
        self._reconcile()
        if newly_lost:
            self._replan("PLAN", "re-plan after losing " + ",".join(newly_lost))
            w._log("loss", f"peers declared {','.join(newly_lost)} lost -- bands re-split")

        # 6. periodic syncs
        mesh.periodic(self.coverage, reg)

        self._check_end()

    # --- helpers -----------------------------------------------------
    def _kill(self, did):
        """The drone goes down. Nobody is told: its peers find out from the
        silence on the mesh (see MeshBus.tick)."""
        for d in self.world.drones:
            if d.id == did and d.state not in ("DEAD", "LANDED"):
                d.state = "DEAD"
                d.act = "Disabled"
                self.world._log("loss", f"{d.id} disabled")

    def _remap(self, gone, keep):
        """A merged-away track id -> the surviving id, in every queue."""
        self.world._log("fusion", f"{gone} merged into {keep} (same person)")
        for d in self.world.drones:
            if gone in d.queue:
                q = [keep if tid == gone else tid for tid in d.queue]
                d.queue = list(dict.fromkeys(q))          # de-duplicate, keep order

    def _reconcile(self):
        lost = self.mesh.lost
        # tracks whose drone can no longer deliver them go back to the auction
        for t in self.registry.tracks:
            if t.assigned is None:
                continue
            d = next((x for x in self.world.drones if x.id == t.assigned), None)
            if (d is None or d.id in lost or d.state == "LANDED"
                    or t.id not in d.queue):
                t.assigned = None
                t.lease_until = None
                if t.status == "LEASED":
                    t.status = "CONFIRMED"
        # queues only hold live, undelivered tracks actually assigned to that drone
        for d in self.world.drones:
            if d.id in lost:
                d.queue = []
                continue
            keep = []
            for tid in d.queue:
                t = self.registry.get(tid)
                if t and not t.delivered and t.assigned == d.id:
                    keep.append(tid)
            d.queue = keep

    def _check_end(self):
        if self.ended:
            return
        if not getattr(self.world, "truth_known", True):
            # real flights: no ground truth -- the mission is over once every
            # drone is down (search done or failsafe) and nothing is pending
            if self.world.t > 1.0 and all(d.state in ("LANDED", "DEAD")
                                          for d in self.world.drones):
                self.ended, self.outcome = True, "complete"
                self.world._log("done", f"All drones down at {self.world.t:.0f}s, "
                                        f"{self.delivered()} kits delivered")
            return
        # v2: the swarm cannot know it has found everyone, so a mission ends
        # the way a real one does -- every drone is down (search finished and
        # tasks resolved, or failsafe). Ground truth only grades the result.
        if self.world.t > 1.0 and all(d.state in ("LANDED", "DEAD")
                                      for d in self.world.drones):
            ok = not [s for s in self.world.survivors if not s.served]
            self.ended, self.outcome = True, ("success" if ok else "partial")
            self.world._log("done", f"All drones down at {self.world.t:.0f}s: "
                            f"{self.rescued()}/{len(self.world.survivors)} reached with a kit")
            return
        if self.world.t >= config.MAX_TIME:
            self.ended = True
            self.outcome = self.outcome or "timeout"

    # --- metrics -----------------------------------------------------
    def rescued(self):
        return sum(1 for s in self.world.survivors if s.served)

    def delivered(self):
        """Kits the brain believes it delivered (no ground truth needed)."""
        return sum(1 for t in self.registry.tracks if t.delivered)

    def found(self):
        n = 0
        for s in self.world.survivors:
            if s.served or any(t.confirmed and dist(t.x, t.y, s.x, s.y) < 25.0
                               for t in self.registry.tracks):
                n += 1
        return n

    def alive(self):
        return sum(1 for d in self.world.drones if d.state != "DEAD")

    def score(self, **kw):
        return scoring.score(self.world, self.registry, **kw)

    def metrics(self):
        total = len(self.world.survivors)
        kits_used = self.payload.released
        sc = self.score() if getattr(self.world, "truth_known", True) else None
        errs = [e for (_, _, e, _) in self.world.kit_drops if e is not None]
        return {
            "time": round(self.world.t, 1),
            "found": self.found(),
            "rescued": self.rescued(),
            "total": total,
            "coverage": round(self.coverage.fraction() * 100),
            "drones_alive": self.alive(),
            "drones_total": len(self.world.drones),
            "kits_used": kits_used,
            "delivered": self.delivered(),
            "double_deliveries": max(0, kits_used - self.rescued()),
            "mesh_msgs": len(self.mesh.log),
            "mesh_bytes": sum(m[5] for m in self.mesh.log),
            "outcome": self.outcome or "running",
            # v2
            "score": sc["total"] if sc else None,
            "score_detail": sc,
            "deliveries": self.payload.counts(),
            "kit_error_mean": round(sum(errs) / len(errs), 2) if errs else None,
            "rejected": sum(1 for t in self.registry.tracks if t.rejected),
            "traffic": self.traffic.summary(),
            "geofence_breaches": len(getattr(self.world, "geofence_breaches", [])),
        }
