"""The swarm mesh -- the messages drones exchange to act as one system.

The swarm layer is replicated on every drone, so the drones must keep each
other informed over their own radio mesh; the ground station is just another
node that listens when its link is up. This module is that message layer.
Every coordination step the brain takes goes out as a message, so the
traffic is a faithful record of how the swarm actually decided things:

  HB       heartbeat: state, battery, position            every HB_PERIOD s
  SIGHT    a new contact opened from this drone's camera
  CONFIRM  a contact reached enough sightings to be a survivor
  SYNC     batched track updates (fixes fused since last sync)
  COV      coverage-ledger update (cells this drone swept)
  MERGE    two tracks found to be the same person
  BID      a drone's cost to serve a survivor (auction)
  AWARD    the winning drone claims the survivor
  DROP     kit delivered
  FS       a failsafe fired on this drone
  RTB      search done, returning to base
  LOST     a peer went silent past LOSS_TIMEOUT -> declared lost
  LEADER   leadership moved to the next drone
  PLAN     band assignment (start of mission, and re-plan after a loss)
  CMD      operator command (recall / abort) or mission-clock recall
  LINK     ground link lost / restored

Loss detection is real, not omniscient: a drone that dies simply stops
sending heartbeats, and only when its peers notice the silence does the
swarm re-plan and free its tasks.

Sizes are estimates of a compact binary encoding (CBOR-like), used to show
realistic mesh bandwidth.
"""

import config
from brain.protocol import Node, PRIORITY

SIZE = {"HB": 36, "SIGHT": 30, "CONFIRM": 20, "SYNC": 14, "COV": 18, "MERGE": 18,
        "BID": 20, "AWARD": 22, "DROP": 24, "FS": 26, "LOST": 16, "LEADER": 12,
        "PLAN": 34, "CMD": 14, "LINK": 12, "RTB": 14}
STATE_SHORT = {"SWEEP": "SRCH", "DELIVER": "DLVR", "DROP": "DROP", "RTH": "RTH",
               "LANDED": "LAND", "DEAD": "DEAD"}


class MeshBus:
    def __init__(self, world):
        self.world = world
        self.log = []                      # [t, src, dst, kind, text, bytes, gcs_ok]
        ids = [d.id for d in world.drones]
        self.last_hb = {i: 0.0 for i in ids}
        # stagger heartbeats so the channel isn't hit all at once
        self.next_hb = {i: 0.1 + k * HB_STAGGER for k, i in enumerate(ids)}
        self.next_sync = {i: config.SYNC_PERIOD for i in ids}
        self.next_cov = {i: config.COV_PERIOD + 0.3 * k for k, i in enumerate(ids)}
        self.fixes_since = {i: 0 for i in ids}
        self.lost = set()
        self.leader = min(ids) if ids else None
        # v2: every message gets a real envelope (seq, epoch, priority, ack rule)
        self.nodes = {i: Node(i) for i in ids + ["GCS"]}

    # --- sending ------------------------------------------------------
    def send(self, src, dst, kind, text, size=None):
        node = self.nodes.get(src)
        seq = 0
        if node is not None:
            if kind == "PLAN":
                node.new_epoch()
            seq = node.make(kind, {"text": text}, dst=dst, now=self.world.t).seq
        # [t, src, dst, kind, text, bytes, gcs_ok, seq, priority]
        self.log.append([round(self.world.t, 2), src, dst, kind, text,
                         size or SIZE.get(kind, 16), 1 if self.world.comms else 0,
                         seq, PRIORITY.get(kind, 5)])

    def alive_known(self):
        """Drones this swarm still believes are up (not declared lost)."""
        return [d for d in self.world.drones if d.id not in self.lost]

    # --- per-tick: heartbeats + loss detection -----------------------
    def tick(self):
        """Send due heartbeats; return ids newly declared lost this tick."""
        t = self.world.t
        for d in self.world.drones:
            if d.state == "DEAD":
                continue                              # dead radios are silent
            if t >= self.next_hb[d.id]:
                self.send(d.id, "ALL", "HB",
                          f"{STATE_SHORT[d.state]} {d.battery:.0f}% "
                          f"({d.x:.0f},{d.y:.0f}) k{d.kits}")
                self.last_hb[d.id] = t
                self.next_hb[d.id] += config.HB_PERIOD
        newly = []
        for d in self.world.drones:
            if d.id in self.lost:
                continue
            if t - self.last_hb[d.id] > config.LOSS_TIMEOUT and t > config.LOSS_TIMEOUT:
                self.lost.add(d.id)
                newly.append(d.id)
        for lid in newly:
            peers = [d.id for d in self.alive_known()]
            if not peers:
                continue
            reporter = min(peers)
            self.send(reporter, "ALL", "LOST",
                      f"{lid} silent {t - self.last_hb[lid]:.1f}s -> declared lost")
            if lid == self.leader:
                old, self.leader = self.leader, min(peers)
                self.send(self.leader, "ALL", "LEADER", f"leader {old} -> {self.leader}")
        return newly

    # --- periodic syncs ----------------------------------------------
    def periodic(self, coverage, registry):
        t = self.world.t
        for d in self.world.drones:
            if d.state == "DEAD":
                continue
            if t >= self.next_sync[d.id]:
                n = self.fixes_since[d.id]
                if n:
                    self.send(d.id, "ALL", "SYNC",
                              f"{n} fixes -> {len(registry.tracks)} tracks",
                              size=SIZE["SYNC"] + 6 * min(n, 20))
                    self.fixes_since[d.id] = 0
                self.next_sync[d.id] += config.SYNC_PERIOD
            if t >= self.next_cov[d.id]:
                c = coverage.take_new(d.id)
                if c:
                    self.send(d.id, "ALL", "COV",
                              f"+{c} cells, ledger {coverage.fraction() * 100:.0f}%",
                              size=SIZE["COV"] + 2 * c)
                self.next_cov[d.id] += config.COV_PERIOD


HB_STAGGER = 0.33
