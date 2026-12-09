"""Store-and-forward resync after a comms partition.

While two groups of drones cannot hear each other, each keeps flying and
keeps its own record: who was seen where, who claimed whom, which kits went
down, which cells were searched. When the link comes back, replaying every
missed radio message would flood a 57.6 kbit/s mesh and re-apply stale
orders. Instead each node keeps a small *ledger* of the mission state and the
two sides exchange a digest, then only the entries the other side is missing
or has older (anti-entropy, as in Dynamo / CRDT gossip).

Merge rules are chosen so that the result is the same whichever side merges
first and however often a delta is re-sent (commutative, idempotent):

  coverage    set union of swept cells
  survivors   per track id: the higher version wins; ties -> lower position sigma
  delivered   sticky: once any side saw the kit land, the survivor stays served
  claims      one claim per survivor: a claim that already RELEASED a kit wins;
              otherwise the earlier award (mission time), then the lower drone id.
              The loser drops the survivor from its queue -- no second kit.
  releases    set union of release nonces (payload audit trail)

Wire: kinds DIGEST (versions only, a few bytes per track) and DELTA (the
entries asked for), both over brain/protocol.py envelopes.
"""

import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class Claim:
    drone: str
    t_award: float
    released: bool = False

    def beats(self, other):
        if self.released != other.released:
            return self.released
        if self.t_award != other.t_award:
            return self.t_award < other.t_award
        return str(self.drone) < str(other.drone)


@dataclass
class Ledger:
    node: str
    tracks: dict = field(default_factory=dict)     # id -> {"v", "x", "y", "sigma", "delivered"}
    claims: dict = field(default_factory=dict)     # track id -> Claim
    cells: set = field(default_factory=set)        # swept coverage cells
    releases: set = field(default_factory=set)     # release nonces

    # --- local updates (what this drone did / saw) ----------------------
    def see(self, tid, x, y, sigma):
        e = self.tracks.get(tid)
        v = (e["v"] + 1) if e else 1
        self.tracks[tid] = dict(v=v, x=x, y=y, sigma=sigma, delivered=bool(e and e["delivered"]))

    def claim(self, tid, drone, t):
        c = Claim(drone, t)
        cur = self.claims.get(tid)
        if cur is None or c.beats(cur):
            self.claims[tid] = c
            return True
        return False

    def release(self, tid, drone, nonce):
        self.releases.add(nonce)
        c = self.claims.get(tid)
        if c is None or c.drone == drone:
            self.claims[tid] = Claim(drone, c.t_award if c else 0.0, released=True)

    def delivered(self, tid):
        e = self.tracks.setdefault(tid, dict(v=0, x=0.0, y=0.0, sigma=99.0, delivered=False))
        e["delivered"] = True
        e["v"] += 1

    def sweep(self, cells):
        self.cells.update(cells)

    # --- anti-entropy ----------------------------------------------------
    def digest(self):
        """Small summary: per-track version + claim + a hash of cells/releases."""
        return dict(
            node=self.node,
            tracks={k: [e["v"], 1 if e["delivered"] else 0] for k, e in self.tracks.items()},
            claims={k: [c.drone, round(c.t_award, 2), 1 if c.released else 0] for k, c in self.claims.items()},
            cells=_h(sorted(self.cells)), n_cells=len(self.cells),
            releases=_h(sorted(self.releases)))

    def delta_for(self, peer_digest):
        """Entries the peer is missing or has older than ours."""
        out = dict(tracks={}, claims={}, cells=None, releases=None)
        pt = peer_digest["tracks"]
        for k, e in self.tracks.items():
            if k not in pt or e["v"] > pt[k][0] or (e["delivered"] and not pt[k][1]):
                out["tracks"][k] = dict(e)
        pc = peer_digest["claims"]
        for k, c in self.claims.items():
            mine = [c.drone, round(c.t_award, 2), 1 if c.released else 0]
            if pc.get(k) != mine:
                out["claims"][k] = mine
        if peer_digest["cells"] != _h(sorted(self.cells)):
            out["cells"] = sorted(self.cells)
        if peer_digest["releases"] != _h(sorted(self.releases)):
            out["releases"] = sorted(self.releases)
        return out

    def merge(self, delta):
        """Apply a peer's delta. Returns survivors whose claim this node LOST
        (the caller removes them from its drones' queues)."""
        lost = []
        for k, e in delta.get("tracks", {}).items():
            mine = self.tracks.get(k)
            delivered = e["delivered"] or bool(mine and mine["delivered"])
            if mine is None or e["v"] > mine["v"] or (e["v"] == mine["v"] and e["sigma"] < mine["sigma"]):
                self.tracks[k] = dict(e, delivered=delivered)
            else:
                mine["delivered"] = delivered
        for k, (drone, t, rel) in delta.get("claims", {}).items():
            theirs = Claim(drone, t, bool(rel))
            mine = self.claims.get(k)
            if mine is None or theirs.beats(mine):
                if mine is not None and mine.drone != theirs.drone:
                    lost.append((k, mine.drone))
                self.claims[k] = theirs
        if delta.get("cells"):
            self.cells.update(map(_cell, delta["cells"]))
        if delta.get("releases"):
            self.releases.update(delta["releases"])
        return lost

    def to_json(self):
        return json.dumps(self.digest(), separators=(",", ":"))


def resync(a, b):
    """Full two-way exchange between ledgers `a` and `b` (DIGEST, DELTA, DELTA).
    Returns (claims a lost, claims b lost)."""
    da, db = a.digest(), b.digest()
    lost_a = a.merge(b.delta_for(da))
    lost_b = b.merge(a.delta_for(db))
    return lost_a, lost_b


def _cell(c):
    return tuple(c) if isinstance(c, list) else c


def _h(items):
    return hashlib.sha1(json.dumps(items, default=list).encode()).hexdigest()[:12]
