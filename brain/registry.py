"""Survivor registry -- the swarm's single shared belief (Phase 2).

Every drone's fixes flow in here, one camera frame (one batch) at a time.
This is a small multi-target tracker:

  * association -- each fix in a frame is matched to at most one track, and
    each track takes at most one fix per frame (greedy nearest-neighbour on
    Mahalanobis distance with the full 2x2 covariance). Two people seen in the
    same frame therefore always stay two tracks, and are remembered as
    DISTINCT so they are never merged later, even if they stand close.
  * fusion -- a proper 2x2 information-form (Kalman) update: moves the
    estimate AND shrinks its uncertainty, handling the stretched error of a
    tilted camera correctly. A variance floor stops a track claiming
    sub-metre certainty, because GPS/calibration errors are correlated.
  * duplicate merge -- a sighting just outside the gate opens a "ghost" track
    for someone already known; when two tracks turn out to be statistically
    the same person they are merged, so one person never gets two kits.

This is what stops two drones that see the same person from counting them
twice -- the failure the teardown flagged as fatal.
"""

from dataclasses import dataclass, field

import config
from brain.geolocation import Fix


# --- tiny 2x2 linear algebra (pure Python, no numpy) --------------------
def _inv2(a, b, c):
    """Inverse of symmetric [[a,b],[b,c]] -> (ia, ib, ic). Guarded det."""
    det = a * c - b * b
    if abs(det) < 1e-9:
        det = 1e-9 if det >= 0 else -1e-9
    return c / det, -b / det, a / det


def _maha2(dx, dy, a, b, c):
    """[dx,dy] . inv([[a,b],[b,c]]) . [dx,dy]^T."""
    ia, ib, ic = _inv2(a, b, c)
    return dx * (ia * dx + ib * dy) + dy * (ib * dx + ic * dy)


@dataclass
class Track:
    id: str
    x: float
    y: float
    sxx: float
    syy: float
    sxy: float = 0.0
    hits: int = 1
    conf: float = 0.0
    delivered: bool = False
    assigned: str = None      # drone id currently tasked
    # --- v2: provenance, delivery outcome, confirm-stage result -----------
    t_first: float = None     # first sighting (mission clock, s)
    t_last: float = None      # latest sighting
    seen_by: list = field(default_factory=list)    # drone ids that saw it
    evidence: list = field(default_factory=list)   # up to 6 evidence refs
    status: str = "CANDIDATE" # CANDIDATE CONFIRMED LEASED RELEASED DELIVERED UNVERIFIED FAILED REJECTED
    rejected: bool = False    # confirm stage looked from low altitude: nobody there
    decoy_hits: int = 0       # sim only: fixes that ground truth knows were decoys
    attempts: int = 0         # kits released toward this track
    lease_until: float = None # mission time the current lease expires
    lease_block: dict = field(default_factory=dict)   # drone id -> no re-bid before t

    @property
    def sigma(self):
        return ((self.sxx + self.syy) / 2.0) ** 0.5

    @property
    def confirmed(self):
        return self.hits >= config.CONFIRM_HITS and not self.rejected

    @property
    def is_decoy(self):
        """Sim only: most of this track's sightings were of a decoy."""
        return self.decoy_hits * 2 > self.hits

    @property
    def delivery_ready(self):
        """Quality gate: precise enough to fly a kit to (re-observe otherwise)."""
        return self.confirmed and self.sigma <= config.DELIVERY_SIGMA_MAX

    @property
    def needs_revisit(self):
        """Confirmed but still fuzzy -> worth another look before delivery."""
        return (self.confirmed and not self.delivered
                and self.sigma > config.REVISIT_SIGMA)


def _provenance(t, f, count_decoy=False):
    if getattr(f, "drone_id", None) and f.drone_id not in t.seen_by:
        t.seen_by.append(f.drone_id)
    ft = getattr(f, "t", None)
    if ft is not None:
        t.t_first = ft if t.t_first is None else min(t.t_first, ft)
        t.t_last = ft if t.t_last is None else max(t.t_last, ft)
    ev = getattr(f, "evidence", None)
    if ev and len(t.evidence) < 6:
        t.evidence.append(ev)
    if getattr(f, "decoy", False):
        t.decoy_hits += 1


def _d2(t, f):
    return _maha2(t.x - f.x, t.y - f.y, t.sxx + f.sxx, t.sxy + f.sxy, t.syy + f.syy)


class SurvivorRegistry:
    def __init__(self):
        self.tracks = []
        self._n = 0
        self._distinct = set()      # frozenset({id_a, id_b}) seen together in one frame

    def update(self, fixes):
        """Fold one frame's fixes in, then merge duplicate tracks.

        Returns [(removed_id, kept_id), ...] so the swarm can re-point any
        delivery queue that referenced a merged-away track.
        """
        if not fixes:
            return []
        # 1. exclusive association: best pairs first, one-to-one
        pairs = sorted((_d2(t, f), fi, ti)
                       for fi, f in enumerate(fixes)
                       for ti, t in enumerate(self.tracks)
                       if _d2(t, f) < config.GATE)
        used_f, used_t, touched = set(), set(), []
        for _, fi, ti in pairs:
            if fi in used_f or ti in used_t:
                continue
            used_f.add(fi)
            used_t.add(ti)
            self._fuse(self.tracks[ti], fixes[fi])
            touched.append(self.tracks[ti].id)
        # 2. unmatched fixes open new tracks
        for fi, f in enumerate(fixes):
            if fi in used_f:
                continue
            self._n += 1
            t = Track(f"S{self._n}", f.x, f.y, f.sxx, f.syy, f.sxy,
                      hits=1, conf=f.confidence)
            _provenance(t, f)
            self.tracks.append(t)
            touched.append(t.id)
        # 3. everything seen in this frame is a different person from each other
        for i in range(len(touched)):
            for j in range(i + 1, len(touched)):
                self._distinct.add(frozenset((touched[i], touched[j])))
        # 4. collapse ghosts
        return self._merge_duplicates()

    def _merge_duplicates(self):
        """Merge two tracks that are statistically the same person.

        Never merges a pair seen side by side in one frame. When one of the pair
        has already been served, a tighter gate is used, so a different person
        standing close by is not folded into the served one and missed -- in SAR
        a missed person is worse than a wasted kit.
        """
        merges, changed = [], True
        while changed:
            changed = False
            for i in range(len(self.tracks)):
                for j in range(i + 1, len(self.tracks)):
                    a, b = self.tracks[i], self.tracks[j]
                    if a.delivered and b.delivered:
                        continue
                    if frozenset((a.id, b.id)) in self._distinct:
                        continue
                    gate = config.GATE_DELIVERED if (a.delivered or b.delivered) else config.GATE
                    if _d2(a, b) >= gate:
                        continue
                    if a.delivered != b.delivered:
                        keep, gone = (a, b) if a.delivered else (b, a)
                    else:
                        keep, gone = (a, b) if a.hits >= b.hits else (b, a)
                    hits = a.hits + b.hits
                    self._fuse(keep, Fix(gone.x, gone.y, gone.sxx, gone.syy,
                                         gone.sxy, gone.conf))
                    keep.hits = hits
                    keep.decoy_hits += gone.decoy_hits
                    keep.attempts += gone.attempts
                    for did in gone.seen_by:
                        if did not in keep.seen_by:
                            keep.seen_by.append(did)
                    keep.evidence = (keep.evidence + gone.evidence)[:6]
                    if gone.t_first is not None:
                        keep.t_first = min(x for x in (keep.t_first, gone.t_first)
                                           if x is not None)
                    if keep.assigned is None and gone.assigned and not keep.delivered:
                        keep.assigned = gone.assigned
                    if keep.delivered:
                        keep.assigned = None
                    # the kept track inherits every "distinct from" the gone one had
                    for pair in [p for p in self._distinct if gone.id in p]:
                        other = next(iter(pair - {gone.id}), None)
                        self._distinct.discard(pair)
                        if other and other != keep.id:
                            self._distinct.add(frozenset((keep.id, other)))
                    self.tracks.remove(gone)
                    merges.append((gone.id, keep.id))
                    changed = True
                    break
                if changed:
                    break
        return merges

    def _fuse(self, t: Track, f: Fix):
        # information-form fusion of two 2x2 Gaussians
        pa, pb, pc = _inv2(t.sxx, t.sxy, t.syy)     # P^-1
        ra, rb, rc = _inv2(f.sxx, f.sxy, f.syy)     # R^-1
        aa, ab, ac = pa + ra, pb + rb, pc + rc      # posterior precision
        cxx, cxy, cyy = _inv2(aa, ab, ac)           # posterior covariance
        bx = pa * t.x + pb * t.y + ra * f.x + rb * f.y
        by = pb * t.x + pc * t.y + rb * f.x + rc * f.y
        t.x = cxx * bx + cxy * by
        t.y = cxy * bx + cyy * by
        # variance floor (correlated GPS / calibration error never averages out)
        fl = config.TRACK_VAR_FLOOR
        if cxx < fl or cyy < fl:
            s = max(fl / max(cxx, 1e-9), fl / max(cyy, 1e-9))
            cxx, cxy, cyy = cxx * s, cxy * s, cyy * s
        t.sxx, t.sxy, t.syy = cxx, cxy, cyy
        t.hits += 1
        t.conf = max(t.conf, f.confidence)
        _provenance(t, f, count_decoy=True)

    # --- queries -----------------------------------------------------
    def confirmed(self):
        return [t for t in self.tracks if t.confirmed]

    def pending_delivery(self):
        return [t for t in self.tracks
                if t.confirmed and not t.delivered and t.assigned is None]

    def survivors(self):
        """Confirmed, not rejected -- what the swarm reports as survivors."""
        return [t for t in self.tracks if t.confirmed]

    def get(self, tid):
        for t in self.tracks:
            if t.id == tid:
                return t
        return None
