"""Decision policy -- the seam where a learned brain plugs in later (Phase 5).

The executor consults a Policy for *advice* only: an optional waypoint to
prefer while sweeping (e.g. revisit a fuzzy survivor before committing a kit).
It can never issue a flight command or override safety -- authority still
flows down. This is deliberately the one place a trained model would attach,
so training later changes behaviour without touching the safety-critical code.

  * RuleBasedPolicy  -- the default; hand-written, no learning. Ships now.
  * RevisitPolicy    -- example rule: go tighten an uncertain track.
  * LearnedPolicy    -- stub. Load trained weights here after Phase 5 training
                        and return a waypoint (or an action) from them.
"""

from sim.world import dist


class Policy:
    def suggest(self, drone, world, registry, coverage):
        """Return an advisory (x, y) waypoint, or None to just sweep."""
        return None


class RuleBasedPolicy(Policy):
    """Default behaviour: no override -- sweep the planned route."""
    def suggest(self, drone, world, registry, coverage):
        return None


class RevisitPolicy(Policy):
    """Example: if a nearby confirmed track is still fuzzy, revisit it for a
    tighter fix before it gets a kit assigned. Shows the seam does something."""
    def __init__(self, radius=60.0):
        self.radius = radius

    def suggest(self, drone, world, registry, coverage):
        if drone.queue:
            return None
        best, bd = None, self.radius
        for t in registry.tracks:
            if t.needs_revisit:
                d = dist(drone.x, drone.y, t.x, t.y)
                if d < bd:
                    bd, best = d, t
        return (best.x, best.y) if best else None


class LearnedPolicy(Policy):
    """Placeholder for a policy trained in Phase 5.

    After training (e.g. a small net or a tabular policy over the scenario
    matrix), load its weights here and map (drone, world, registry) features
    to an advisory waypoint or action. Until then it behaves like the rule
    policy, so the system runs unchanged.
    """
    def __init__(self, weights_path=None):
        self.weights_path = weights_path
        self.model = None
        # if weights_path: self.model = load(weights_path)   # later

    def suggest(self, drone, world, registry, coverage):
        if self.model is None:
            return None
        # features = encode(drone, world, registry); return self.model(features)
        return None
