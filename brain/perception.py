"""Perception layer.

Phase 0 ships a MOCK detector: instead of running a neural net on camera
frames, it reads survivor ground truth from the sim and returns noisy,
sometimes-missed detections -- exactly the shape a real detector's output
has. In Phase 1 you replace `MockDetector` with a wrapper around a
fine-tuned YOLO model; nothing downstream changes, because everyone
consumes `Detection` objects, not the model.
"""

from dataclasses import dataclass

import config
from sim.world import World, Drone, dist


@dataclass
class Detection:
    drone_id: str
    x: float          # observed world position (noisy)
    y: float
    confidence: float
    decoy: bool = False   # sim truth only -- the brain never reads this


class MockDetector:
    """Emits detections for in-range, not-yet-served survivors."""

    def observe(self, world: World, drone: Drone):
        out = []
        if not drone.flying:
            return out
        r = world.detect_radius()
        # sensing degrades with weather; noise grows with it too
        noise = 1.5 + world.wind * 6.0
        for s in world.survivors:
            if s.served:
                continue
            if dist(drone.x, drone.y, s.x, s.y) > r:
                continue
            prob = config.DETECT_PROB * (1.0 - 0.35 * world.wind)
            if s.is_dummy:
                prob *= config.DUMMY_PENALTY
            if world.rng.random() > prob:
                continue  # a miss this frame
            ox = s.x + world.rng.gauss(0, noise)
            oy = s.y + world.rng.gauss(0, noise)
            conf = max(0.3, min(0.99, prob + world.rng.gauss(0, 0.05)))
            out.append(Detection(drone.id, ox, oy, conf))
        # false alarms: decoys (tarps, logs, debris) fool the scout detector
        for z in getattr(world, "decoys", []):
            if dist(drone.x, drone.y, z.x, z.y) > r:
                continue
            if world.rng.random() > DECOY_DETECT_PROB:
                continue
            ox = z.x + world.rng.gauss(0, noise)
            oy = z.y + world.rng.gauss(0, noise)
            out.append(Detection(drone.id, ox, oy, 0.4, decoy=True))
        return out


DECOY_DETECT_PROB = 0.25   # per 0.1 s step while a decoy is in view (scout threshold is recall-first)
