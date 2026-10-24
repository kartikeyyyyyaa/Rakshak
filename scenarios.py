"""Named situations -- the seed of Phase 5's training matrix.

Each scenario sets the conditions and any scripted drone losses, then
builds a fresh World + drone fleet. Add a scenario here and it is instantly
runnable and comparable against the rest.
"""

import config
from sim.world import World, Drone, Survivor

DRONE_DEFS = [("D1", "Drone 1"), ("D2", "Drone 2"), ("D3", "Drone 3")]

SCENARIOS = {
    "calm":       dict(wind=0.10, batt=1.0, n=6,  comms=True,  kills=[]),
    "storm":      dict(wind=0.85, batt=1.6, n=6,  comms=True,  kills=[]),
    "drone_loss": dict(wind=0.20, batt=1.0, n=8,  comms=True,  kills=[(18.0, "D2")]),
    "comms_loss": dict(wind=0.20, batt=1.0, n=6,  comms=False, kills=[]),
    "dense":      dict(wind=0.20, batt=1.0, n=10, comms=True,  kills=[]),
    "sparse":     dict(wind=0.15, batt=1.0, n=2,  comms=True,  kills=[]),
}


def make_drones():
    hx, hy = config.HOME
    return [Drone(id=i, name=nm, x=hx + (k - 1) * 10, y=hy)
            for k, (i, nm) in enumerate(DRONE_DEFS)]


def make_survivors(n, rng):
    out = []
    for i in range(n):
        x = rng.uniform(config.WORLD_W * 0.08, config.WORLD_W * 0.92)
        y = rng.uniform(config.WORLD_H * 0.06, config.WORLD_H * 0.80)
        is_dummy = rng.random() < 0.5      # roughly half are dummies
        out.append(Survivor(f"GT{i+1}", x, y, is_dummy=is_dummy))
    return out


def build(name, seed=0):
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario '{name}'. "
                       f"choose from: {', '.join(SCENARIOS)}")
    cfg = SCENARIOS[name]
    import random
    rng = random.Random(seed)
    survivors = make_survivors(cfg["n"], rng)
    drones = make_drones()
    world = World(survivors, drones, wind=cfg["wind"], batt_mult=cfg["batt"],
                  comms=cfg["comms"], seed=seed)
    return world, cfg["kills"]
