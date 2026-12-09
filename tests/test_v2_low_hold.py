"""A drone low over a survivor must never wait forever for traffic above.

Regression for a deadlock found by the 1 ha strategy study: D2 finished a
drop and held low while D1 hovered above; D1 hovered above *waiting for D2*
to leave. All three drones sat there for 5 minutes until the mission clock.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from brain import executor  # noqa: E402
from sim.world import Drone, Survivor, World  # noqa: E402


def _pair():
    low = Drone(id="D2", name="", x=30, y=30, state="DROP")
    low.low = True
    up = Drone(id="D1", name="", x=34, y=31, state="DELIVER")
    w = World([Survivor("GT1", 10, 10)], [low, up])
    return w, low, up


class TestLowHold(unittest.TestCase):
    def test_transiting_drone_above_holds_the_low_one(self):
        w, low, up = _pair()
        self.assertIs(executor._traffic_above(low, w), up)

    def test_drone_waiting_for_us_does_not_hold_us(self):
        w, low, up = _pair()
        up.waiting_on = (low.id, w.t)
        self.assertIsNone(executor._traffic_above(low, w))

    def test_stale_wait_marker_is_ignored(self):
        w, low, up = _pair()
        up.waiting_on = (low.id, w.t - 5.0)
        self.assertIs(executor._traffic_above(low, w), up)

    def test_dense_1ha_layouts_all_finish(self):
        """Two of the layouts that deadlocked now deliver 10/10, well inside the clock."""
        sys.argv = ["x"]
        import tools.strategy_study as ss
        ss.AREA.clear()
        ss.AREA.update(ss.area_overrides(100.0))
        try:
            for seed in (6, 24):
                r = ss.run("S1", [("both", 4)] * 3, False, seed)
                self.assertEqual(r["rescued"], r["total"], f"seed {seed}: {r}")
                self.assertLess(r["mission_s"], 420, f"seed {seed}: {r}")
        finally:
            ss.AREA.clear()

    def test_hold_is_capped(self):
        self.assertGreater(config.HOLD_LOW_MAX_S, 0)
        self.assertLessEqual(config.HOLD_LOW_MAX_S, 30)


if __name__ == "__main__":
    unittest.main()
