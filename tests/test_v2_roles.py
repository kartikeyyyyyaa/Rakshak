"""v2: drone roles (scout / deliver / both), deferred delivery, edge-safe hover points."""

import os
import sys
import unittest

import config
from brain import executor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import strategy_study as study  # noqa: E402


def run(code, seed=0, size=316.0):
    study.AREA.clear()
    study.AREA.update(study.area_overrides(size))
    _, _, roles, defer = next(s for s in study.STRATEGIES if s[0] == code)
    try:
        return study.run(code, roles, defer, seed)
    finally:
        study.AREA.clear()


class TestRoles(unittest.TestCase):
    def test_all_rounders_kit_everyone(self):
        r = run("S1", seed=1)
        self.assertEqual(r["rescued"], r["total"])
        self.assertLessEqual(r["mission_s"], config.FAST_BONUS_S)

    def test_scouts_never_release_a_kit(self):
        from swarm import Swarm
        old = study._apply(dict(study.STUDY))
        try:
            w = study.build([("scout", 0), ("scout", 0), ("deliver", 12)], 2)
            sw = Swarm(w)
            while not sw.ended and w.t < config.MAX_TIME:
                sw.step(config.DT)
            drops = [e for e in w.events if e[1] == "rescue"]
            self.assertTrue(drops)
            self.assertTrue(all("by D3" in e[2] for e in drops))
        finally:
            study._apply(old)

    def test_search_first_delivers_only_after_full_coverage(self):
        r = run("S4", seed=3)
        self.assertIsNotNone(r["search_done_s"])
        self.assertIsNotNone(r["last_kit_s"])
        self.assertGreater(r["last_kit_s"], r["search_done_s"])

    def test_defaults_unchanged(self):
        self.assertIs(config.DEFER_DELIVERY, False)
        self.assertEqual(config.LAND_S, 0.0)


class TestEdgeHover(unittest.TestCase):
    def test_hover_point_pulled_inside_fence(self):
        x, y = executor._inside(1.0, config.WORLD_H - 0.5)
        m = config.GEOFENCE_MARGIN
        self.assertGreater(x, m)
        self.assertLess(y, config.WORLD_H - m)

    def test_small_field_no_fence_breach(self):
        for seed in range(4):
            from swarm import Swarm
            study.AREA.update(study.area_overrides(100))
            old = study._apply(dict(study.STUDY, **study.AREA))
            try:
                w = study.build([("both", 4)] * 3, seed)
                sw = Swarm(w)
                while not sw.ended and w.t < config.MAX_TIME:
                    sw.step(config.DT)
                self.assertEqual(len(w.geofence_breaches), 0, f"seed {seed}")
            finally:
                study._apply(old)
                study.AREA.clear()


if __name__ == "__main__":
    unittest.main()
