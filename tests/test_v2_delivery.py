"""v2: drop model, payload inventory, closed-loop delivery, scoring."""

import math
import unittest

import config
import scenarios
from swarm import Swarm
from brain import drop_model, scoring
from brain.payload import PayloadManager, ReleaseEvent, DELIVERED, UNVERIFIED, FAILED


def fly(name, seed=0, **cfg):
    saved = {k: getattr(config, k) for k in cfg}
    try:
        for k, v in cfg.items():
            setattr(config, k, v)
        w, kills = scenarios.build(name, seed=seed)
        s = Swarm(w, kill_events=kills)
        while not s.ended and w.t < config.MAX_TIME:
            s.step(config.DT)
        return s
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


class TestDropModel(unittest.TestCase):
    def test_still_air_falls_straight_down(self):
        dx, dy, t = drop_model.fall(4.0)
        self.assertAlmostEqual(dx, 0.0, places=6)
        self.assertAlmostEqual(dy, 0.0, places=6)
        self.assertAlmostEqual(t, math.sqrt(2 * 4.0 / 9.81), delta=0.05)   # ~ free fall at 4 m

    def test_wind_drifts_downwind_and_release_point_compensates(self):
        wind = (5.0, -2.0)
        dx, dy, _ = drop_model.fall(4.0, wind=wind)
        self.assertGreater(dx, 0.3)
        self.assertLess(dy, 0.0)
        rx, ry = drop_model.release_point(100, 100, 4.0, wind=wind)
        ix, iy = drop_model.impact_point(rx, ry, 4.0, wind=wind)
        self.assertLess(math.hypot(ix - 100, iy - 100), 0.05)

    def test_higher_release_drifts_more(self):
        lo = drop_model.fall(3.0, wind=(5, 0))[0]
        hi = drop_model.fall(15.0, wind=(5, 0))[0]
        self.assertGreater(hi, 2 * lo)

    def test_score_rings(self):
        self.assertEqual([drop_model.score_for_error(e) for e in (0.5, 1.5, 2.5, 3.5, None)],
                         [20, 14, 8, 0, 0])


class TestPayloadManager(unittest.TestCase):
    def test_reservations_cap_assignments(self):
        p = PayloadManager(["D1"], kits_each=2)
        self.assertTrue(p.reserve("D1"))
        self.assertTrue(p.reserve("D1"))
        self.assertFalse(p.reserve("D1"))            # 2 kits cannot serve 3 survivors
        p.unreserve("D1")
        self.assertTrue(p.can_accept("D1"))

    def test_nonce_cannot_fire_twice(self):
        p = PayloadManager(["D1"], kits_each=3)
        ev = ReleaseEvent(nonce=p.new_nonce("D1"), drone="D1", track="S1", t=1.0,
                          target=(0, 0), release_at=(0, 0), predicted=(0, 0))
        self.assertTrue(p.record_release(ev))
        self.assertFalse(p.record_release(ev))        # retried message, same nonce
        self.assertEqual(p.bays["D1"].kits, 2)

    def test_outcomes(self):
        p = PayloadManager(["D1"])
        mk = lambda: ReleaseEvent(nonce=p.new_nonce("D1"), drone="D1", track="S", t=0,
                                  target=(10, 10), release_at=(10, 10), predicted=(10, 10))
        self.assertEqual(p.classify(mk(), True, (10.5, 10.2)), DELIVERED)
        self.assertEqual(p.classify(mk(), True, None), UNVERIFIED)
        self.assertEqual(p.classify(mk(), True, (20, 10)), FAILED)
        self.assertEqual(p.classify(mk(), False, None), FAILED)


class TestClosedLoopMissions(unittest.TestCase):
    def test_kits_land_close_and_score_is_counted(self):
        s = fly("calm")
        m = s.metrics()
        self.assertEqual(m["outcome"], "success")
        self.assertLess(m["kit_error_mean"], 1.5)
        sc = m["score_detail"]
        self.assertEqual(sc["detection"], 25 * 6)
        self.assertGreaterEqual(sc["delivery"], 6 * 8)
        self.assertEqual(sc["penalties"], 0)
        self.assertEqual(sc["landed_outside"], 0)

    def test_decoys_are_rejected_without_spending_kits(self):
        s = fly("decoys", seed=1)
        m = s.metrics()
        self.assertGreaterEqual(m["rejected"], 2)
        self.assertEqual(m["rescued"], m["total"])
        rejected = [t for t in s.registry.tracks if t.rejected]
        self.assertTrue(all(t.attempts == 0 for t in rejected))

    def test_unverified_never_sends_a_second_kit(self):
        s = fly("calm", VERIFY_SEEN_PROB=0.0)          # the camera never sees the kit land
        m = s.metrics()
        self.assertEqual(m["deliveries"][UNVERIFIED], 6)
        self.assertEqual(m["kits_used"], 6)
        self.assertEqual(m["double_deliveries"], 0)

    def test_jammed_bay_is_retired_and_task_reoffered(self):
        s = fly("calm", BAY_JAM_PROB=1.0)             # every release jams
        bays = s.payload.inventory()
        self.assertTrue(all(not b["healthy"] for b in bays.values()))
        self.assertEqual(s.metrics()["kits_used"], 0)
        self.assertTrue(any("jammed" in e[2] for e in s.world.events))

    def test_no_wind_compensation_would_cost_points(self):
        saved = drop_model.release_point
        try:
            drop_model.release_point = lambda x, y, h, wind=(0, 0), **k: (x, y)
            naive = fly("storm", seed=2).metrics()["kit_error_mean"]
        finally:
            drop_model.release_point = saved
        comp = fly("storm", seed=2).metrics()["kit_error_mean"]
        self.assertLess(comp, naive)


class TestScoring(unittest.TestCase):
    def test_landing_outside_the_pad_is_penalised(self):
        s = fly("sparse")
        base = scoring.score(s.world, s.registry)["total"]
        s.world.drones[0].landed_at = (config.HOME[0] + 5, config.HOME[1])
        sc = scoring.score(s.world, s.registry)
        self.assertEqual(sc["landed_outside"], 1)
        self.assertEqual(base - sc["total"], 10)

    def test_manual_input_and_fence_penalties_cap_at_150(self):
        s = fly("sparse")
        s.world.geofence_breaches = [(1, "D1")] * 5
        sc = scoring.score(s.world, s.registry, manual_inputs=2)
        self.assertEqual(sc["penalties"], 150)


if __name__ == "__main__":
    unittest.main()
