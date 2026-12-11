"""Adaptive release height (brain/release_height.py) and the 'cannot get to
4 m' path through the executor, the simulator and the linked world."""

import unittest
from collections import deque

import config
import scenarios
from brain import release_height as rh
from swarm import Swarm


class _Cfg:
    """Set config values for one test and put them back afterwards."""
    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = getattr(config, k)
            setattr(config, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(config, k, v)


def fly(name, seed=0):
    w, kills = scenarios.build(name, seed=seed)
    s = Swarm(w, kill_events=kills)
    while not s.ended and w.t < config.MAX_TIME:
        s.step(config.DT)
    return s


class TestChooser(unittest.TestCase):
    def test_calm_air_releases_higher_than_wind(self):
        with _Cfg(DROP_TIME_VALUE=0.05):
            calm = rh.choose(wind=(0.0, 0.0))
            windy = rh.choose(wind=(6.0, 0.0))
        self.assertGreater(calm.height, config.RELEASE_ALT)
        self.assertGreater(calm.seconds_saved, 0)
        self.assertEqual(windy.height, config.RELEASE_ALT)

    def test_height_stays_inside_floor_and_confirm_height(self):
        for w in (0, 2, 5, 9):
            for lam in (0.0, 0.03, 1.0):
                c = rh.choose(wind=(w, 0.0), time_value=lam)
                self.assertGreaterEqual(c.height, config.RELEASE_ALT)
                self.assertLessEqual(c.height, config.CONFIRM_ALT)
        self.assertEqual(rh.choose(time_value=1.0).height, config.CONFIRM_ALT)   # time is everything
        self.assertEqual(rh.choose(floor=9.0, time_value=0.0).height, 9.0)       # floor is respected

    def test_accuracy_falls_with_height_in_wind(self):
        p = [rh.expected_points(h, wind=(5.0, 0.0)) for h in (4, 8, 12, 15)]
        self.assertEqual(p, sorted(p, reverse=True))
        self.assertGreater(p[0] - p[-1], 1.5)

    def test_unknown_wind_goes_low(self):
        self.assertEqual(rh.choose(wind_sigma=config.WIND_UNKNOWN_SIGMA).height, config.RELEASE_ALT)

    def test_switch_off_gives_the_old_fixed_height(self):
        with _Cfg(RELEASE_ADAPTIVE=False):
            self.assertEqual(rh.choose(wind=(0, 0), time_value=1.0).height, config.RELEASE_ALT)

    def test_same_inputs_same_height(self):
        a = rh.choose(wind=(2.3, -1.1))
        b = rh.choose(wind=(2.3, -1.1))
        self.assertEqual(a, b)


class TestInTheSim(unittest.TestCase):
    def test_trees_over_the_drop_spot_release_above_them(self):
        with _Cfg(SIM_OBSTACLE_FRAC=1.0):
            s = fly("calm", seed=3)
        w = s.world
        self.assertEqual(s.metrics()["rescued"], s.metrics()["total"])
        blocked = [m for (_, k, m) in w.events if k == "drop" and "cannot get below" in m]
        self.assertTrue(blocked)
        for e in s.payload.events:
            if e.outcome is None:
                continue
            s_near = min(w.survivors, key=lambda p: (p.x - e.target[0]) ** 2 + (p.y - e.target[1]) ** 2)
            self.assertGreaterEqual(e.release_h + 1e-6, s_near.obstacle_h + config.RELEASE_CLEARANCE)

    def test_every_release_records_its_height(self):
        s = fly("calm", seed=1)
        hs = [e.release_h for e in s.payload.events]
        self.assertTrue(hs)
        self.assertTrue(all(config.RELEASE_ALT <= h <= config.CONFIRM_ALT for h in hs))

    def test_kit_from_higher_drifts_more_in_the_sim(self):
        w, _ = scenarios.build("storm", seed=0)
        d = w.drones[0]
        far = []
        for h in (4.0, 14.0):
            d.release_h = h
            w.rng.seed(5)
            pts = [w.kit_impact(d, (d.x, d.y)) for _ in range(40)]
            far.append(sum(((x - d.x) ** 2 + (y - d.y) ** 2) ** 0.5 for x, y in pts) / len(pts))
        self.assertGreater(far[1], far[0] + 1.0)


class TestLinkedWorld(unittest.TestCase):
    def _world(self):
        from flight.fake_fc import FakeFlightController
        from flight.linked_world import LinkedWorld
        fc = FakeFlightController()
        w = LinkedWorld(fc)
        d = w.drones[0]
        d.state, d.phase = "DROP", "RELEASE"
        d.release, d.release_h, d.surface_rel = (d.x, d.y), 4.0, 0.0
        return w, d

    def test_target_height_is_release_height_above_the_surface(self):
        w, d = self._world()
        d.release_h, d.surface_rel = 7.5, 1.5
        self.assertAlmostEqual(w.target_alt(d), 9.0)

    def test_rangefinder_obstacle_stops_the_descent(self):
        w, d = self._world()
        d.alt, d.range_m = 9.0, 2.0          # 9 m up but something only 2 m below
        self.assertEqual(w.descent_blocked(d), 9.0)
        d.range_m = 8.8                      # that is just the water
        self.assertIsNone(w.descent_blocked(d))

    def test_stalled_descent_releases_from_where_it_is(self):
        w, d = self._world()
        d.alt, d.range_m = 7.0, None
        w._alt_hist[d.id] = deque((t * 0.5, 7.0 + 0.05 * (t % 2)) for t in range(20))   # 9.5 s flat
        self.assertEqual(w.descent_blocked(d), 7.0)
        w._alt_hist[d.id] = deque((t * 0.5, 12.0 - 0.3 * t) for t in range(20))        # still coming down
        self.assertIsNone(w.descent_blocked(d))

    def test_rangefinder_sets_the_surface(self):
        w, d = self._world()
        d.alt, d.range_m = 15.0, 12.0        # ground 3 m above home (a bank)
        self.assertEqual(w.surface_alt(d), 3.0)
        d.range_m = None
        self.assertIsNone(w.surface_alt(d))


if __name__ == "__main__":
    unittest.main()
