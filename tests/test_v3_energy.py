"""Battery planning by flight phase (brain/energy.py) and the battery savers:
low hop between close survivors, descending while waiting for the pad, the
real-vehicle landing that keeps the pad until touchdown, the flight profile,
the best-range speed estimate and the flight-log speed sweep."""

import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from brain import allocator, energy, executor, safety  # noqa: E402
from brain.registry import SurvivorRegistry, Track  # noqa: E402
from brain.traffic import TrafficManager  # noqa: E402
from sim.world import Drone, Survivor, World  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = dict(DESCEND_TO_CONFIRM_S=16.2, DESCEND_TO_RELEASE_S=6.8, CLIMB_AFTER_DROP_S=14.5,
            LAND_S=39.1, SPEED=10.0, DRAIN_BASE=0.111)


class Cfg:
    """Temporarily set config values."""
    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = getattr(config, k)
            setattr(config, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(config, k, v)


def world(n=3, wind=0.0, **dk):
    drones = [Drone(id=f"D{i+1}", name="", x=100 + 40 * i, y=150, **dk) for i in range(n)]
    return World([Survivor("GT1", 50, 50)], drones, wind=wind)


class NoCov:
    def mark(self, *a, **k):
        return 0


def track(tid, x, y):
    return Track(tid, x, y, 1.0, 1.0, hits=5, conf=0.9, status="CONFIRMED")


class TestPhaseModel(unittest.TestCase):
    def test_phase_rates_follow_the_measured_ratios(self):
        w = world()
        d = w.drones[0]
        r = {p: energy.rate(w, d, p) for p in energy.PHASES}
        self.assertLess(r["descend"], r["hover"])
        self.assertLess(r["hover"], r["cruise"])
        self.assertLess(r["cruise"], r["climb"])
        self.assertAlmostEqual(r["cruise"], config.DRAIN_BASE, places=6)

    def test_executor_charges_the_climb_rate_while_climbing_after_a_drop(self):
        with Cfg(**REAL):
            w = world()
            d = w.drones[0]
            d.state, d.phase, d.queue = "DROP", "VERIFY", ["S1"]
            d.climb_s = config.CLIMB_AFTER_DROP_S
            d.dwell = 5.0                                  # inside the climb part
            reg = SurvivorRegistry()
            reg.tracks.append(track("S1", d.x, d.y))
            b0 = d.battery
            executor.step(d, w, reg, NoCov(), 0.1)
            self.assertAlmostEqual(b0 - d.battery, energy.rate(w, d, "climb") * 0.1, places=6)
            self.assertIn("climb", d.phase_s)

    def test_return_need_grows_with_distance_and_includes_landing(self):
        with Cfg(**REAL):
            w = world()
            near, far = w.drones[0], w.drones[1]
            near.x, near.y = config.HOME[0], config.HOME[1] - 20
            far.x, far.y = config.HOME[0], config.HOME[1] - 280
            w.drones = [near]                      # alone: no pad queue in the way
            self.assertGreater(energy.home_cost(w, near), config.LAND_S * energy.rate(w, near, "descend") - 1e-9)
            n_near = energy.need_home(w, near)
            w.drones = [far]
            self.assertLess(n_near, energy.need_home(w, far))
            # the margin is a share of the trip: far away it is bigger than near home
            hf, hn = energy.home_cost(w, far), energy.home_cost(w, near)
            self.assertGreater(energy.with_reserve(hf) - hf, energy.with_reserve(hn) - hn)

    def test_a_low_drone_must_also_pay_the_climb_out(self):
        with Cfg(**REAL):
            w = world()
            d = w.drones[0]
            up = energy.home_cost(w, d)
            d.state, d.phase = "DROP", "VERIFY"
            self.assertGreater(energy.home_cost(w, d), up)


class TestDecisions(unittest.TestCase):
    def test_auction_counts_the_descents_and_climbs_of_each_delivery(self):
        with Cfg(**REAL):
            w = world(n=1)
            d = w.drones[0]
            reg = SurvivorRegistry()
            reg.tracks.append(track("S1", d.x + 30, d.y))
            flat = energy.cruise_cost(w, d, 30) + energy.with_reserve(
                energy.home_cost(w, d, frm=(d.x + 30, d.y)))
            # enough for the flying alone, not for the delivery's vertical legs
            d.battery = flat + 0.5 * energy.drop_cost(w, d)
            allocator.allocate(reg, w.drones, w)
            self.assertEqual(d.queue, [])
            d.battery = flat + 1.1 * energy.drop_cost(w, d)
            allocator.allocate(reg, w.drones, w)
            self.assertEqual(d.queue, ["S1"])

    def test_delivery_in_hand_is_finished_when_it_still_fits(self):
        with Cfg(**REAL):
            w = world(n=1)
            d = w.drones[0]
            d.state, d.phase, d.dwell, d.queue = "DROP", "VERIFY", 2.0, ["S1"]
            d.task_xy = (d.x, d.y)
            need = energy.need_home(w, d)
            finish = energy.finish_and_home(w, d, d.task_xy)
            self.assertLess(finish, need + 3.0)
            d.battery = max(finish, need - 0.5) + 0.01
            if d.battery < need:
                safety.supervise(d, w)
                self.assertEqual(d.state, "DROP")          # finishes the drop first
            d.battery = finish - 1.0
            safety.supervise(d, w)
            self.assertEqual(d.state, "RTH")

    def test_pad_wait_counts_drones_that_land_first(self):
        with Cfg(**REAL):
            w = world(n=3)
            a, b, c = w.drones
            a.battery, b.battery, c.battery = 30.0, 60.0, 90.0
            turn = energy.pad_turn_s()
            self.assertEqual(energy.pad_wait_s(w, a), 0.0)
            self.assertEqual(energy.pad_wait_s(w, b), turn)
            self.assertEqual(energy.pad_wait_s(w, c), 2 * turn)

    def test_pad_goes_to_the_lowest_battery_margin(self):
        w = world(n=3)
        tm = TrafficManager(w.drones)
        for d, b in zip(w.drones, (70.0, 20.0, 50.0)):
            d.state, d.battery = "RTH", b
        tm._pad(w)
        self.assertEqual(tm.pad_owner, "D2")


class TestLowHop(unittest.TestCase):
    def _two_close(self, gap=40.0):
        w = world(n=1)
        d = w.drones[0]
        reg = SurvivorRegistry()
        reg.tracks += [track("S1", d.x, d.y), track("S2", d.x + gap, d.y)]
        d.queue = ["S1", "S2"]
        d.state, d.phase, d.release = "DROP", "RELEASE", (d.x, d.y)
        return w, d, reg

    def _release(self, d, w, reg):
        for _ in range(200):                                  # descend to release height, release
            executor.step(d, w, reg, NoCov(), 0.1)
            if d.phase == "VERIFY":
                return
        self.fail("never released")

    def test_close_next_survivor_is_reached_low(self):
        with Cfg(**REAL):
            w, d, reg = self._two_close()
            w.kit_landed = lambda impact, t=None: 0.2
            w.observe_kit = lambda dr, impact: impact
            self._release(d, w, reg)
            self.assertTrue(d.hop_next)
            self.assertLess(d.climb_s, config.CLIMB_AFTER_DROP_S)
            for _ in range(int((d.dwell + 1) / 0.1)):
                executor.step(d, w, reg, NoCov(), 0.1)
                if d.state != "DROP":
                    break
            self.assertEqual(d.state, "DELIVER")
            self.assertTrue(d.low_hop)
            while d.state == "DELIVER":
                executor.step(d, w, reg, NoCov(), 0.1)
            # arrives already at the confirm height: no descent dwell
            self.assertEqual(d.state, "DROP")
            self.assertLessEqual(d.dwell, config.CONFIRM_DWELL + 1e-9)

    def test_far_next_survivor_climbs_to_cruise_as_before(self):
        with Cfg(**REAL):
            w, d, reg = self._two_close(gap=config.LOW_HOP_R + 30)
            w.kit_landed = lambda impact, t=None: 0.2
            self._release(d, w, reg)
            self.assertFalse(d.hop_next)
            self.assertEqual(d.climb_s, config.CLIMB_AFTER_DROP_S)

    def test_hop_is_called_off_when_another_drone_goes_low_ahead(self):
        with Cfg(**REAL):
            w = world(n=2)
            d, other = w.drones
            reg = SurvivorRegistry()
            reg.tracks.append(track("S2", d.x + 40, d.y))
            d.state, d.queue, d.low_hop = "DELIVER", ["S2"], True
            other.x, other.y, other.state = d.x + 40, d.y + 3, "DROP"
            executor.step(d, w, reg, NoCov(), 0.1)
            self.assertFalse(d.low_hop)
            self.assertGreater(d.climb_left, 0)


class TestPad(unittest.TestCase):
    def test_waiting_drone_descends_and_lands_sooner(self):
        with Cfg(**REAL):
            w = world(n=1)
            d = w.drones[0]
            d.state, d.landing_cleared = "RTH", False
            d.landing_target = (d.x, d.y)
            for _ in range(250):
                executor.step(d, w, None, NoCov(), 0.1)
            self.assertAlmostEqual(d.preland_s, config.DESCEND_TO_CONFIRM_S, delta=0.11)
            self.assertIn("descend", d.phase_s)
            d.landing_cleared = True
            executor.step(d, w, None, NoCov(), 0.1)
            self.assertLess(d.land_left, config.LAND_S - config.DESCEND_TO_CONFIRM_S + 0.01)

    def test_real_vehicle_keeps_the_pad_until_touchdown(self):
        with Cfg(**REAL):
            w = world(n=1)
            d = w.drones[0]
            calls = []
            w.begin_landing = lambda dr: calls.append(dr.id) or getattr(dr, "on_ground", False)
            d.state, d.landing_cleared = "RTH", True
            d.landing_target = (d.x, d.y)
            executor.step(d, w, None, NoCov(), 0.1)
            self.assertEqual(d.state, "RTH")             # LAND sent, still descending
            self.assertTrue(d.landing)
            executor.step(d, w, None, NoCov(), 0.1)
            self.assertEqual(d.state, "RTH")
            d.on_ground = True
            executor.step(d, w, None, NoCov(), 0.1)
            self.assertEqual(d.state, "LANDED")
            self.assertGreaterEqual(len(calls), 2)


class TestProfileAndSpeed(unittest.TestCase):
    def test_profile_from_the_sitl_logs(self):
        from flight import profile
        with open(os.path.join(ROOT, "evidence/flight_log_sitl_2026-12-09/flight_log.json")) as f:
            p = profile.from_logs(json.load(f))
        self.assertAlmostEqual(p["LAND_S"], 39.1, places=1)
        self.assertAlmostEqual(p["PHASE_POWER"]["hover"], 0.933, places=2)
        self.assertLess(p["DRAIN_BASE"], 0.30)
        keep = {k: getattr(config, k) for k in profile.KEYS + tuple(profile.REAL_TIMES)}
        try:
            profile.apply(p)
            self.assertEqual(config.LAND_S, p["LAND_S"])
            # without RESERVE the brain lands above the Pixhawk's own low-battery RTL
            self.assertGreater(config.RESERVE, config.FC_LOW_PCT)
            # and the rulebook's 30 minutes, not the simulator's 8-minute recall
            self.assertEqual(config.MAX_TIME, config.MISSION_MAX_S)
            self.assertEqual(config.MISSION_SOFT_LIMIT, config.MISSION_MAX_S - 300)
        finally:
            for k, v in keep.items():
                setattr(config, k, v)

    def test_best_range_is_faster_than_best_endurance_and_both_beat_hover(self):
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import optimal_speed as osp
        c = osp.curve(3.7, 4, 11, cda=0.05)
        e, r = osp.best(c)
        self.assertLess(e["power_w"], c[0]["power_w"])      # forward flight beats hover
        self.assertGreater(r["v"], e["v"])
        self.assertLessEqual(osp.practical(c)["v"], r["v"])
        heavy, _ = osp.best(osp.curve(4.5, 4, 11, cda=0.05))
        self.assertGreater(heavy["power_w"], e["power_w"])

    def test_speed_sweep_finds_the_least_charge_per_metre(self):
        from fieldtest.flight_log import speed_sweep
        rng = random.Random(1)
        samples = [(v + rng.uniform(-0.3, 0.3), 40 - 2.2 * v + 0.15 * v * v + rng.gauss(0, 0.2))
                   for v in (6, 8, 10, 12, 14, 16) for _ in range(30)]
        sw = speed_sweep(samples)
        amps_per_ms = {b["speed"]: b["amps"] / b["speed"] for b in sw["bins"]}
        self.assertEqual(sw["best_range_speed"], min(amps_per_ms, key=amps_per_ms.get))
        self.assertIsNone(speed_sweep(samples[:20]))      # one speed is not a sweep

    def test_sag_compensated_battery_failsafe_is_set(self):
        from flight import fc_params
        s = {x.key: x for x in fc_params.settings_for(0, 3, 4, 5200)}
        self.assertEqual(s["batt_fs_voltsrc"].value, 1)
        self.assertEqual(s["batt_low_mah"].value, round(5200 * config.FC_LOW_PCT / 100))
        self.assertEqual({x.key: x for x in fc_params.settings_for(0, 3, speed=13)}["wp_speed"].value, 13)


if __name__ == "__main__":
    unittest.main()
