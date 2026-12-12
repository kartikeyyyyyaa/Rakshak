"""The parts list of 12 Dec 2026 (hardware/fleet_rakshakx.json): autopilot settings
that follow from it, the detector-speed rule, the lean telemetry, the LiDAR latch
and the frame study."""

import importlib.util
import json
import os
import unittest
from collections import deque

import config
from flight import fc_params as fp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLEET = os.path.join(ROOT, "hardware", "fleet_rakshakx.json")


def hw():
    with open(FLEET) as f:
        return json.load(f)["drones"][0]["hardware"]


class TestFleetFile(unittest.TestCase):
    def test_parts_list_fleet_is_complete(self):
        with open(FLEET) as fh:
            f = json.load(fh)
        self.assertEqual([d["id"] for d in f["drones"]], ["D1", "D2", "D3"])
        for d in f["drones"]:
            self.assertEqual(d["battery"], {"cells": 6, "capacity_mah": 10000, "usable_fraction": 0.8})
            self.assertEqual(d["propulsion"]["prop_in"], 17)
            self.assertEqual(d["hardware"]["rangefinder"]["model"], "TF02-Pro")
        mass = sum(c["mass_g"] for c in f["drones"][0]["components"]) / 1000 + 4 * config.KIT_MASS_KG
        self.assertLess(3 * mass, config.FLEET_MASS_MAX_KG)

    def test_fc_setup_reads_the_hardware_block(self):
        from tools.fc_setup import fleet_info
        info, src = fleet_info(["D1", "D2", "D3"], FLEET)
        self.assertEqual(src, "fleet_rakshakx.json")
        cells, cap, h = info["D2"]
        self.assertEqual((cells, cap), (6, 10000))
        self.assertEqual(h["power_module"], "PM02D")


class TestHardwareSettings(unittest.TestCase):
    def test_parts_give_the_right_parameters(self):
        S = {s.key: s for s in fp.settings_for(0, 3, 6, 10000, hw=hw())}
        self.assertEqual(S["batt_monitor"].value, 21)                 # PM02D, not the check-only rule
        self.assertEqual(S["mot_pwm_type"].value, 5)                  # DShot300
        self.assertEqual(S["brd_io_dshot"].value, 1)                  # 6X MAIN outputs
        self.assertEqual(S["rng_type"].value, 27)                     # TF02-Pro -> BenewakeTF03 driver
        self.assertEqual(S["rng_serial"].names[0][0], "SERIAL4_PROTOCOL")
        self.assertEqual(S["rng_orient"].value, 25)
        self.assertEqual(S["rng_max"].value, 13.0)
        self.assertEqual(S["rc_serial"].names[0][0], "SERIAL5_PROTOCOL")
        self.assertEqual(S["rc_serial"].value, 23)
        self.assertEqual((S["frame_class"].value, S["frame_type"].value), (1, 1))
        self.assertEqual(S["batt_low_volt"].value, 21.0)              # 3.5 V x 6

    def test_no_hardware_block_keeps_the_old_list(self):
        keys = [s.key for s in fp.settings_for(0, 3, 6, 10000)]
        self.assertNotIn("rng_type", keys)
        self.assertEqual(sum(1 for k in keys if k == "batt_monitor"), 1)

    def test_old_and_new_param_names_for_the_lidar_range(self):
        S = {s.key: s for s in fp.settings_for(0, 3, 6, 10000, hw=hw())}
        rows = {r.key: r for r in fp.compare([S["rng_max"]], {"RNGFND1_MAX_CM": 700})}
        self.assertEqual(rows["rng_max"].want, 1300)                  # 4.5/4.6 firmware: centimetres

    def test_initial_tune_for_17_inch_props(self):
        T = {s.key: s.value for s in fp.initial_tune(17, 6)}
        self.assertEqual(T["ins_gyro_filter"], 27)
        self.assertAlmostEqual(T["rll_fltd"], 13.5)
        self.assertEqual(T["thst_expo"], 0.68)
        self.assertTrue(500 <= T["acc_r_max"] <= 1100)                # wiki: 1100 @ 10 in, 500 @ 20 in
        self.assertEqual(T["mot_bat_max"], 25.2)
        keys = {s.key for s in fp.settings_for(0, 3, 6, 10000, hw=hw())}
        self.assertNotIn("ins_gyro_filter", keys)                     # not a pre-flight item


class TestDetectorSpeedRule(unittest.TestCase):
    def test_fps_needed_and_max_speed(self):
        from tools import preflight as pf
        self.assertAlmostEqual(pf.along_track_m(), 29.2, delta=0.1)
        self.assertAlmostEqual(pf.fps_needed(10.0), 3 * 10 / pf.along_track_m(), places=6)
        self.assertAlmostEqual(pf.max_search_speed(pf.fps_needed(12.0)), 12.0, places=6)
        self.assertLess(pf.fps_needed(10.0), 1.1)                     # the Pi 5 CPU can do this


@unittest.skipUnless(importlib.util.find_spec("pymavlink"), "needs pymavlink")
class TestLeanTelemetry(unittest.TestCase):
    class FakeMav:
        def __init__(self):
            self.streams, self.cmds = [], []

        def request_data_stream_send(self, *a):
            self.streams.append(a)

        def command_long_send(self, *a):
            self.cmds.append(a)

    class FakeLink:
        target_system, target_component = 1, 1

        def __init__(self):
            self.mav = TestLeanTelemetry.FakeMav()

    def test_lean_switches_streams_off_and_sets_what_the_brain_reads(self):
        from flight.mavlink_fc import LEAN_RATES, set_telemetry_rates
        m = self.FakeLink()
        set_telemetry_rates(m, "lean")
        self.assertEqual(m.mav.streams[0][3:], (0, 0))
        ids = {c[4]: c[5] for c in m.mav.cmds}
        self.assertEqual(set(ids), set(LEAN_RATES))
        self.assertEqual(ids[33], 1e6 / 5)
        for want in (33, 1, 168, 132):        # position, battery, wind, rangefinder
            self.assertIn(want, ids)
        k = self.FakeLink()
        set_telemetry_rates(k, "keep")
        self.assertEqual((k.mav.streams, k.mav.cmds), ([], []))


class TestLidarLatch(unittest.TestCase):
    def test_first_reading_on_the_way_down_sets_the_surface(self):
        from flight.fake_fc import FakeFlightController
        from flight.linked_world import LinkedWorld
        fc = FakeFlightController()
        w = LinkedWorld(fc)
        d = w.drones[0]
        d.state, d.phase, d.release_h, d.surface_rel, d.surface_known = "DROP", "RELEASE", 4.0, 0.0, False

        import dataclasses
        orig = fc.telemetry

        def tel(alt, r):
            return lambda did: (dataclasses.replace(orig(did), alt=alt, range_m=r)
                                if did == d.id else orig(did))
        fc.telemetry = tel(12.0, 10.5)
        w.sync()
        self.assertTrue(d.surface_known)
        self.assertAlmostEqual(d.surface_rel, 1.5)                    # a bank 1.5 m above home
        self.assertAlmostEqual(w.target_alt(d), 5.5)
        fc.telemetry = tel(8.0, 3.0)
        w.sync()
        self.assertAlmostEqual(d.surface_rel, 1.5)                    # latched once per drop


class TestFrameStudy(unittest.TestCase):
    def test_quad_x_with_a_stack_magazine_wins_for_this_parts_list(self):
        from hardware.design import frame_study as fs
        r = fs.evaluate("quad", 0.20, 25, 1.0, 4, "stack", "top", "legs")
        self.assertTrue(r["feasible"])
        self.assertGreater(r["thrust_to_weight"], 2.4)
        self.assertGreater(r["endurance_cruise_min"], 20)
        self.assertGreater(r["arm_freq_hz"], 1.15 * fs.HOVER_RPM / 60)
        floppy = fs.evaluate("quad", 0.20, 20, 1.0, 4, "stack", "top", "legs")
        self.assertFalse(floppy["feasible"])                          # 20 mm arms resonate below 1P
        three = fs.evaluate("quad", 0.20, 25, 1.0, 3, "stack", "top", "legs")
        self.assertFalse(three["feasible"])                           # 9 kits < 10 survivors

    def test_cad_geometry_checks(self):
        try:
            import cadquery  # noqa: F401
        except ImportError:
            self.skipTest("cadquery not installed")
        from hardware.design import cad_drone
        c = cad_drone.checks()
        self.assertGreater(c["prop_tip_gap_mm"], 50)
        self.assertGreater(c["camera_clear_of_magazine_mm"], 0)
        self.assertTrue(c["camera_clear_of_legs_mm"] == "never in view" or c["camera_clear_of_legs_mm"] > 0)
        self.assertGreater(c["kit_drop_ground_clearance_mm"], 50)


if __name__ == "__main__":
    unittest.main()
