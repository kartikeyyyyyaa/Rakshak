"""Flight-controller settings: both ArduPilot name generations, units, layers."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from flight import fc_params as fp  # noqa: E402


def vehicle(new=True, **over):
    """A parameter table like one generation of ArduCopter defaults."""
    if new:
        P = {"MAV_SYSID": 1, "MAV_GCS_SYSID": 255, "RTL_ALT_M": 15, "WP_SPD": 10, "WP_SPD_UP": 2.5,
             "WP_SPD_DN": 1.5, "LAND_SPD_MS": 0.5, "LAND_SPD_HIGH_MS": 0, "LAND_ALT_LOW_M": 10,
             "RTL_ALT_FINAL_M": 0, "ARMING_SKIPCHK": 0}
    else:
        P = {"SYSID_THISMAV": 1, "SYSID_MYGCS": 255, "RTL_ALT": 1500, "WPNAV_SPEED": 1000,
             "WPNAV_SPEED_UP": 250, "WPNAV_SPEED_DN": 150, "LAND_SPEED": 50, "LAND_SPEED_HIGH": 0,
             "LAND_ALT_LOW": 1000, "RTL_ALT_FINAL": 0, "ARMING_CHECK": 1}
    P.update({"FS_GCS_ENABLE": 0, "FS_GCS_TIMEOUT": 5, "FS_THR_ENABLE": 1, "BATT_MONITOR": 4,
              "BATT_FS_LOW_ACT": 0, "BATT_FS_CRT_ACT": 0, "FS_EKF_ACTION": 1, "FS_CRASH_CHECK": 1,
              "FS_VIBE_ENABLE": 1, "FENCE_ENABLE": 0, "FENCE_TYPE": 7, "FENCE_ACTION": 1,
              "FENCE_ALT_MAX": 100, "FENCE_MARGIN": 2, "SERVO9_FUNCTION": 0, "SERVO9_MIN": 1100,
              "SERVO9_MAX": 1900, "SERVO9_TRIM": 1500, "SERIAL1_PROTOCOL": 2, "SERIAL2_PROTOCOL": 2,
              "SERIAL2_BAUD": 57, "INS_ACCOFFS_X": 0.01, "COMPASS_OFS_X": 5, "FRAME_CLASS": 1,
              "BATT_CAPACITY": 3300, "BATT_LOW_MAH": 0, "BATT_LOW_VOLT": 10.5, "BATT_CRT_VOLT": 0})
    P.update(over)
    return P


class TestFcParams(unittest.TestCase):
    def test_layers_match_the_traffic_manager(self):
        self.assertEqual([fp.layer_alt(i) for i in range(3)],
                         [config.SCOUT_ALT - config.ALT_LAYER_STEP, config.SCOUT_ALT,
                          config.SCOUT_ALT + config.ALT_LAYER_STEP])

    def test_new_names_and_metres(self):
        rows = {r.key: r for r in fp.compare(fp.settings_for(2, cells=6, capacity_mah=6000), vehicle())}
        self.assertEqual(rows["rtl_alt"].param, "RTL_ALT_M")
        self.assertAlmostEqual(rows["rtl_alt"].want, 43.0)
        self.assertEqual(rows["sysid"].status, "differs")       # D3 must be 3
        self.assertEqual(rows["gcs_sysid"].want, fp.BRAIN_SYSID)
        self.assertEqual(rows["arming_check"].status, "n/a")

    def test_old_names_and_centimetres(self):
        rows = {r.key: r for r in fp.compare(fp.settings_for(0, cells=6, capacity_mah=6000),
                                             vehicle(new=False))}
        self.assertEqual(rows["rtl_alt"].param, "RTL_ALT")
        self.assertAlmostEqual(rows["rtl_alt"].want, 3700)
        self.assertEqual(rows["wp_speed"].status, "ok")         # 1000 cm/s == 10 m/s
        self.assertAlmostEqual(rows["land_speed_high"].want, 200)
        self.assertEqual(rows["gcs_sysid"].param, "SYSID_MYGCS")
        self.assertEqual(rows["arming_skip"].status, "n/a")

    def test_battery_from_cells(self):
        rows = {r.key: r for r in fp.compare(fp.settings_for(0, cells=6, capacity_mah=6000), vehicle())}
        self.assertAlmostEqual(rows["batt_low_volt"].want, 21.0)
        self.assertAlmostEqual(rows["batt_crt_volt"].want, 19.8)
        self.assertEqual(rows["batt_low_mah"].want, 1500)
        # without a fleet file the voltage is only checked
        rows = {r.key: r for r in fp.compare(fp.settings_for(0), vehicle(BATT_LOW_VOLT=0))}
        self.assertEqual(rows["batt_low_volt"].status, "check-failed")

    def test_uncalibrated_vehicle_is_flagged(self):
        rows = {r.key: r for r in fp.compare(fp.settings_for(0), vehicle(INS_ACCOFFS_X=0, COMPASS_OFS_X=0))}
        self.assertEqual(rows["accel_cal"].status, "check-failed")
        self.assertEqual(rows["compass_cal"].status, "check-failed")
        self.assertNotIn(("INS_ACCOFFS_X", None), fp.to_write(list(rows.values())))

    def test_write_list_is_only_differences(self):
        good = vehicle()
        rows = fp.compare(fp.settings_for(0, cells=3, capacity_mah=3300), good)
        todo = dict(fp.to_write(rows))
        self.assertEqual(todo["FS_GCS_ENABLE"], 1)
        self.assertEqual(todo["MAV_GCS_SYSID"], fp.BRAIN_SYSID)
        self.assertNotIn("WP_SPD", todo)
        for name, v in todo.items():
            good[name] = v
        self.assertEqual(fp.to_write(fp.compare(fp.settings_for(0, cells=3, capacity_mah=3300), good)), [])

    def test_param_files_both_generations(self):
        from tools import fc_setup
        with tempfile.TemporaryDirectory() as d:
            for gen in ("old", "new"):
                for p in fc_setup.export(d, gen, ["D1", "D2", "D3"]):
                    with open(p) as f:
                        text = f.read()
                    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
                    names = {l.split(",")[0] for l in lines}
                    self.assertTrue(all("," in l for l in lines))
                    if gen == "old":
                        self.assertIn("SYSID_MYGCS", names)
                        self.assertIn("ARMING_CHECK", names)
                        self.assertNotIn("ARMING_SKIPCHK", names)
                    else:
                        self.assertIn("MAV_GCS_SYSID", names)
                        self.assertNotIn("ARMING_CHECK", names)
            with open(os.path.join(d, "D3_old.param")) as f:
                d3 = f.read()
            self.assertIn("RTL_ALT,4300", d3)
            self.assertIn("SYSID_THISMAV,3", d3)


if __name__ == "__main__":
    unittest.main()
