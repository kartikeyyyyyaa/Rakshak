"""v2: rakshak-ml perception link (UDP schema v1), perception health, feasibility."""

import json
import socket
import time
import unittest

import config
from brain.camera import DronePose
from brain.coverage import CoverageLedger
from brain import executor, feasibility as F
from brain.registry import SurvivorRegistry
from flight.perception_link import PerceptionLink, make_perceive
from sim.world import World, Drone, Survivor


class FakeClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def det_msg(frame=1, t=100.0, dets=(), drone="D1", role="scout"):
    """A message exactly as rakshak_ml.runtime.schema.detections_msg builds it."""
    return {"v": 1, "type": "detections", "drone": drone, "role": role, "frame": frame,
            "t_exposure": t, "img_w": 2304, "img_h": 1296, "gsd_cm": 2.25,
            "model": "rakshak_person@1a2b3c4d", "conf_threshold": 0.3,
            "detections": [{"cx": cx, "cy": cy, "w": 20.0, "h": 60.0, "conf": 0.8, "cls": 0,
                            "tile": k} for k, (cx, cy) in enumerate(dets)],
            "timing_ms": {"total": 120.0}}


class TestPerceptionLink(unittest.TestCase):
    def setUp(self):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", 0))
        self.port = self.rx.getsockname()[1]
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.clock = FakeClock()
        self.pose = DronePose(100.0, 200.0, 40.0)
        self.link = PerceptionLink("D1", pose_at=lambda t: self.pose if t >= 0 else None,
                                   sock=self.rx, clock=self.clock, height_port=self.port)

    def tearDown(self):
        self.link.close()
        self.tx.close()

    def send(self, msg):
        self.tx.sendto((json.dumps(msg) + "\n").encode(), ("127.0.0.1", self.port))
        time.sleep(0.02)

    def test_boxes_become_world_fixes_with_provenance(self):
        # image centre = right below the drone; 444 px right at 2.25 cm/px = 10 m east
        self.send(det_msg(dets=[(1152, 648), (1152 + 444.4, 648)]))
        fixes = self.link.poll()
        self.assertEqual(len(fixes), 2)
        self.assertAlmostEqual(fixes[0].x, 100.0, delta=0.05)
        self.assertAlmostEqual(fixes[0].y, 200.0, delta=0.05)
        self.assertAlmostEqual(fixes[1].x, 110.0, delta=0.1)
        self.assertEqual(fixes[0].drone_id, "D1")
        self.assertIn("rakshak_person@1a2b3c4d", fixes[0].evidence)
        self.assertTrue(self.link.healthy)

    def test_only_person_class_boxes_become_survivors(self):
        # a multi-class model (SeaDronesSee: swimmer/boat/jetski...) must not turn a boat into a person
        msg = det_msg(dets=[(1152, 648), (1300, 700)])
        msg["detections"][1]["cls"] = 1
        self.send(msg)
        fixes = self.link.poll()
        self.assertEqual(len(fixes), 1)
        self.assertEqual(self.link.stats.get("other_class"), 1)

    def test_frame_without_pose_is_dropped_not_guessed(self):
        self.send(det_msg(t=-1.0, dets=[(1000, 600)]))
        self.assertEqual(self.link.poll(), [])
        self.assertEqual(self.link.stats["no_pose"], 1)

    def test_silence_or_failed_status_means_perception_down(self):
        self.send(det_msg(dets=[]))
        self.link.poll()
        self.assertTrue(self.link.healthy)
        self.clock.t += config.PERCEPTION_TIMEOUT + 0.1
        self.assertFalse(self.link.healthy)                    # silence != nobody there
        self.send({"v": 1, "type": "status", "drone": "D1", "role": "scout",
                   "state": "failed", "reason": "camera unplugged"})
        self.link.poll()
        self.assertFalse(self.link.healthy)

    def test_wrong_schema_and_other_drones_are_ignored(self):
        self.send({"v": 2, "type": "detections"})
        self.send(det_msg(drone="D9", dets=[(1000, 600)]))
        self.assertEqual(self.link.poll(), [])
        self.assertEqual(self.link.stats["bad"], 1)

    def test_confirm_stage_frames_answer_the_confirm_look(self):
        self.send(det_msg(role="confirm", dets=[(1152 + 100, 648)]))
        self.assertEqual(self.link.poll(), [])                # confirm frames are not scout fixes

        class T:
            x, y = 101.0, 200.0
        present, fix = self.link.confirm(T)
        self.assertTrue(present)
        self.assertAlmostEqual(fix[0], 102.25, delta=0.1)

    def test_blind_drone_does_not_mark_coverage(self):
        d = Drone(id="D1", name="", x=150, y=150)
        w = World([Survivor("GT1", 10, 10)], [d])
        cov = CoverageLedger()
        perceive = make_perceive({"D1": self.link})            # nothing received -> unhealthy
        perceive(w, d)
        self.assertFalse(d.perception_ok)
        executor.step(d, w, SurvivorRegistry(), cov, config.DT)
        self.assertEqual(cov.fraction(), 0.0)


class TestFeasibility(unittest.TestCase):
    def test_footprint_matches_the_rakshak_ml_gsd(self):
        w, l, gsd = F.camera_footprint(40.0)
        self.assertAlmostEqual(gsd * 100, 2.25, delta=0.01)     # rakshak-ml trains at 2.25 cm/px
        self.assertAlmostEqual(w, 51.95, delta=0.1)
        self.assertLess(l, w)

    def test_mass_limit_and_twr_verdicts(self):
        comp = [{"name": "x", "mass_g": 13_000}]
        fleet = {"drones": [{"id": f"D{i}", "kits": 5, "components": comp,
                             "propulsion": {"n_motors": 4, "prop_in": 11,
                                            "max_thrust_g_per_motor": 2000},
                             "battery": {"cells": 6, "capacity_mah": 6000}} for i in (1, 2)]}
        hw = F.hardware_report(fleet)
        levels = [v[0] for v in hw["verdicts"]]
        self.assertIn("FAIL", levels)                             # 2 x 14 kg > 25 kg, T/W < 2
        self.assertTrue(any("25.0 kg" in v[1] for v in hw["verdicts"] if v[0] == "FAIL"))

    def test_example_fleet_fits_the_rules(self):
        hw = F.hardware_report(F.example_fleet())
        self.assertLessEqual(hw["fleet_mass_kg"], config.FLEET_MASS_MAX_KG)
        cov = F.coverage_report(100_000, n_drones=2)
        self.assertLess(cov["total_min"], 30)
        self.assertEqual(cov["gsd_cm"], 2.25)

    def test_slow_perception_lowers_detection_probability(self):
        fast = F.coverage_report(100_000, fps=3.0, speed=12)
        slow = F.coverage_report(100_000, fps=0.3, speed=12)
        self.assertGreater(fast["p_detect_per_pass"], slow["p_detect_per_pass"])


if __name__ == "__main__":
    unittest.main()
