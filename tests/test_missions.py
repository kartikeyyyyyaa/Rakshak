"""End to end: whole missions in the sim, and on the fake flight controller."""

import unittest

import config
import scenarios
from swarm import Swarm


def fly(name, seed=0, script=None):
    w, kills = scenarios.build(name, seed=seed)
    s = Swarm(w, kill_events=kills)
    script = list(script or [])
    while not s.ended and w.t < config.MAX_TIME:
        for (t, fn) in list(script):
            if w.t >= t:
                fn(s)
                script.remove((t, fn))
        s.step(config.DT)
    return s


class TestSimMissions(unittest.TestCase):
    def test_calm_mission_rescues_everyone_once(self):
        m = fly("calm").metrics()
        self.assertEqual(m["outcome"], "success")
        self.assertEqual(m["rescued"], m["total"])
        self.assertEqual(m["double_deliveries"], 0)

    def test_drone_loss_is_detected_by_peers_and_replanned(self):
        s = fly("drone_loss")
        m = s.metrics()
        self.assertEqual(m["outcome"], "success")
        self.assertEqual(m["drones_alive"], 2)
        log = s.mesh.log
        kill_t = scenarios.SCENARIOS["drone_loss"]["kills"][0][0]
        lost = [x for x in log if x[3] == "LOST"]
        self.assertEqual(len(lost), 1)
        self.assertGreaterEqual(lost[0][0], kill_t + config.LOSS_TIMEOUT - config.HB_PERIOD)
        self.assertTrue(any(x[3] == "PLAN" and x[0] >= lost[0][0] and "D2" in x[4] for x in log))

    def test_comms_loss_still_completes_on_the_mesh(self):
        s = fly("comms_loss")
        self.assertEqual(s.metrics()["outcome"], "success")
        self.assertTrue(any(x[3] == "LINK" for x in s.mesh.log))
        self.assertTrue(all(x[6] == 0 for x in s.mesh.log))   # nothing reached the GCS

    def test_recall_ends_the_mission_with_everyone_home(self):
        s = fly("calm", script=[(10.0, lambda sw: sw.recall())])
        self.assertTrue(all(d.state in ("LANDED", "DEAD") for d in s.world.drones))
        self.assertTrue(any(x[3] == "CMD" for x in s.mesh.log))

    def test_same_seed_same_mission(self):
        self.assertEqual(fly("dense", seed=2).metrics(), fly("dense", seed=2).metrics())


class TestFakeFleet(unittest.TestCase):
    def test_hardware_path_delivers_one_kit_per_person(self):
        from flight.fake_fc import FakeFlightController, SyntheticSensor
        from flight.linked_world import LinkedWorld
        # v2 drops descend to the confirm and release heights, so give the fake
        # fleet a less compressed battery (still far below real endurance)
        fc = FakeFlightController(batt_mult=0.4)
        sensor = SyntheticSensor(n=6, seed=0)
        world = LinkedWorld(fc, batt_mult=0.4)
        swarm = Swarm(world, perceive=sensor)
        for d in world.drones:
            fc.arm_and_takeoff(d.id, config.ALT_NOMINAL)
        while not all(fc.telemetry(d.id).alt >= 0.9 * config.ALT_NOMINAL for d in world.drones):
            fc.poll()
        world.sync()
        prev = {d.id: (d.state, d.kits) for d in world.drones}
        while not swarm.ended and world.t < config.MAX_TIME:
            fc.poll()
            world.sync()
            swarm.step(config.DT)
            for d in world.drones:
                st0, k0 = prev[d.id]
                if d.kits < k0:
                    fc.release_payload(d.id)
                    sensor.serve_near(d.x, d.y)
                if d.state != st0 and d.state in ("LANDED", "DEAD"):
                    fc.land(d.id)
                prev[d.id] = (d.state, d.kits)
        releases = sum(v.releases for v in fc.v.values())
        self.assertEqual(swarm.outcome, "complete")
        self.assertEqual(sum(sensor.served), 6)
        self.assertEqual(releases, 6)


if __name__ == "__main__":
    unittest.main()
