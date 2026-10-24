"""Phases 3-4 plus the mesh: coverage, allocation, safety, failsafes, heartbeats."""

import unittest

import config
from sim.world import World, Drone, Survivor
from brain.coverage import CoverageLedger
from brain.registry import SurvivorRegistry, Track
from brain import allocator, safety
from brain.failsafes import FailsafeMonitor
from brain.mesh import MeshBus


def world(n=3, **kw):
    drones = [Drone(id=f"D{i+1}", name=f"Drone {i+1}", x=100 + 40 * i, y=150) for i in range(n)]
    return World([Survivor("GT1", 50, 50)], drones, **kw)


class TestCoverage(unittest.TestCase):
    def test_partition_splits_evenly(self):
        w = world()
        CoverageLedger().partition(w.drones)
        self.assertEqual([d.band for d in w.drones], [(0, 1/3), (1/3, 2/3), (2/3, 1)])

    def test_route_is_a_serpentine_inside_the_band(self):
        w = world()
        cov = CoverageLedger()
        cov.partition(w.drones)
        d = w.drones[0]
        cov.plan_route(d, 34.0)
        xs = {round(x, 3) for (x, _) in d.route}
        self.assertTrue(all(0 <= x <= config.WORLD_W / 3 for x in xs))
        ys = [y for (_, y) in d.route]
        # each lane runs full height, and consecutive lanes alternate direction
        self.assertNotEqual(ys[0] < ys[1], ys[2] < ys[3])

    def test_mark_counts_new_cells_per_drone(self):
        cov = CoverageLedger()
        n = cov.mark(100, 100, 30, who="D1")
        self.assertGreater(n, 0)
        self.assertEqual(cov.mark(100, 100, 30, who="D1"), 0)      # already swept
        self.assertEqual(cov.take_new("D1"), n)
        self.assertEqual(cov.take_new("D1"), 0)


class TestAllocator(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.reg = SurvivorRegistry()
        self.t = Track("S1", 150, 150, 1.0, 1.0, hits=5)
        self.reg.tracks = [self.t]

    def test_nearest_capable_drone_wins_and_bids_go_on_the_air(self):
        mesh = MeshBus(self.w)
        allocator.allocate(self.reg, self.w.drones, self.w, mesh=mesh)
        self.assertEqual(self.t.assigned, "D2")               # D2 sits at x=140
        self.assertEqual(self.w.drones[1].queue, ["S1"])
        kinds = [m[3] for m in mesh.log]
        self.assertEqual(kinds.count("BID"), 3)
        self.assertEqual(kinds.count("AWARD"), 1)

    def test_drone_without_kits_or_battery_cannot_win(self):
        self.w.drones[1].kits = 0
        self.w.drones[2].battery = 5.0
        allocator.allocate(self.reg, self.w.drones, self.w)
        self.assertEqual(self.t.assigned, "D1")

    def test_queue_is_ordered_nearest_first(self):
        far = Track("S2", 300, 20, 1.0, 1.0, hits=5)
        near = Track("S3", 110, 145, 1.0, 1.0, hits=5)
        self.reg.tracks = [far, near]
        d = self.w.drones[0]
        for other in self.w.drones[1:]:
            other.kits = 0
        allocator.allocate(self.reg, self.w.drones, self.w)
        self.assertEqual(d.queue, ["S3", "S2"])


class TestSafetyAndFailsafes(unittest.TestCase):
    def test_low_battery_forces_return_home(self):
        w = world()
        d = w.drones[0]
        d.battery = w.battery_to_home(d) + config.RESERVE - 1
        self.assertTrue(safety.supervise(d, w))
        self.assertEqual(d.state, "RTH")
        self.assertIn("LOW BATTERY", d.failsafe)

    def test_geofence_breach_forces_return_home(self):
        w = world()
        d = w.drones[0]
        d.x = 1.0
        safety.supervise(d, w)
        self.assertEqual(d.state, "RTH")
        self.assertIn("GEOFENCE", d.failsafe)

    def test_empty_battery_loses_the_drone(self):
        w = world()
        d = w.drones[0]
        d.battery = 0
        self.assertFalse(safety.supervise(d, w))
        self.assertEqual(d.state, "DEAD")

    def test_abort_and_recall_bring_everyone_home(self):
        for cmd in ("abort", "recall"):
            w = world()
            getattr(FailsafeMonitor(), cmd)(w)
            self.assertTrue(all(d.state == "RTH" for d in w.drones))
            self.assertTrue(all(cmd.upper() in d.failsafe for d in w.drones))

    def test_link_loss_latches_after_timeout(self):
        w = world()
        mon = FailsafeMonitor()
        w.comms = False
        while w.t < config.LINK_TIMEOUT - 0.5:
            w.t += 0.1
            mon.step(w)
        self.assertFalse(mon.link_latched)
        w.t += 1.0
        mon.step(w)
        self.assertTrue(mon.link_latched)

    def test_separation_pushes_drones_apart(self):
        w = world()
        a, b = w.drones[0], w.drones[1]
        b.x, b.y = a.x + 2, a.y
        FailsafeMonitor().step(w)
        self.assertGreater(b.x - a.x, 2)


class TestMesh(unittest.TestCase):
    def test_heartbeats_and_loss_detection(self):
        w = world()
        mesh = MeshBus(w)
        for _ in range(30):                     # 3 s
            w.t += 0.1
            mesh.tick()
        hb = [m for m in mesh.log if m[3] == "HB"]
        self.assertTrue(8 <= len(hb) <= 10)      # ~1 Hz x 3 drones x 3 s
        self.assertEqual(mesh.lost, set())
        w.drones[0].state = "DEAD"               # leader dies silently
        died_at = w.t
        lost_at = None
        for _ in range(40):
            w.t += 0.1
            if "D1" in mesh.tick():
                lost_at = w.t
        self.assertIsNotNone(lost_at)
        self.assertLessEqual(lost_at - died_at, config.LOSS_TIMEOUT + config.HB_PERIOD + 0.2)
        self.assertEqual(mesh.leader, "D2")
        kinds = [m[3] for m in mesh.log]
        self.assertIn("LOST", kinds)
        self.assertIn("LEADER", kinds)


if __name__ == "__main__":
    unittest.main()
