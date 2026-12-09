"""v2: task leases expire when a drone stalls; mesh resyncs after a partition."""

import unittest

import config
import scenarios
from brain import allocator
from brain.geolocation import Fix
from brain.registry import SurvivorRegistry
from sim.world import World, Survivor
from swarm import Swarm


def confirmed_track(reg, x, y):
    for _ in range(config.CONFIRM_HITS):
        reg.update([Fix(x, y, 1.0, 1.0, 0.0, 0.9, drone_id="D1", t=0.0)])
    return reg.tracks[0]


class TestLeases(unittest.TestCase):
    def setUp(self):
        self.drones = scenarios.make_drones(2)
        self.world = World([Survivor("GT1", 100.0, 100.0)], self.drones, wind=0.0)
        self.reg = SurvivorRegistry()
        self.t = confirmed_track(self.reg, 100.0, 100.0)
        for d in self.drones:
            d.state = "SWEEP"
        self.drones[0].x, self.drones[0].y = 110.0, 110.0      # D1 nearest
        self.drones[1].x, self.drones[1].y = 250.0, 250.0

    def test_award_sets_a_lease_that_covers_the_trip(self):
        allocator.allocate(self.reg, self.drones, self.world)
        self.assertEqual(self.t.assigned, self.drones[0].id)
        self.assertEqual(self.t.status, "LEASED")
        self.assertGreaterEqual(self.t.lease_until, config.LEASE_BASE_S)

    def test_stalled_drone_loses_the_survivor_to_the_next_drone(self):
        d1, d2 = self.drones
        allocator.allocate(self.reg, self.drones, self.world)
        self.world.t = self.t.lease_until + 1.0          # D1 never got there
        allocator.expire_leases(self.reg, self.drones, self.world)
        self.assertIsNone(self.t.assigned)
        self.assertNotIn(self.t.id, d1.queue)
        self.assertEqual(self.t.status, "CONFIRMED")
        allocator.allocate(self.reg, self.drones, self.world)
        self.assertEqual(self.t.assigned, d2.id, "D1 is in cool-down, D2 takes it")

    def test_lease_is_renewed_while_low_over_the_survivor(self):
        d1 = self.drones[0]
        allocator.allocate(self.reg, self.drones, self.world)
        d1.state = "DROP"
        self.world.t = self.t.lease_until + 1.0
        allocator.expire_leases(self.reg, self.drones, self.world)
        self.assertEqual(self.t.assigned, d1.id)


class TestPartitionResync(unittest.TestCase):
    def test_comms_loss_rejoins_without_double_kits(self):
        for seed in range(4):
            w, kills = scenarios.build("comms_loss", seed=seed)
            s = Swarm(w, kill_events=kills)
            while not s.ended and w.t < config.MAX_TIME:
                s.step(config.DT)
            m = s.metrics()
            self.assertEqual(m["double_deliveries"], 0, f"seed {seed}")
            self.assertEqual(m["rescued"], m["total"], f"seed {seed}")


if __name__ == "__main__":
    unittest.main()


class TestLedgerResync(unittest.TestCase):
    """Two halves of the swarm fly apart for a while, then hear each other again."""

    def setUp(self):
        from brain.resync import Ledger
        self.a, self.b = Ledger("D1"), Ledger("D2")
        for L in (self.a, self.b):
            L.see("S1", 10, 10, 1.0)
            L.sweep({(0, 0), (0, 1)})

    def test_partitioned_work_is_merged_both_ways(self):
        from brain.resync import resync
        self.a.see("S2", 50, 50, 0.8)          # only side A saw S2
        self.a.sweep({(5, 5)})
        self.b.see("S3", 90, 20, 0.9)          # only side B saw S3
        self.b.delivered("S1")                 # and B kitted S1
        resync(self.a, self.b)
        for L in (self.a, self.b):
            self.assertEqual(set(L.tracks), {"S1", "S2", "S3"})
            self.assertTrue(L.tracks["S1"]["delivered"], "delivered is sticky")
            self.assertIn((5, 5), L.cells)
        self.assertEqual(self.a.digest(), dict(self.b.digest(), node="D1"))

    def test_double_claim_is_resolved_and_loser_backs_off(self):
        from brain.resync import resync
        self.a.claim("S1", "D1", t=40.0)
        self.b.claim("S1", "D2", t=35.0)       # D2 claimed earlier
        lost_a, lost_b = resync(self.a, self.b)
        self.assertEqual(lost_a, [("S1", "D1")])
        self.assertEqual(lost_b, [])
        self.assertEqual(self.a.claims["S1"].drone, "D2")

    def test_a_released_kit_beats_an_earlier_award(self):
        from brain.resync import resync
        self.a.claim("S1", "D1", t=40.0)
        self.a.release("S1", "D1", "D1-7")
        self.b.claim("S1", "D2", t=35.0)
        lost_a, lost_b = resync(self.a, self.b)
        self.assertEqual(lost_b, [("S1", "D2")])
        self.assertTrue(self.b.claims["S1"].released)
        self.assertIn("D1-7", self.b.releases)

    def test_resync_is_idempotent(self):
        from brain.resync import resync
        self.a.see("S2", 50, 50, 0.8)
        resync(self.a, self.b)
        d1 = (self.a.digest(), self.b.digest())
        resync(self.a, self.b)
        self.assertEqual(d1, (self.a.digest(), self.b.digest()))

    def test_protocol_carries_digest_and_delta(self):
        from brain.protocol import Node, Envelope
        n = Node("D1")
        env = n.make("DIGEST", self.a.digest(), now=1.0)
        back = Envelope.decode(env.encode())
        self.assertEqual(back.kind, "DIGEST")
        self.assertEqual(back.payload["tracks"]["S1"], [1, 0])
        self.assertTrue(n.make("DELTA", {"tracks": {}}, dst="D2", now=1.0).ack_req)
