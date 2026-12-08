"""v2: traffic manager (CPA, right of way, pad slots) and the swarm protocol."""

import math
import unittest

import config
import scenarios
from swarm import Swarm
from sim.world import World, Drone, Survivor
from brain.traffic import TrafficManager, cpa, pad_slots, priority
from brain.protocol import Envelope, Node, split_stream, by_priority, MAX_RETRIES, RETRY_S


class TestCPA(unittest.TestCase):
    def test_head_on(self):
        t, d = cpa(0, 0, 10, 0, 100, 0, -10, 0, horizon=10)
        self.assertAlmostEqual(t, 5.0)
        self.assertAlmostEqual(d, 0.0)

    def test_parallel_never_closer(self):
        t, d = cpa(0, 0, 5, 0, 0, 30, 5, 0)
        self.assertAlmostEqual(d, 30.0)

    def test_diverging_cpa_is_now(self):
        t, d = cpa(0, 0, -5, 0, 10, 0, 5, 0)
        self.assertEqual(t, 0.0)
        self.assertAlmostEqual(d, 10.0)


def two_drones(state_a="SWEEP", state_b="SWEEP"):
    a = Drone(id="D1", name="", x=100, y=150, state=state_a)
    b = Drone(id="D2", name="", x=160, y=150, state=state_b)
    a.vx, b.vx = 10.0, -10.0
    return World([Survivor("GT1", 10, 10)], [a, b]), a, b


class TestTrafficManager(unittest.TestCase):
    def test_conflict_makes_lower_priority_yield(self):
        w, a, b = two_drones("SWEEP", "DELIVER")          # D2 delivering outranks D1 searching
        orders = TrafficManager(w.drones).step(w)
        self.assertIn("D1", orders)
        self.assertNotIn("D2", orders)

    def test_sidestep_when_the_other_flies_at_you(self):
        w, a, b = two_drones()
        a.vx = 0.0                                       # D1 hovering in D2's path
        tm = TrafficManager(w.drones)
        orders = tm.step(w)
        yielder = "D2" if "D2" in orders else "D1"
        self.assertEqual(len(orders), 1)
        if yielder == "D1":
            self.assertEqual(orders["D1"][0], "SIDESTEP")

    def test_drop_and_cruise_are_vertically_separated(self):
        w, a, b = two_drones("DROP", "SWEEP")
        self.assertEqual(TrafficManager(w.drones).step(w), {})

    def test_pad_slots_fit_inside_the_12ft_pad(self):
        for n in (2, 3, 4):
            for (x, y) in pad_slots(n):
                self.assertLessEqual(abs(x - config.HOME[0]), config.PAD_SIZE_M / 2)
                self.assertLessEqual(abs(y - config.HOME[1]), config.PAD_SIZE_M / 2)
            pts = pad_slots(n)
            gaps = [math.dist(p, q) for i, p in enumerate(pts) for q in pts[i + 1:]]
            self.assertGreater(min(gaps), 1.5)

    def test_one_drone_at_a_time_on_the_pad(self):
        w, a, b = two_drones("RTH", "RTH")
        tm = TrafficManager(w.drones)
        tm.step(w)
        cleared = [d.id for d in w.drones if d.landing_cleared]
        self.assertEqual(len(cleared), 1)
        self.assertEqual(priority(next(d for d in w.drones if d.landing_cleared)), 0)

    def test_whole_missions_keep_separation_and_land_on_the_pad(self):
        for name in ("dense", "decoys", "comms_loss"):
            w, kills = scenarios.build(name, seed=4)
            s = Swarm(w, kill_events=kills)
            while not s.ended and w.t < config.MAX_TIME:
                s.step(config.DT)
            m = s.metrics()
            self.assertGreaterEqual(m["traffic"]["min_separation_m"], config.SEPARATION_MIN - 0.5, name)
            self.assertEqual(m["score_detail"]["landed_outside"], 0, name)
            self.assertEqual(m["drones_alive"], 3, name)


class TestProtocol(unittest.TestCase):
    def test_roundtrip_and_crc(self):
        e = Envelope(kind="AWARD", src="D2", dst="ALL", seq=77, epoch=3, t=12.345,
                     payload={"task": "S4", "to": "D2"})
        f = e.encode()
        d = Envelope.decode(f)
        self.assertEqual((d.kind, d.src, d.seq, d.epoch, d.payload, d.ack_req),
                         ("AWARD", "D2", 77, 3, {"task": "S4", "to": "D2"}, True))
        self.assertAlmostEqual(d.t, 12.345, places=3)
        bad = bytearray(f)
        bad[-6] ^= 0xFF
        with self.assertRaises(ValueError):
            Envelope.decode(bytes(bad))

    def test_stream_reassembly_skips_garbage(self):
        a = Envelope(kind="HB", src="D1", seq=1, payload={"b": 80}).encode()
        b = Envelope(kind="SIGHT", src="D3", seq=9, payload={"x": 1}).encode()
        stream = b"\x00\xff" + a + b"junk" + b[:10]
        frames, rest = split_stream(stream)
        self.assertEqual(len(frames), 1)
        frames2, rest2 = split_stream(rest + b[10:])
        self.assertEqual([Envelope.decode(x).kind for x in frames + frames2], ["HB", "SIGHT"])
        self.assertEqual(rest2, b"")

    def test_duplicates_expiry_and_stale_epochs_are_dropped(self):
        rx = Node("D1")
        tx = Node("D2")
        e = tx.make("SIGHT", {"x": 1}, now=10.0)
        self.assertTrue(rx.accept(e, 10.1)[0])
        self.assertFalse(rx.accept(e, 10.2)[0])                     # duplicate
        old = tx.make("HB", {}, now=0.0)
        self.assertFalse(rx.accept(old, 10.0)[0])                   # 3 s TTL, 10 s old
        rx.epoch = 5
        award = tx.make("AWARD", {"task": "S1"}, now=10.0)          # tx still on epoch 0
        ok, ack = rx.accept(award, 10.0)
        self.assertFalse(ok)
        self.assertIsNotNone(ack)                                   # still acknowledged

    def test_ack_stops_retries_and_unacked_gives_up(self):
        tx, rx = Node("D2"), Node("D1")
        e = tx.make("DROP", {"task": "S1"}, dst="D1", now=0.0)
        self.assertEqual(tx.due_retries(RETRY_S + 0.01), [e])       # resent, same seq
        ok, ack = rx.accept(e, 0.5)
        tx.accept(ack, 0.6)
        self.assertEqual(tx.due_retries(5.0), [])
        lost = tx.make("CMD", {"cmd": "RECALL"}, dst="D1", now=0.0)
        sent = sum(len(tx.due_retries(k * RETRY_S + 0.01)) for k in range(1, 20))
        self.assertEqual(sent, MAX_RETRIES)
        self.assertEqual(tx.stats["failed"], 1)

    def test_abort_jumps_the_queue(self):
        n = Node("GCS")
        q = [n.make("SYNC", now=1.0), n.make("HB", now=1.1), n.make("CMD", {"c": "ABORT"}, now=1.2)]
        self.assertEqual(by_priority(q)[0].kind, "CMD")


if __name__ == "__main__":
    unittest.main()
