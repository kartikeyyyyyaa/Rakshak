"""Magazine switch feedback and live-video forwarding from the drone agent."""

import os
import socket
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import scenarios  # noqa: E402
from flight import fix_wire  # noqa: E402
from flight.agent_link import AgentLink  # noqa: E402
from flight.drone_agent import PreviewForward  # noqa: E402
from flight.geo import ArenaFrame  # noqa: E402
from swarm import Swarm  # noqa: E402


def run(world_tweak):
    world, _ = scenarios.build("dense", seed=3)
    world_tweak(world)
    sw = Swarm(world)
    while not sw.ended and world.t < config.MAX_TIME:
        sw.step(config.DT)
    return world, sw


class TestBaySwitch(unittest.TestCase):
    def test_status_carries_bay_count_and_old_agents_still_decode(self):
        m = fix_wire.decode(fix_wire.encode_status(1, 7, 0, "ok", 10, "x@abcd1234", bay=3, video=99))
        self.assertEqual((m["bay"], m["video"]), (3, 99))
        m = fix_wire.decode(fix_wire.encode_status(1, 7, 0, "ok", 10, "x@abcd1234"))
        self.assertIsNone(m["bay"])
        old = fix_wire.encode_status(1, 7, 0, "ok", 10, "x@abcd1234")[:17 + 13]   # v1 length
        m = fix_wire.decode(old)
        self.assertEqual((m["state"], m["bay"], m["video"]), ("ok", None, None))

    def test_agent_link_exposes_bay(self):
        box = [[fix_wire.encode_status(1, 0, 0, "ok", 1, "m@1", bay=2)]]
        link = AgentLink("D1", ArenaFrame(23.2, 77.4), inbox=lambda: box.pop() if box else [])
        link.poll()
        self.assertEqual(link.bay, 2)

    def test_switch_counting_every_kit_means_normal_deliveries(self):
        start = {}

        def tweak(w):
            for d in w.drones:
                start[d.id] = d.kits
            # a pulse per kit that left: count = kits used so far
            w.bay_count = lambda d: start[d.id] - d.kits
        world, sw = run(tweak)
        m = sw.metrics()
        self.assertGreater(m["delivered"], 0)
        self.assertFalse(any("switch saw no kit" in e[2] for e in world.events))

    def test_switch_that_never_moves_is_treated_as_a_jam(self):
        def tweak(w):
            w.bay_count = lambda d: 0                 # kit never passes the switch
        world, sw = run(tweak)
        self.assertTrue(any("switch saw no kit" in e[2] for e in world.events))
        self.assertTrue(any("bay jammed" in e[2] for e in world.events))
        self.assertEqual(sw.metrics()["delivered"], 0)      # no jammed kit counted as delivered


class TestVideoForward(unittest.TestCase):
    def test_newest_frame_forwarded_rate_limited(self):
        gcs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        gcs.bind(("127.0.0.1", 0))
        gcs.settimeout(1.0)
        src = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        src.bind(("127.0.0.1", 0))
        fwd = PreviewForward(None, gcs.getsockname(), max_fps=5.0, sock=src)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for k in range(3):
            tx.sendto(b"\xff\xd8frame%d" % k, src.getsockname())
        tx.sendto(b"not a jpeg", src.getsockname())
        time.sleep(0.05)
        fwd.pump(now=10.0)
        self.assertEqual(gcs.recvfrom(65535)[0], b"\xff\xd8frame2")      # newest only
        tx.sendto(b"\xff\xd8frame3", src.getsockname())
        time.sleep(0.05)
        fwd.pump(now=10.05)                                              # too soon: held
        self.assertEqual(fwd.stats["forwarded"], 1)
        fwd.pump(now=10.3)                                               # held frame goes out
        self.assertEqual(gcs.recvfrom(65535)[0], b"\xff\xd8frame3")
        self.assertEqual(fwd.stats["forwarded"], 2)
        for s in (gcs, tx):
            s.close()
        fwd.close()


if __name__ == "__main__":
    unittest.main()
