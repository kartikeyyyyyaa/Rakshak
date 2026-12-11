"""Drone agent on the Pi -> fixes -> ground brain, with the Pi and ground on different clocks."""

import json
import math
import os
import socket
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from flight import fix_wire  # noqa: E402
from flight.agent_link import AgentLink  # noqa: E402
from flight.drone_agent import DroneAgent, UdpOut  # noqa: E402
from flight.geo import ArenaFrame  # noqa: E402
from flight.perception_link import PerceptionLink  # noqa: E402

HOME = (23.2595745, 77.4116134)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class Msg:
    def __init__(self, kind, **kw):
        self._k = kind
        self.__dict__.update(kw)

    def get_type(self):
        return self._k


def udp_sock():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    return s


def det_msg(t_exp, cx, cy, role="scout", cls=0, conf=0.9, frame=7):
    return json.dumps({"v": 1, "type": "detections", "drone": "D1", "role": role, "frame": frame,
                       "t_exposure": t_exp, "img_w": 2304, "img_h": 1296, "gsd_cm": 2.25,
                       "model": "rakshak_person@1a2b3c4d", "conf_threshold": 0.3,
                       "detections": [{"cx": cx, "cy": cy, "w": 70, "h": 25, "conf": conf,
                                       "cls": cls, "tile": 0}]}).encode()


class TestWire(unittest.TestCase):
    def test_roundtrip_and_tunnel_size(self):
        fixes = [(HOME[0] + i * 1e-5, HOME[1] - i * 1e-5, 0.5, 0.7, -0.1, 0.8) for i in range(10)]
        msgs = fix_wire.encode_fixes(2, "confirm", 65535, 812, 123456, fixes)
        self.assertEqual(len(msgs), 2)                       # 7 + 3
        self.assertTrue(all(len(m) <= fix_wire.TUNNEL_MAX for m in msgs))
        a = fix_wire.decode(msgs[0])
        b = fix_wire.decode(msgs[1])
        self.assertEqual((a["seq"], b["seq"]), (65535, 0))  # wraps
        self.assertEqual(a["role"], "confirm")
        self.assertEqual(len(a["fixes"]) + len(b["fixes"]), 10)
        f = b["fixes"][-1]
        self.assertAlmostEqual(f["lat"], HOME[0] + 9e-5, places=7)
        self.assertAlmostEqual(f["syy"], 0.7, places=2)
        self.assertAlmostEqual(f["conf"], 0.8, places=2)
        st = fix_wire.decode(fix_wire.encode_status(1, 5, 99, "degraded", 1234, "rakshak_person@1a2b3c4d"))
        self.assertEqual((st["kind"], st["state"], st["frames"], st["model"]),
                         ("status", "degraded", 1234, "1a2b3c4d"))
        with self.assertRaises(ValueError):
            fix_wire.decode(b"garbage that is long enough")


class TestAgentEndToEnd(unittest.TestCase):
    def setUp(self):
        # Pi clock is 1000 s ahead of the ground clock: the case that breaks a ground-side projection
        self.pi = Clock(5000.0)
        self.ground = Clock(4000.0)
        self.det_in = udp_sock()
        self.ground_sock = udp_sock()
        gport = self.ground_sock.getsockname()[1]
        self.link = PerceptionLink("D1", pose_at=None, sock=self.det_in, clock=self.pi,
                                   height_port=1)          # height datagrams go nowhere
        self.agent = DroneAgent("D1", 1, UdpOut("127.0.0.1", gport), link=self.link, clock=self.pi,
                                link_latency=0.0)
        self.link.pose_at = self.agent.poses.pose_at
        self.frame = ArenaFrame.from_home(*HOME)               # the mission's arena frame
        self.ground_link = AgentLink("D1", self.frame, sock=self.ground_sock, clock=self.ground)
        self.to_agent = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.agent_addr = self.det_in.getsockname()
        # the drone hovers 40 m above a point 30 m east of home, level, nose north
        self.lat = HOME[0]
        self.lon = HOME[1] + 30 / (6378137.0 * math.cos(math.radians(HOME[0]))) * 180 / math.pi
        for k in range(6):
            self.pi.t = 5000.0 + 0.1 * k
            self.agent.on_mavlink(Msg("GLOBAL_POSITION_INT", lat=int(self.lat * 1e7),
                                      lon=int(self.lon * 1e7), relative_alt=40000))
            self.agent.on_mavlink(Msg("ATTITUDE", roll=0.0, pitch=0.0, yaw=0.0))

    def tearDown(self):
        self.link.close()
        self.agent.out.s.close()
        for s in (self.ground_sock, self.to_agent):
            s.close()

    def _send(self, payload):
        self.to_agent.sendto(payload, self.agent_addr)
        import time
        time.sleep(0.05)
        self.agent.tick()
        time.sleep(0.05)
        return self.ground_link.poll()

    def test_centre_of_frame_lands_under_the_drone_in_mission_coordinates(self):
        fixes = self._send(det_msg(5000.25, 1152, 648))
        self.assertEqual(len(fixes), 1)
        f = fixes[0]
        hx, hy = self.frame.to_local(*HOME)
        self.assertAlmostEqual(f.x - hx, 30.0, delta=0.15)
        self.assertAlmostEqual(f.y - hy, 0.0, delta=0.15)
        self.assertGreater(f.sxx, 0)
        self.assertEqual(f.drone_id, "D1")
        self.assertTrue(self.ground_link.healthy)

    def test_matches_a_direct_projection(self):
        # same box projected by the classic in-process link with the same pose
        ref = self.link._project(json.loads(det_msg(5000.25, 1800, 300)))[0]
        lat, lon = self.agent.frame.to_gps(ref.x, ref.y)
        fixes = self._send(det_msg(5000.25, 1800, 300))
        x, y = self.frame.to_local(lat, lon)
        self.assertAlmostEqual(fixes[0].x, x, delta=0.02)
        self.assertAlmostEqual(fixes[0].y, y, delta=0.02)
        self.assertAlmostEqual(fixes[0].sxx, ref.sxx, delta=0.02 * ref.sxx + 0.01)

    def test_frame_outside_the_pose_buffer_is_dropped_not_guessed(self):
        self.assertEqual(self._send(det_msg(4990.0, 1152, 648)), [])
        self.assertEqual(self.agent.stats["no_pose"], 1)

    def _pose(self, t):
        self.pi.t = t
        self.agent.on_mavlink(Msg("GLOBAL_POSITION_INT", lat=int(self.lat * 1e7),
                                  lon=int(self.lon * 1e7), relative_alt=40000))
        self.agent.on_mavlink(Msg("ATTITUDE", roll=0.0, pitch=0.0, yaw=0.0))

    def test_frame_newer_than_the_last_pose_waits_for_it(self):
        # exposure 5000.6 is after the newest sample (5000.5): held, not dropped
        self.assertEqual(self._send(det_msg(5000.6, 1152, 648)), [])
        self.assertEqual(self.agent.stats["no_pose"], 0)
        self.assertEqual(len(self.agent._waiting), 1)
        self._pose(5000.7)                                   # the bracketing ATTITUDE arrives
        fixes = self._send(det_msg(4990.0, 1152, 648))       # (stale frame in the same tick)
        self.assertEqual(len(fixes), 1)
        hx, _ = self.frame.to_local(*HOME)
        self.assertAlmostEqual(fixes[0].x - hx, 30.0, delta=0.15)
        self.assertEqual(self.agent.stats["no_pose"], 1)     # only the stale one
        self.assertEqual(self.agent._waiting, [])

    def test_held_frame_gives_up_after_max_wait(self):
        self.assertEqual(self._send(det_msg(5000.6, 1152, 648)), [])
        self.pi.t += 0.6                                     # pose stream stalled
        self.agent.tick()
        self.assertEqual(self.agent._waiting, [])
        self.assertEqual(self.agent.stats["no_pose"], 1)

    def test_placed_footage_is_seen_only_over_its_spot(self):
        # TEST MODE (footage_mission): footage placed 15 m north of the drone
        dlat = 15.0 / 6378137.0 * 180 / math.pi
        self.agent.place_footage(self.lat + dlat, self.lon, radius_m=30.0)
        fixes = self._send(det_msg(5000.25, 1152, 648))      # image centre
        self.assertEqual(len(fixes), 1)
        hx, hy = self.frame.to_local(*HOME)
        self.assertAlmostEqual(fixes[0].x - hx, 30.0, delta=0.3)   # under the placed spot,
        self.assertAlmostEqual(fixes[0].y - hy, -15.0, delta=0.3)  # not under the drone
        self.agent.place_footage(self.lat + 10 * dlat, self.lon, radius_m=30.0)   # 150 m away
        self.assertEqual(self._send(det_msg(5000.3, 1152, 648, frame=8)), [])
        self.assertEqual(self.agent.stats["out_of_view"], 1)
        self.assertEqual(self.agent.stats["no_pose"], 0)

    def test_each_agent_tells_its_own_detector_its_height(self):
        # three drones on one computer: D2's height must reach D2's detector (port+2),
        # or its frames never become confirm frames
        from flight.drone_agent import make_link
        for port in (14650, 14660, 14670):
            link = make_link("Dx", port)
            try:
                self.assertEqual(link.height_addr[1], port + 2)
            finally:
                link.close()

    def test_no_geotags_from_the_pad_or_take_off(self):
        # frames taken below MIN_PROJECT_ALT (crew and pad in view) make no fixes
        from brain.camera import DronePose
        self.link.pose_at = lambda t, tilt=0.0: DronePose(x=0.0, y=0.0, alt=2.0)
        fixes = self.link._project(json.loads(det_msg(5000.25, 1152, 648)))
        self.assertEqual(fixes, [])
        self.assertEqual(self.link.stats["low_alt"], 1)

    def test_confirm_role_answers_the_drop_check(self):
        self._send(det_msg(5000.25, 1152, 648, role="confirm"))
        hx, hy = self.frame.to_local(*HOME)

        class T:
            x, y = hx + 30.5, hy + 0.3
        ok, where = self.ground_link.confirm(T)
        self.assertTrue(ok)
        self.assertAlmostEqual(where[0], hx + 30.0, delta=0.2)

    def test_boats_are_not_survivors(self):
        self.assertEqual(self._send(det_msg(5000.25, 1152, 648, cls=1)), [])

    def test_perception_silence_reported_as_failed(self):
        self._send(det_msg(5000.25, 1152, 648))
        self.pi.t += config.PERCEPTION_TIMEOUT + 5       # detector goes quiet
        self.ground.t += 1
        self.agent.tick()
        import time
        time.sleep(0.05)
        self.ground_link.poll()
        self.assertEqual(self.ground_link.state, "failed")
        self.assertFalse(self.ground_link.healthy)


class TestTunnelInbox(unittest.TestCase):
    def test_inbox_source(self):
        frame = ArenaFrame.from_home(*HOME)
        q = fix_wire.encode_fixes(1, "scout", 0, 3, 0, [(HOME[0], HOME[1], 1.0, 1.0, 0.0, 0.7)])
        q.append(fix_wire.encode_status(1, 1, 0, "ok", 3, "x@abcd1234"))
        box = [q]
        link = AgentLink("D1", frame, inbox=lambda: box.pop() if box else [])
        fixes = link.poll()
        self.assertEqual(len(fixes), 1)
        hx, hy = frame.to_local(*HOME)
        self.assertAlmostEqual(fixes[0].x, hx, delta=0.02)
        self.assertEqual(link.state, "ok")
        self.assertEqual(link.model, "abcd1234")


if __name__ == "__main__":
    unittest.main()
