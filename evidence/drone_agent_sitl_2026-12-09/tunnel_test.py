import sys, time, json, socket, math
sys.path.insert(0, "/home/claude/rakshak_upstream")
from pymavlink import mavutil
from flight.geo import ArenaFrame
from flight.mavlink_fc import MavlinkFlightController
from flight.agent_link import AgentLink
from flight.drone_agent import DroneAgent, TunnelOut
from flight.perception_link import PerceptionLink

HOME = (23.2595745, 77.4116134)
frame = ArenaFrame.from_home(*HOME)
fc = MavlinkFlightController(["tcp:127.0.0.1:5850"], frame)           # brain, SERIAL0 ("radio")
pi = mavutil.mavlink_connection("tcp:127.0.0.1:5852", source_system=1, source_component=191)  # SERIAL1 ("TELEM2")
pi.wait_heartbeat(timeout=30)
pi.mav.request_data_stream_send(pi.target_system, pi.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 20, 1)
link = PerceptionLink("D1", pose_at=None, port=14650)
agent = DroneAgent("D1", 1, TunnelOut(pi), mav=pi, link=link)
link.pose_at = agent.poses.pose_at
ground = AgentLink("D1", frame, inbox=lambda: fc.tunnel_payloads("D1"))

t0 = time.monotonic()
while time.monotonic() - t0 < 120 and not (fc.cache["D1"]["lat"] and abs(fc.cache["D1"]["lat"]) > 1):
    fc.poll(); agent.tick(); time.sleep(0.05)
fc.arm_and_takeoff("D1", 20)
while fc.telemetry("D1").alt < 18:
    fc.poll(); agent.tick(); time.sleep(0.05)
print("airborne", round(fc.telemetry("D1").alt, 1), "pose samples on the Pi:", len(agent.poses._s) if hasattr(agent.poses, "_s") else "?")
out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
got, statuses = [], 0
t0 = time.monotonic()
while time.monotonic() - t0 < 8:
    det = {"v": 1, "type": "detections", "drone": "D1", "role": "scout", "frame": int((time.monotonic()-t0)*10),
           "t_exposure": time.monotonic() - 0.05, "img_w": 2304, "img_h": 1296, "gsd_cm": 2.25,
           "model": "rakshak_person@1a2b3c4d", "conf_threshold": 0.3,
           "detections": [{"cx": 1152, "cy": 648, "w": 70, "h": 25, "conf": 0.9, "cls": 0, "tile": 0}]}
    out.sendto(json.dumps(det).encode(), ("127.0.0.1", 14650))
    for _ in range(6):
        agent.tick(); fc.poll(); got += ground.poll(); time.sleep(0.05)
tel = fc.telemetry("D1")
d = [math.hypot(f.x - tel.x, f.y - tel.y) for f in got]
print(json.dumps(dict(agent=agent.stats, ground=ground.stats, ground_state=ground.state, model=ground.model,
      fixes_received=len(got), median_dist_from_drone_m=round(sorted(d)[len(d)//2], 2) if d else None)))
fc.land("D1")
