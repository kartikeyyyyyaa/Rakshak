"""The message the perception service sends to the flight software.

One JSON object per processed frame, sent as a UDP datagram and appended to a
JSON-lines log. This is the WHOLE interface between the AIML side and the
flight side (see docs/HANDOFF.md):

{
  "v": 1,                        # schema version
  "type": "detections",          # or "status"
  "drone": "D1",
  "role": "scout",               # scout | confirm
  "frame": 1234,                 # frame counter since start
  "t_exposure": 812.345678,      # seconds, CLOCK_MONOTONIC (== CLOCK_BOOTTIME on a
                                 #   Pi that never suspends), MIDDLE of the exposure
  "img_w": 2304, "img_h": 1296,  # pixel frame the boxes refer to
  "gsd_cm": 2.25,                # GSD the service assumed (from height_agl_m)
  "model": "rakshak_person@<sha8>",
  "conf_threshold": 0.30,
  "detections": [{"cx":..,"cy":..,"w":..,"h":..,"conf":..,"cls":0,"tile":..}],
  "timing_ms": {"pre":.., "infer":.., "post":.., "total":..,
                "tiles": 15, "scale": 1.0}   # tiles run, frame rescale factor
}

Status messages ("type": "status") carry {"state": "ok" | "degraded" |
"failed", "reason": "..."} and are sent at least once per second, so the
flight software can tell "no people in view" from "perception is down".
Boxes are in frame pixels; the flight software owns pixel -> ground
projection (it has the pose at t_exposure and the camera calibration).
"""

import json

SCHEMA_VERSION = 1


def detections_msg(drone, role, frame_no, t_exposure, img_w, img_h, gsd_cm, model,
                   conf, dets, timing):
    return {"v": SCHEMA_VERSION, "type": "detections", "drone": drone, "role": role,
            "frame": frame_no, "t_exposure": round(t_exposure, 6), "img_w": img_w,
            "img_h": img_h, "gsd_cm": round(gsd_cm, 4), "model": model,
            "conf_threshold": conf, "detections": [d.to_dict() for d in dets],
            "timing_ms": timing}


def status_msg(drone, role, state, reason="", t=None):
    return {"v": SCHEMA_VERSION, "type": "status", "drone": drone, "role": role,
            "state": state, "reason": reason, "t": t}


def encode(msg):
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode()


def decode(data):
    msg = json.loads(data)
    if msg.get("v") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {msg.get('v')}")
    return msg
