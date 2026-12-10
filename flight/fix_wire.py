"""Compact wire format for drone agent -> ground brain messages.

The drone agent (flight/drone_agent.py, on each drone's Pi) turns detections
into GPS fixes on board, then sends only these small binary messages to the
ground. One format serves both links:

  * UDP datagrams, when the team's radio carries IP (own Wi-Fi / mesh), and
  * MAVLink TUNNEL payloads (max 128 bytes), when only the telemetry radio
    exists: the Pi hands the message to its Pixhawk, which routes it to the
    brain over the normal MAVLink link (target = brain sysid 245).

Layout (little-endian):

  header  17 B  "RX" ver kind drone role seq(u16) frame(u32) t_ms(u32) n
  fix     15 B  lat(i32 1e-7 deg) lon(i32) sxx syy sxy(float16, m^2) conf(u8/255)
  status  16 B  state(u8) frames(u32) model(8 ascii) bay(u8) video(u16)   [kind = STATUS]
                bay   = kits counted out by the magazine microswitch (mod 255), 255 = no sensor
                video = preview frames forwarded to the GCS (mod 65536)
                (a 13-byte status from an older agent still decodes, without bay/video)

7 fixes fit in one 128-byte TUNNEL payload; more are split across messages.
"""

import struct

MAGIC = b"RX"
VERSION = 1
FIXES, STATUS = 1, 2
ROLES = {"scout": 0, "confirm": 1}
ROLE_NAMES = {v: k for k, v in ROLES.items()}
STATES = {"unknown": 0, "ok": 1, "degraded": 2, "failed": 3}
STATE_NAMES = {v: k for k, v in STATES.items()}
TUNNEL_PAYLOAD_TYPE = 32801          # MAVLink: values >= 32768 are free for private use
TUNNEL_MAX = 128

_H = struct.Struct("<2sBBBBHIIB")    # 17 bytes
_F = struct.Struct("<iieeeB")        # 15 bytes
_S = struct.Struct("<BI8s")          # 13 bytes (v1 agents)
_S2 = struct.Struct("<BI8sBH")      # 16 bytes: + bay count, video frames forwarded
NO_BAY = 255
MAX_FIXES = (TUNNEL_MAX - _H.size) // _F.size     # 7


def _f16(v):
    return min(max(float(v), 0.0), 65000.0) if v >= 0 else max(float(v), -65000.0)


def encode_fixes(drone_idx, role, seq, frame, t_ms, fixes):
    """fixes: [(lat, lon, sxx, syy, sxy, conf)] -> list of payloads (<= 128 B each)."""
    out = []
    chunks = [fixes[i:i + MAX_FIXES] for i in range(0, len(fixes), MAX_FIXES)] or [[]]
    for k, chunk in enumerate(chunks):
        body = b"".join(_F.pack(int(round(la * 1e7)), int(round(lo * 1e7)), _f16(a), _f16(b),
                                _f16(c), max(0, min(255, int(round(cf * 255)))))
                        for la, lo, a, b, c, cf in chunk)
        out.append(_H.pack(MAGIC, VERSION, FIXES, drone_idx, ROLES.get(role, 0),
                           (seq + k) & 0xFFFF, frame & 0xFFFFFFFF, t_ms & 0xFFFFFFFF,
                           len(chunk)) + body)
    return out


def encode_status(drone_idx, seq, t_ms, state, frames, model, bay=None, video=0):
    m = (model or "").split("@")[-1][:8].encode("ascii", "replace").ljust(8, b" ")
    return _H.pack(MAGIC, VERSION, STATUS, drone_idx, 0, seq & 0xFFFF, 0, t_ms & 0xFFFFFFFF, 0) + \
        _S2.pack(STATES.get(state, 0), frames & 0xFFFFFFFF, m,
                 NO_BAY if bay is None else bay % NO_BAY, video & 0xFFFF)


def decode(payload):
    """-> dict(kind='fixes'|'status', ...) ; raises ValueError on garbage."""
    payload = bytes(payload)
    if len(payload) < _H.size:
        raise ValueError("short message")
    magic, ver, kind, drone, role, seq, frame, t_ms, n = _H.unpack_from(payload)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("not a RakshakX agent message")
    msg = dict(drone_idx=drone, seq=seq, frame=frame, t_ms=t_ms)
    if kind == FIXES:
        if len(payload) < _H.size + n * _F.size:
            raise ValueError("truncated fixes")
        fixes = []
        for i in range(n):
            la, lo, a, b, c, cf = _F.unpack_from(payload, _H.size + i * _F.size)
            fixes.append(dict(lat=la / 1e7, lon=lo / 1e7, sxx=a, syy=b, sxy=c, conf=cf / 255.0))
        msg.update(kind="fixes", role=ROLE_NAMES.get(role, "scout"), fixes=fixes)
    elif kind == STATUS:
        bay, video = NO_BAY, None
        if len(payload) >= _H.size + _S2.size:
            st, frames, model, bay, video = _S2.unpack_from(payload, _H.size)
        else:
            st, frames, model = _S.unpack_from(payload, _H.size)
        msg.update(kind="status", state=STATE_NAMES.get(st, "unknown"), frames=frames,
                   model=model.decode("ascii", "replace").strip(),
                   bay=None if bay == NO_BAY else bay, video=video)
    else:
        raise ValueError(f"unknown kind {kind}")
    return msg
