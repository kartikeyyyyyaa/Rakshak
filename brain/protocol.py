"""Swarm message protocol -- identity, freshness, ordering, acknowledgement.

A radio packet is only a transport unit. This module defines how a drone
decides whether a message may change its mission state:

  identity      src drone id + per-source sequence number (seq)
  freshness     timestamp + time-to-live; expired messages are dropped
  duplicates    (src, seq) seen before -> dropped (radio retries, multipath)
  epochs        task-changing messages carry a mission epoch; an AWARD from
                an older epoch can never become active after a re-plan
  priority      emergency/abort > heartbeat/position > acks/awards >
                sightings > health > bulk sync -- a bulk SYNC never delays
                an ABORT in the send queue
  reliability   AWARD, DROP, CMD and LOST require an ACK; unacked messages
                are retransmitted (same seq) up to MAX_RETRIES times

Wire format (compact, for 57.6-250 kbit/s serial mesh radios such as SiK /
RFD900x multipoint, XBee DigiMesh, or mLRS):

  0xA5 0x5A | ver u8 | kind u8 | src u8 | dst u8 | seq u16 | epoch u16 |
  t_ms u32 | ttl_ds u8 | flags u8 | len u16 | payload (UTF-8 JSON) | crc32 u32

Transport-agnostic: `UdpTransport` for SITL / bench or a team-owned local
IP mesh, `SerialTransport` (pyserial, imported lazily) for serial radios.
The brief bans GSM/LTE/5G, *public* Wi-Fi, internet, cloud and any external
network; links must be the team's own local ones.
"""

import json
import struct
import zlib
from dataclasses import dataclass, field

VERSION = 1
SYNC = b"\xA5\x5A"
HDR = struct.Struct("<BBBBHHIBBH")        # after SYNC
MAX_RETRIES = 4
RETRY_S = 0.3

KINDS = ["HB", "SIGHT", "CONFIRM", "SYNC", "COV", "MERGE", "BID", "AWARD", "DROP",
         "FS", "RTB", "LOST", "LEADER", "PLAN", "CMD", "LINK", "ACK", "TRAFFIC",
         "DIGEST", "DELTA"]          # appended: partition resync (brain/resync.py)
KIND_CODE = {k: i for i, k in enumerate(KINDS)}

PRIORITY = {"CMD": 0, "FS": 0, "LOST": 1, "HB": 1, "TRAFFIC": 1, "ACK": 2, "AWARD": 2,
            "DROP": 2, "BID": 2, "LEADER": 2, "PLAN": 2, "CONFIRM": 3, "SIGHT": 3,
            "MERGE": 3, "RTB": 3, "LINK": 4, "SYNC": 5, "COV": 5, "DIGEST": 4, "DELTA": 4}
NEEDS_ACK = {"AWARD", "DROP", "CMD", "LOST", "PLAN", "DELTA"}
TTL_S = {"HB": 3.0, "TRAFFIC": 2.0, "BID": 2.0, "SYNC": 10.0, "COV": 10.0}
DEFAULT_TTL_S = 20.0

NODE = {"GCS": 0, "ALL": 255}


def node_id(name):
    """'D3' -> 3, 'GCS' -> 0, 'ALL' -> 255."""
    if name in NODE:
        return NODE[name]
    return int(str(name).lstrip("Dd"))


def node_name(i):
    return {0: "GCS", 255: "ALL"}.get(i, f"D{i}")


@dataclass
class Envelope:
    kind: str
    src: str
    dst: str = "ALL"
    seq: int = 0
    epoch: int = 0
    t: float = 0.0
    ttl: float = None
    payload: dict = field(default_factory=dict)
    ack_req: bool = None

    def __post_init__(self):
        if self.ttl is None:
            self.ttl = TTL_S.get(self.kind, DEFAULT_TTL_S)
        if self.ack_req is None:
            self.ack_req = self.kind in NEEDS_ACK

    @property
    def priority(self):
        return PRIORITY.get(self.kind, 5)

    def expired(self, now):
        return now - self.t > self.ttl

    # --- wire ----------------------------------------------------------
    def encode(self):
        body = json.dumps(self.payload, separators=(",", ":")).encode()
        flags = 1 if self.ack_req else 0
        hdr = HDR.pack(VERSION, KIND_CODE[self.kind], node_id(self.src), node_id(self.dst),
                       self.seq & 0xFFFF, self.epoch & 0xFFFF, int(self.t * 1000) & 0xFFFFFFFF,
                       min(255, int(self.ttl * 10)), flags, len(body))
        frame = SYNC + hdr + body
        return frame + struct.pack("<I", zlib.crc32(frame) & 0xFFFFFFFF)

    @classmethod
    def decode(cls, frame):
        if len(frame) < 2 + HDR.size + 4 or frame[:2] != SYNC:
            raise ValueError("not a swarm frame")
        crc = struct.unpack("<I", frame[-4:])[0]
        if zlib.crc32(frame[:-4]) & 0xFFFFFFFF != crc:
            raise ValueError("bad CRC")
        ver, kind, src, dst, seq, epoch, t_ms, ttl, flags, n = HDR.unpack(frame[2:2 + HDR.size])
        if ver != VERSION:
            raise ValueError(f"protocol v{ver} not supported")
        body = frame[2 + HDR.size:2 + HDR.size + n]
        return cls(kind=KINDS[kind], src=node_name(src), dst=node_name(dst), seq=seq,
                   epoch=epoch, t=t_ms / 1000.0, ttl=ttl / 10.0,
                   payload=json.loads(body or b"{}"), ack_req=bool(flags & 1))


def split_stream(buf):
    """Pull whole frames out of a serial byte stream. Returns (frames, rest)."""
    frames = []
    while True:
        i = buf.find(SYNC)
        if i < 0:
            return frames, buf[-1:] if buf.endswith(SYNC[:1]) else b""
        buf = buf[i:]
        if len(buf) < 2 + HDR.size:
            return frames, buf
        n = HDR.unpack(buf[2:2 + HDR.size])[-1]
        total = 2 + HDR.size + n + 4
        if len(buf) < total:
            return frames, buf
        frames.append(buf[:total])
        buf = buf[total:]


class Node:
    """One drone's (or the GCS's) protocol state: numbering, dedupe, acks."""

    def __init__(self, name, window=512):
        self.name = name
        self.seq = 0
        self.epoch = 0
        self.seen = {}               # src -> set of recent seqs
        self.window = window
        self.unacked = {}            # seq -> [envelope, next_retry_t, tries]
        self.stats = dict(sent=0, retries=0, dup=0, expired=0, stale_epoch=0, acked=0, failed=0)

    # --- sending -------------------------------------------------------
    def make(self, kind, payload=None, dst="ALL", now=0.0):
        self.seq = (self.seq + 1) & 0xFFFF
        env = Envelope(kind=kind, src=self.name, dst=dst, seq=self.seq, epoch=self.epoch,
                       t=now, payload=payload or {})
        if env.ack_req:
            self.unacked[env.seq] = [env, now + RETRY_S, 0]
        self.stats["sent"] += 1
        return env

    def due_retries(self, now):
        """Envelopes to resend now (same seq). Gives up after MAX_RETRIES."""
        out = []
        for seq, rec in list(self.unacked.items()):
            env, t_next, tries = rec
            if now < t_next:
                continue
            if tries >= MAX_RETRIES or env.expired(now):
                del self.unacked[seq]
                self.stats["failed"] += 1
                continue
            rec[1], rec[2] = now + RETRY_S, tries + 1
            self.stats["retries"] += 1
            out.append(env)
        return out

    # --- receiving -----------------------------------------------------
    def accept(self, env, now):
        """Should this envelope be acted on? Also returns an ACK to send (or None)."""
        if env.src == self.name:
            return False, None
        if env.kind == "ACK":
            seq = env.payload.get("ack")
            if env.dst == self.name and seq in self.unacked:
                del self.unacked[seq]
                self.stats["acked"] += 1
            return False, None
        ack = None
        if env.ack_req and env.dst in (self.name, "ALL"):
            ack = Envelope(kind="ACK", src=self.name, dst=env.src, t=now,
                           payload={"ack": env.seq}, ack_req=False)
        seen = self.seen.setdefault(env.src, [])
        if env.seq in seen:
            self.stats["dup"] += 1
            return False, ack                 # duplicate: re-ack, don't re-apply
        seen.append(env.seq)
        if len(seen) > self.window:
            del seen[0]
        if env.expired(now):
            self.stats["expired"] += 1
            return False, ack
        if env.kind in ("AWARD", "DROP", "PLAN") and env.epoch < self.epoch:
            self.stats["stale_epoch"] += 1
            return False, ack
        if env.kind == "PLAN" and env.epoch > self.epoch:
            self.epoch = env.epoch
        return True, ack

    def new_epoch(self):
        self.epoch = (self.epoch + 1) & 0xFFFF
        return self.epoch


def by_priority(envelopes):
    """Send order for a queue: priority first, then age."""
    return sorted(envelopes, key=lambda e: (e.priority, e.t, e.seq))


# --- transports ------------------------------------------------------------
class UdpTransport:
    """Broadcast frames over UDP (SITL, bench tests, a wired lab network)."""

    def __init__(self, port=14700, bind="0.0.0.0", broadcast="255.255.255.255"):
        import socket
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.s.bind((bind, port))
        self.s.setblocking(False)
        self.dest = (broadcast, port)

    def send(self, env):
        self.s.sendto(env.encode(), self.dest)

    def recv(self):
        out = []
        while True:
            try:
                data, _ = self.s.recvfrom(4096)
            except (BlockingIOError, InterruptedError, OSError):
                return out
            try:
                out.append(Envelope.decode(data))
            except ValueError:
                pass


class SerialTransport:
    """Frames over a serial mesh radio (SiK/RFD900x multipoint, XBee, mLRS)."""

    def __init__(self, device, baud=57600):
        import serial                       # pyserial, only on the drone
        self.port = serial.Serial(device, baud, timeout=0)
        self.buf = b""

    def send(self, env):
        self.port.write(env.encode())

    def recv(self):
        self.buf += self.port.read(4096)
        frames, self.buf = split_stream(self.buf)
        out = []
        for f in frames:
            try:
                out.append(Envelope.decode(f))
            except ValueError:
                pass
        return out
