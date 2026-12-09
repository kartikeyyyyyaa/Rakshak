"""Radio range test: packet loss and latency against distance from the GCS.

Two ways to run it; both write a CSV and summarise loss per distance band.

1) Mesh / Wi-Fi / companion link (UDP between two computers):
     on the ground station:   python -m fieldtest.range_test echo --port 14700
     on the drone computer:   python -m fieldtest.range_test send --to 192.168.1.10:14700 \
                                  --mav udp:127.0.0.1:14551 --home 23.2596,77.4116 --log range.csv
   The drone sends 10 numbered packets a second with its GPS position; the
   ground echoes them back; the drone logs round-trip time and losses.

2) Telemetry radio (SiK / RFD900, MAVLink RADIO_STATUS):
     python -m fieldtest.range_test radio --mav COM5 --baud 57600 --home 23.2596,77.4116 --log radio.csv

Then (or automatically on Ctrl-C):
     python -m fieldtest.range_test summary range.csv

Fly (or walk) straight out along the field's longest line and back. Report:
the distance where loss first exceeds 10 % and where the link drops. NIDAR's
arena diagonal is ~450 m from a corner pad; you want margin beyond that.
"""

import argparse
import csv
import json
import math
import socket
import struct
import time

R = 6378137.0
BAND_M = 25.0


def dist_m(home, lat, lon):
    if home is None or lat is None:
        return None
    dn = math.radians(lat - home[0]) * R
    de = math.radians(lon - home[1]) * R * math.cos(math.radians(home[0]))
    return math.hypot(dn, de)


class Position:
    """Latest GPS fix from a MAVLink stream (optional)."""
    def __init__(self, url=None, baud=57600):
        self.m = None
        self.lat = self.lon = self.alt = None
        self.radio = None
        if url:
            from pymavlink import mavutil
            self.m = mavutil.mavlink_connection(url, baud=baud)

    def poll(self):
        if self.m is None:
            return
        while True:
            x = self.m.recv_match(blocking=False)
            if x is None:
                return
            t = x.get_type()
            if t == "GLOBAL_POSITION_INT":
                self.lat, self.lon, self.alt = x.lat / 1e7, x.lon / 1e7, x.relative_alt / 1000.0
            elif t == "RADIO_STATUS":
                self.radio = dict(rssi=x.rssi, remrssi=x.remrssi, noise=x.noise,
                                  remnoise=x.remnoise, rxerrors=x.rxerrors, fixed=x.fixed)


PKT = struct.Struct("!Id")      # seq, send time


def echo(port, seconds=None):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    s.settimeout(1.0)
    print(f"echoing on UDP {port}")
    t0 = time.time()
    n = 0
    while seconds is None or time.time() - t0 < seconds:
        try:
            data, addr = s.recvfrom(2048)
        except socket.timeout:
            continue
        s.sendto(data, addr)
        n += 1
    s.close()
    return n


def send(to, log, rate=10.0, seconds=None, mav=None, baud=57600, home=None, timeout=1.0):
    host, port = to.rsplit(":", 1)
    dst = (host, int(port))
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setblocking(False)
    pos = Position(mav, baud)
    pending = {}                 # seq -> (t_send, lat, lon, alt)
    rows = []
    seq, t0, nxt = 0, time.time(), time.time()
    f = open(log, "w", newline="")
    w = csv.writer(f)
    w.writerow(["seq", "t_send", "lat", "lon", "alt_m", "dist_m", "lost", "rtt_ms"])
    try:
        while seconds is None or time.time() - t0 < seconds:
            pos.poll()
            now = time.time()
            if now >= nxt:
                s.sendto(PKT.pack(seq, now), dst)
                pending[seq] = (now, pos.lat, pos.lon, pos.alt)
                seq += 1
                nxt += 1.0 / rate
            try:
                while True:
                    data, _ = s.recvfrom(2048)
                    if len(data) < PKT.size:
                        continue
                    sq, ts = PKT.unpack(data[:PKT.size])
                    if sq in pending:
                        t, la, lo, al = pending.pop(sq)
                        r = [sq, round(t, 3), la, lo, al, _r(dist_m(home, la, lo)), 0,
                             round((time.time() - t) * 1000, 1)]
                        w.writerow(r), rows.append(r)
            except (BlockingIOError, socket.error):
                pass
            for sq in [k for k, v in pending.items() if now - v[0] > timeout]:
                t, la, lo, al = pending.pop(sq)
                r = [sq, round(t, 3), la, lo, al, _r(dist_m(home, la, lo)), 1, ""]
                w.writerow(r), rows.append(r)
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        s.close()
    return log


def radio(mav, log, baud=57600, home=None, seconds=None):
    pos = Position(mav, baud)
    f = open(log, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "lat", "lon", "alt_m", "dist_m", "rssi", "remrssi", "noise", "remnoise",
                "rxerrors", "lost"])
    last_err, t0, last = None, time.time(), 0.0
    try:
        while seconds is None or time.time() - t0 < seconds:
            pos.poll()
            now = time.time()
            if now - last >= 0.5:
                last = now
                r = pos.radio or {}
                lost = 0
                if r and last_err is not None:
                    lost = max(0, r["rxerrors"] - last_err)
                if r:
                    last_err = r["rxerrors"]
                w.writerow([round(now, 2), pos.lat, pos.lon, pos.alt,
                            _r(dist_m(home, pos.lat, pos.lon)), r.get("rssi"), r.get("remrssi"),
                            r.get("noise"), r.get("remnoise"), r.get("rxerrors"), lost])
                f.flush()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
    return log


def _r(v):
    return None if v is None else round(v, 1)


def summary(log, band=BAND_M):
    with open(log) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return dict(rows=0)
    is_udp = "rtt_ms" in rows[0]
    bands = {}
    for r in rows:
        d = r.get("dist_m")
        key = int(float(d) // band) if d not in (None, "", "None") else -1
        b = bands.setdefault(key, dict(n=0, lost=0, rtt=[], rssi=[]))
        b["n"] += 1
        if is_udp:
            b["lost"] += int(r["lost"])
            if r["rtt_ms"]:
                b["rtt"].append(float(r["rtt_ms"]))
        else:
            b["lost"] += int(r.get("lost") or 0)
            if r.get("rssi") not in (None, "", "None"):
                b["rssi"].append(float(r["rssi"]))
    out, first_bad, last_ok = [], None, None
    for k in sorted(bands):
        b = bands[k]
        row = dict(band=("no GPS" if k < 0 else f"{k * band:.0f}-{(k + 1) * band:.0f} m"), samples=b["n"])
        if is_udp:
            loss = 100.0 * b["lost"] / b["n"]
            row["loss_pct"] = round(loss, 1)
            if b["rtt"]:
                s = sorted(b["rtt"])
                row["rtt_median_ms"] = s[len(s) // 2]
                row["rtt_p95_ms"] = s[min(len(s) - 1, int(0.95 * len(s)))]
        else:
            row["rx_errors"] = b["lost"]
            if b["rssi"]:
                row["rssi_mean"] = round(sum(b["rssi"]) / len(b["rssi"]), 1)
            loss = None
        if k >= 0 and loss is not None:
            if loss > 10 and first_bad is None:
                first_bad = k * band
            if loss < 100:
                last_ok = (k + 1) * band
        out.append(row)
    res = dict(log=log, kind="udp" if is_udp else "radio", rows=len(rows), bands=out)
    if is_udp:
        lost = sum(int(r["lost"]) for r in rows)
        res["overall_loss_pct"] = round(100.0 * lost / len(rows), 2)
        res["loss_over_10pct_from_m"] = first_bad
        res["link_up_to_m"] = last_ok
    return res


def print_summary(res):
    print(json.dumps({k: v for k, v in res.items() if k != "bands"}, indent=1))
    for b in res.get("bands", []):
        print("  ", b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("echo")
    e.add_argument("--port", type=int, default=14700)
    s = sub.add_parser("send")
    s.add_argument("--to", required=True, help="ground IP:port running `echo`")
    s.add_argument("--rate", type=float, default=10.0)
    s.add_argument("--log", default="range.csv")
    for p in (s, sub.add_parser("radio")):
        p.add_argument("--mav", default=None if p is s else "udp:0.0.0.0:14550",
                       help="MAVLink connection for GPS (and RADIO_STATUS)")
        p.add_argument("--baud", type=int, default=57600)
        p.add_argument("--home", default=None, help="GCS position lat,lon")
        p.add_argument("--seconds", type=float, default=None)
    sub.choices["radio"].add_argument("--log", default="radio.csv")
    m = sub.add_parser("summary")
    m.add_argument("log")
    a = ap.parse_args(argv)
    home = tuple(float(v) for v in a.home.split(",")) if getattr(a, "home", None) else None
    if a.cmd == "echo":
        echo(a.port)
    elif a.cmd == "send":
        print_summary(summary(send(a.to, a.log, a.rate, a.seconds, a.mav, a.baud, home)))
    elif a.cmd == "radio":
        print_summary(summary(radio(a.mav, a.log, a.baud, home, a.seconds)))
    else:
        print_summary(summary(a.log))


if __name__ == "__main__":
    main()
