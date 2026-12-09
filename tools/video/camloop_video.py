"""Render the camera-in-the-loop run (tools/camera_loop.py -> run.json) as video."""
import json
import math
import os
import sys

sys.path.insert(0, "/home/claude/rakshak_upstream/tools")
sys.path.insert(0, "/home/claude/video")
from PIL import Image, ImageDraw  # noqa: E402

import engine as E  # noqa: E402
from engine import W, H, FPS, PANEL, PANEL2, LINE, INK, INK2, INK3, ACC, OK, WARN, BAD, FOUND  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DCOL = {"D1": ACC, "D2": (188, 140, 255), "D3": WARN}


def alt_target(state, phase):
    if state == "DROP":
        return 15.0 if phase in ("", "CONFIRM") else 10.0
    if state in ("LANDED", "DEAD"):
        return 3.0
    return 40.0


def main(run_dir, out_path, speed=5.0):
    import camera_loop as CL
    run = json.load(open(os.path.join(run_dir, "run.json")))
    field = Image.open(os.path.join(run_dir, "field.jpg")).convert("RGB")
    kits = [tuple(k) for k in run["kits"]]
    pad = run.get("pad", 0.0)
    cam = CL.Camera(field, kits, pad=pad)
    size = run["size"]
    steps = run["steps"]
    tend = steps[-1]["t"]
    MAPS = 880
    p0, p1 = int(pad * run["ppm"]), int((pad + size) * run["ppm"])
    mapimg = field.crop((p0, p0, p1, p1)).resize((MAPS, MAPS), Image.LANCZOS)
    k = MAPS / size
    frames_by = {}
    for f in run["frames"]:
        frames_by.setdefault(f["drone"], []).append(f)
    conf_by = {}
    for c in run["confirms"]:
        conf_by.setdefault(c["drone"], []).append(c)
    truth = run["truth"]
    served_t = {}
    # when each survivor got its kit: first kit within 3 m
    for tk, kx, ky in kits:
        for s in truth:
            if s["id"] not in served_t and math.hypot(s["x"] - kx, s["y"] - ky) <= 3.0:
                served_t[s["id"]] = tk
    events = run["events"]
    alts = {}
    state = {"i": 0, "last_t": 0.0}

    def step_at(t):
        i = state["i"]
        while i + 1 < len(steps) and steps[i + 1]["t"] <= t:
            i += 1
        state["i"] = i
        return steps[i]

    def last_frame(did, t, window):
        best = None
        for f in frames_by.get(did, []):
            if f["t"] <= t:
                best = f
            else:
                break
        return best if best and t - best["t"] <= window else None

    def last_confirm(did, t):
        best = None
        for c in conf_by.get(did, []):
            if c["t"] <= t:
                best = c
            else:
                break
        return best if best and t - best["t"] <= 2.5 else None

    def camview(img, d, box, dr, t, big):
        did, x, y, st, ph = dr[0], dr[1], dr[2], dr[3], dr[4]
        alt = alts.get(did, 40.0)
        x0, y0, x1, y1 = box
        vw, vh = x1 - x0, y1 - y0
        view = cam.render(x, y, alt, t, size=(vw, vh))
        vd = ImageDraw.Draw(view)
        fw, fh = CL.footprint(alt)
        sx, sy = vw / fw, vh / fh
        dets = []
        f = last_frame(did, t, 0.8)
        if f and st != "DROP":
            dets = [(a, b, c, False) for a, b, c in f["dets"]]
        c = last_confirm(did, t)
        if c and st == "DROP":
            dets = [(a, b, cc, True) for a, b, cc in c["dets"]]
        for (wx, wy, cf, low) in dets:
            u, v = (wx - x + fw / 2) * sx, (wy - y + fh / 2) * sy
            r = (0.9 if not low else 0.9) * sx
            col = OK if cf >= 0.15 else (240, 200, 60)
            vd.rectangle([u - r * 0.6, v - r, u + r * 0.6, v + r], outline=col, width=3 if big else 2)
            vd.text((u - r * 0.6, v - r - 14), f"person {cf:.2f}", fill=col, font=E.font(13 if big else 11, "SemiBold"))
        img.paste(view, (x0, y0))
        d.rectangle(box, outline=DCOL[did], width=3)
        what = {"CONFIRM": "15 m confirm look", "RELEASE": "releasing kit", "VERIFY": "checking the kit landed"}.get(ph or "CONFIRM", "") if st == "DROP" \
            else ("YOLO on this frame" if f else {"SWEEP": "searching", "DELIVER": "flying to survivor", "RTH": "returning",
                                                  "LANDED": "on the pad"}.get(st, st.lower()))
        lab = f"{did} camera · {alt:.0f} m · {what}"
        E.rrect(d, (x0 + 8, y0 + 8, x0 + 16 + E.text_w(lab, 17 if big else 14, "SemiBold"), y0 + (36 if big else 30)), 6,
                fill=(10, 12, 16))
        E.text(d, (x0 + 12, y0 + 11), lab, 17 if big else 14, "SemiBold", INK)
        if st == "DROP" and c and (ph or "CONFIRM") == "CONFIRM":
            msg = "CONFIRMED - person under the drone" if c["present"] else "no person - look again / reject"
            col = OK if c["present"] else BAD
            E.rrect(d, (x0 + 8, y1 - 40, x0 + 20 + E.text_w(msg, 18, "Bold"), y1 - 8), 6, fill=(10, 12, 16))
            E.text(d, (x0 + 14, y1 - 36), msg, 18, "Bold", col)

    def draw(tv):
        t = min(tend, tv * speed)
        s = step_at(t)
        dt = max(0.0, t - state["last_t"])
        state["last_t"] = t
        for dr in s["d"]:
            tgt = alt_target(dr[3], dr[4])
            a = alts.get(dr[0], 3.0 if t < 1 else 40.0)
            mv = 5.0 * dt if tv > 0 else 99
            alts[dr[0]] = a + max(-mv, min(mv, tgt - a))
        img, d = E.new_frame()
        E.text(d, (40, 26), "CAMERA IN THE LOOP · THE BRAIN FLIES ON LIVE YOLO DETECTIONS", 22, "SemiBold", ACC)
        E.text(d, (40, 58), f"Strategy S1 (3 all-rounders) · 1 ha field · 10 people + 3 decoys · fine-tuned YOLO26n · {speed:.0f}x speed",
               24, "SemiBold", INK)
        E.text(d, (W - 40, 30), f"{int(t // 60)}:{int(t % 60):02d}", 44, "Bold", INK, anchor="ra")
        # map
        mx, my = 0, 0
        mimg = mapimg.copy()
        md = ImageDraw.Draw(mimg)
        for sv in truth:
            px, py = mx + sv["x"] * k, my + sv["y"] * k
            got = sv["id"] in served_t and served_t[sv["id"]] <= t
            if got:
                md.ellipse([px - 11, py - 11, px + 11, py + 11], outline=OK, width=3)
            else:
                md.ellipse([px - 11, py - 11, px + 11, py + 11], outline=(235, 235, 235), width=1)
        for tid, tx, ty, st, hits in s["tr"]:
            px, py = mx + tx * k, my + ty * k
            if st == "REJECTED":
                md.line([px - 7, py - 7, px + 7, py + 7], fill=BAD, width=3)
                md.line([px - 7, py + 7, px + 7, py - 7], fill=BAD, width=3)
            elif st in ("CANDIDATE", "LEASED") and hits >= 3:
                md.ellipse([px - 7, py - 7, px + 7, py + 7], outline=FOUND, width=3)
            elif st in ("CANDIDATE",):
                md.ellipse([px - 4, py - 4, px + 4, py + 4], outline=(240, 200, 60), width=1)
        for dr in s["d"]:
            did, x, y = dr[0], dr[1], dr[2]
            fw, fh = CL.footprint(alts.get(did, 40.0))
            col = DCOL[did]
            md.rectangle([mx + (x - fw / 2) * k, my + (y - fh / 2) * k, mx + (x + fw / 2) * k, my + (y + fh / 2) * k],
                         outline=col, width=2)
            md.ellipse([mx + x * k - 8, my + y * k - 8, mx + x * k + 8, my + y * k + 8], fill=col, outline=(0, 0, 0))
            E.text(md, (mx + x * k + 10, my + y * k - 10), did, 16, "Bold", INK)
        img.paste(mimg, (40, 120))
        d.rectangle([40, 120, 40 + MAPS, 120 + MAPS], outline=(230, 200, 80), width=2)
        # cameras
        camview(img, d, (960, 120, 1880, 638), s["d"][0], t, True)
        camview(img, d, (960, 656, 1414, 911), s["d"][1], t, False)
        camview(img, d, (1426, 656, 1880, 911), s["d"][2], t, False)
        # stats
        nk = sum(1 for v in served_t.values() if v <= t)
        nconf = sum(1 for tr in s["tr"] if tr[4] >= 3 and tr[3] != "REJECTED")
        nframes = sum(1 for f in run["frames"] if f["t"] <= t)
        y = 930
        E.text(d, (960, y), "kits on target", 16, "Regular", INK2)
        E.text(d, (960, y + 20), f"{nk}/{len(truth)}", 36, "Bold", OK if nk == len(truth) else INK)
        E.text(d, (1130, y), "people geotagged", 16, "Regular", INK2)
        E.text(d, (1130, y + 20), f"{nconf}", 36, "Bold", INK)
        E.text(d, (1320, y), "YOLO frames", 16, "Regular", INK2)
        E.text(d, (1320, y + 20), f"{nframes}", 36, "Bold", INK)
        E.text(d, (1490, y), "searched", 16, "Regular", INK2)
        E.text(d, (1490, y + 20), f"{100 * s['cov']:.0f}%", 36, "Bold", INK)
        ev = [e for e in events if e[0] <= t and e[1] in ("rescue", "confirm", "land", "safety", "done")][-3:]
        for i, e in enumerate(ev):
            E.text(d, (1660, y + 4 + i * 26), f"{int(e[0] // 60)}:{int(e[0] % 60):02d}  {e[2].replace('on two low looks', 'after 15 m looks')}"[:34], 15, "Regular", INK2)
        # legend under map
        E.text(d, (40, 1010), "white ring = where a person really is (truth, shown for you) · orange ring = brain geotag · yellow = fence", 16, "Regular", INK2)
        E.text(d, (40, 1034), "green ring = kit landed · red X = rejected · generated field, real people photos pasted at 40 m scale", 16, "Regular", INK3)
        return img

    dur = tend / speed + 3.0
    E.render_scene(out_path, dur, draw, fin=0.4, fout=0.6)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)
