"""Calibrate the drone camera from checkerboard photos or a short video.

Print a checkerboard (default 9 x 6 inner corners, 25 mm squares), tape it
flat on a board, and film it with the drone camera at the resolution you
fly with: tilt it, move it into every corner of the frame, 20-40 views.

    python -m fieldtest.calibrate_camera calib_video.mp4 --cols 9 --rows 6 --square-mm 25
    python -m fieldtest.calibrate_camera calib_photos/ ...

Writes camera_calib.json (K, distortion, reprojection error, HFOV/VFOV) and
an undistorted sample image, and prints the CAM_HFOV_DEG line for config.py
plus the ground sample distance at the scout and confirm heights.

A reprojection error under ~0.5 px is good; over 1 px means blurry views or
a board that is not flat. Views with an error far above the rest are
dropped and the fit is repeated.
"""

import argparse
import glob
import json
import math
import os

import config

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def frames(src, every=15, max_views=60):
    import cv2
    if os.path.isdir(src):
        files = sorted(f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(IMG_EXT))
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                yield os.path.basename(f), img
        return
    cap = cv2.VideoCapture(src)
    i = n = 0
    while n < max_views * 4:
        ok, img = cap.read()
        if not ok:
            break
        if i % every == 0:
            n += 1
            yield f"frame{i:05d}", img
        i += 1
    cap.release()


def find_corners(images, cols, rows):
    import cv2
    import numpy as np
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    found, size = [], None
    for name, img in images:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = (g.shape[1], g.shape[0])
        # detect on a downscaled copy (fast on 4K), refine at full size
        s = min(1.0, 1600.0 / max(size))
        small = cv2.resize(g, None, fx=s, fy=s) if s < 1 else g
        ok, c = cv2.findChessboardCorners(small, (cols, rows),
                                          cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        c = (c / s).astype(np.float32)
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
        found.append((name, c))
    return found, size


def calibrate(found, size, cols, rows, square_mm):
    import cv2
    import numpy as np
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)
    names = [n for n, _ in found]
    imgp = [c for _, c in found]

    def fit(ip):
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(ip), ip, size, None, None)
        per = []
        for c, r, t in zip(ip, rv, tv):
            p, _ = cv2.projectPoints(obj, r, t, K, dist)
            per.append(float(np.sqrt(np.mean(np.sum((p - c) ** 2, axis=2)))))
        return rms, K, dist, per

    rms, K, dist, per = fit(imgp)
    med = sorted(per)[len(per) // 2]
    keep = [i for i, e in enumerate(per) if e <= max(3 * med, 0.5)]
    dropped = [names[i] for i in range(len(names)) if i not in keep]
    if dropped and len(keep) >= 8:
        rms, K, dist, per = fit([imgp[i] for i in keep])
        names = [names[i] for i in keep]
    return dict(rms_px=round(float(rms), 3), K=K.tolist(), dist=dist.ravel().tolist(),
                views_used=len(names), views_dropped=dropped,
                per_view_px={n: round(e, 3) for n, e in zip(names, per)})


def summarise(cal, size):
    fx, fy = cal["K"][0][0], cal["K"][1][1]
    w, h = size
    hfov = 2 * math.degrees(math.atan(w / (2 * fx)))
    vfov = 2 * math.degrees(math.atan(h / (2 * fy)))
    out = dict(image_size=[w, h], fx_px=round(fx, 2), fy_px=round(fy, 2),
               cx_px=round(cal["K"][0][2], 2), cy_px=round(cal["K"][1][2], 2),
               hfov_deg=round(hfov, 2), vfov_deg=round(vfov, 2),
               config_CAM_HFOV_DEG_now=config.CAM_HFOV_DEG)
    # the perception service reports boxes in CAM_W x CAM_H; fx scales with width
    sx = config.CAM_W / float(w)
    out["fx_at_CAM_W"] = round(fx * sx, 2)
    if abs(w / float(h) - config.CAM_W / float(config.CAM_H)) > 0.02:
        out["warning"] = (f"aspect {w}x{h} differs from CAM_W x CAM_H = {config.CAM_W}x{config.CAM_H}: "
                          f"calibrate at the flying resolution or the crop changes the FOV")
    gsd = {}
    for name, alt in (("scout", config.SCOUT_ALT), ("confirm", config.CONFIRM_ALT)):
        gsd[name] = dict(alt_m=alt, cm_per_px=round(100 * alt / (fx * sx), 2),
                         footprint_m=[round(alt * config.CAM_W / (fx * sx), 1),
                                      round(alt * config.CAM_H / (fy * sx), 1)])
    out["gsd"] = gsd
    k = cal["dist"]
    out["edge_distortion_px"] = round(_edge_shift(cal["K"], k, size), 1)
    return out


def _edge_shift(K, dist, size):
    """How far (px) the image corner moves when undistorted: a quick gauge of
    whether ignoring distortion (as geolocation does today) is acceptable."""
    import cv2
    import numpy as np
    w, h = size
    pts = np.array([[[w - 1.0, h - 1.0]], [[0.0, 0.0]], [[w - 1.0, 0.0]]], np.float32)
    und = cv2.undistortPoints(pts, np.array(K), np.array(dist), P=np.array(K))
    return float(np.max(np.linalg.norm(und - pts, axis=2)))


def main(argv=None):
    import cv2
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="folder of images or a video file")
    ap.add_argument("--cols", type=int, default=9, help="inner corners across")
    ap.add_argument("--rows", type=int, default=6, help="inner corners down")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--every", type=int, default=15, help="video: use every Nth frame")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    imgs = list(frames(a.source, a.every))
    found, size = find_corners(imgs, a.cols, a.rows)
    print(f"{len(found)} of {len(imgs)} views show the full {a.cols}x{a.rows} board")
    if len(found) < 8:
        raise SystemExit("need at least 8 good views: move the board around the whole frame, "
                         "keep it sharp, check --cols/--rows count INNER corners")
    cal = calibrate(found, size, a.cols, a.rows, a.square_mm)
    s = summarise(cal, size)
    res = dict(board=dict(cols=a.cols, rows=a.rows, square_mm=a.square_mm), **cal, summary=s)
    out = a.out or (a.source if os.path.isdir(a.source) else os.path.dirname(os.path.abspath(a.source)))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "camera_calib.json"), "w") as f:
        json.dump(res, f, indent=2)
    name, img = next(((n, i) for n, i in imgs if n == found[0][0]), imgs[0])
    und = cv2.undistort(img, np.array(cal["K"]), np.array(cal["dist"]))
    cv2.imwrite(os.path.join(out, "undistorted_sample.jpg"), np.hstack([img, und]))
    print(f"reprojection error {cal['rms_px']} px over {cal['views_used']} views "
          f"(dropped {len(cal['views_dropped'])})")
    print(f"HFOV {s['hfov_deg']} deg, VFOV {s['vfov_deg']} deg; corner distortion "
          f"{s['edge_distortion_px']} px")
    for k, v in s["gsd"].items():
        print(f"  {k} at {v['alt_m']} m: {v['cm_per_px']} cm/px, footprint {v['footprint_m']} m")
    if "warning" in s:
        print("WARNING:", s["warning"])
    print(f"\nconfig.py:  CAM_HFOV_DEG = {s['hfov_deg']}   # calibrated (was {config.CAM_HFOV_DEG})")
    if s["edge_distortion_px"] > 10:
        print("Distortion is large at the edges: undistort detection centres before geolocation.")
    print("wrote", os.path.join(out, "camera_calib.json"))
    return res


if __name__ == "__main__":
    main()
