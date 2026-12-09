"""Cut the flood test video into rakshak-ml test frames (every Nth frame + index.json).

    python -m rakshak_ml.video_frames --video flood_test_clean.mp4 --labels labels.json --out test_frames --step 6
    python -m rakshak_ml.evaluate --weights selected.pt --frames test_frames --out eval_rakshak

Needs ffmpeg on PATH (or `pip install imageio-ffmpeg`).
"""
import argparse
import json
import os
import shutil
import subprocess


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # pip install imageio-ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="test_frames")
    ap.add_argument("--step", type=int, default=6)
    a = ap.parse_args()
    L = json.load(open(a.labels))
    os.makedirs(a.out, exist_ok=True)
    subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", a.video, "-vf", f"select=not(mod(n\\,{a.step}))",
                    "-vsync", "0", "-q:v", "2", "-start_number", "0", os.path.join(a.out, "tmp_%05d.jpg")], check=True)
    index = []
    for i, name in enumerate(sorted(n for n in os.listdir(a.out) if n.startswith("tmp_"))):
        k = i * a.step
        lab = L["frames"][k]
        new = f"flood_{k:05d}.jpg"
        os.replace(os.path.join(a.out, name), os.path.join(a.out, new))
        index.append(dict(image=f"{os.path.basename(a.out)}/{new}", source="flood_synthetic", group=f"flood/{lab['scene']}",
                          width=L["width"], height=L["height"], gsd_cm=L["gsd_cm"],
                          boxes=[g[:4] + [-1] for g in lab["boxes"]]))
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"))
    print(f"{len(index)} frames -> {a.out}")


if __name__ == "__main__":
    main()
