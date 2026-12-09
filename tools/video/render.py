import os
import subprocess
import sys

sys.path.insert(0, "/home/claude/video")
import scenes as S  # noqa: E402
from engine import render_scene, fade_scene  # noqa: E402

OUT = "/home/claude/video/out"
os.makedirs(OUT, exist_ok=True)


def scene_list():
    L = [("01_title", 7, S.s_title), ("02_mission", 14, S.s_mission), ("03_arch", 22, S.s_arch),
         ("04_flow", 15, S.s_flow)]
    for k, c in enumerate(S.CARDS):
        L.append((f"05_card{k:02d}", 10, S.card_scene(c)))
    L += [("06_notused", 10, S.s_not_used), ("07_done", 12, S.s_done), ("08_status", 12, S.s_status),
          ("09_evidence", 14, S.s_evidence), ("10_demointro", 5, S.s_demo_intro)]
    import demo
    frames, truth = demo.record(5)
    draw, dur = demo.make_demo(frames, truth, tail=5.0)
    L += [("11_demo", dur, draw), ("12_gcs", 8, S.s_gcs_factory("/home/claude/video/gcs.png")),
          ("13_next", 10, S.s_next)]
    return L


def preview(L, picks):
    for name, dur, draw in L:
        for (pn, t) in picks:
            if pn == name:
                img = fade_scene(draw(t), t, dur)
                img.save(f"{OUT}/prev_{name}_{t}.png")


if __name__ == "__main__":
    L = scene_list()
    if sys.argv[1:] and sys.argv[1] == "preview":
        picks = [("02_mission", 10), ("03_arch", 14), ("04_flow", 8), ("05_card00", 8), ("05_card04", 8),
                 ("06_notused", 8), ("07_done", 10), ("08_status", 8), ("09_evidence", 10),
                 ("11_demo", 16.0), ("11_demo", 33.0), ("12_gcs", 5), ("01_title", 4), ("13_next", 8)]
        preview(L, picks)
        sys.exit()
    only = sys.argv[1:] or None
    for name, dur, draw in L:
        if only and name not in only:
            continue
        render_scene(f"{OUT}/{name}.mp4", dur, draw)
        print("rendered", name, round(dur, 1), flush=True)
    with open(f"{OUT}/list.txt", "w") as f:
        for name, _, _ in L:
            f.write(f"file '{name}.mp4'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    f"{OUT}/list.txt", "-c", "copy", "-movflags", "+faststart",
                    f"{OUT}/RakshakX_brain_explainer.mp4"], check=True)
    print("done")
