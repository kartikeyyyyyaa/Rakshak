import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ("Carlito-Regular.ttf", "Carlito-Bold.ttf"):
    fm.fontManager.addfont(f"/usr/share/fonts/truetype/crosextra/{f}")
plt.rcParams.update({"font.family": "Carlito", "font.size": 10, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
INK, INK2 = "#191919", "#666666"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID = "#ececec"
OUT = "/home/claude/report/fig"


def bar_labels(ax, bars, fmt="{:.0f}", dy=1.0, size=8.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=size, color=INK)


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# 1. coverage before vs after (same scenarios, each version on its own simulator)
before = {"calm": 78, "storm": 58, "drone_loss": 78, "comms_loss": 76, "dense": 85, "sparse": 54}
after = {"calm": 100, "storm": 56, "drone_loss": 96, "comms_loss": 100, "dense": 100, "sparse": 100}
fig, ax = plt.subplots(figsize=(7.2, 2.6))
names = list(before)
x = range(len(names))
w = 0.38
b1 = ax.bar([i - w / 2 - 0.01 for i in x], [before[n] for n in names], w, color=S2, label="Before (initial commit)")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], [after[n] for n in names], w, color=S1, label="After (v2 brain)")
bar_labels(ax, b1); bar_labels(ax, b2)
ax.set_xticks(list(x)); ax.set_xticklabels([n.replace("_", " ") for n in names])
ax.set_ylim(0, 115); ax.set_ylabel("Area searched (%)")
style(ax); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9, bbox_to_anchor=(0, 1.12))
fig.tight_layout(); fig.savefig(f"{OUT}/coverage.png"); plt.close(fig)

# 2. detector recall by situation: ours vs pretrained vs combined
sits = ["standing", "on roof", "in water", "swimming", "lying", "under trees"]
keys = ["dry", "roof", "water", "swimming", "lying", "occluded"]
bud = json.load(open("/home/claude/flood/out/eval/budget_summary.json"))
series = [("Ours: YOLO26n, 4 CPU epochs", bud["finetuned"]["best"], S1),
          ("HERIDAL YOLOv8s (mountain SAR)", bud["heridal_v8s"]["best"], S2),
          ("SeaDronesSee YOLOv8s (swimmers)", bud["seadronessee_v8s"]["best"], S3),
          ("All three combined", bud["finetuned+heridal_v8s+seadronessee_v8s"]["best"], S4)]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.2
for j, (lab, v, col) in enumerate(series):
    vals = [100 * v["recall_by_situation"].get(k, 0) for k in keys]
    bs = ax.bar([i + (j - 1.5) * (w + 0.01) for i in range(len(keys))], vals, w, color=col, label=lab)
    bar_labels(ax, bs, size=7)
ax.set_xticks(range(len(keys))); ax.set_xticklabels(sits)
ax.set_ylim(0, 112); ax.set_ylabel("Recall on flood video (%)")
style(ax); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5, bbox_to_anchor=(0, 1.2))
fig.tight_layout(); fig.savefig(f"{OUT}/situations.png"); plt.close(fig)

# 3. strategy study 10 ha
st = json.load(open("/home/claude/rakshak_upstream/results/strategy_study_sitl_timings/summary.json"))
lab = {"S1": "3 all-rounders", "S2": "2 scouts + 1 delivery", "S3": "1 scout + 2 delivery",
       "S4": "search first, then deliver", "S5": "2 all-round + 1 delivery", "S6": "own lanes, then deliver"}
st = sorted(st, key=lambda s: (s["all_rescued_pct"] < 95, s["mission_s"]))
fig, ax = plt.subplots(figsize=(7.2, 2.5))
ys = list(range(len(st)))[::-1]
for y, s in zip(ys, st):
    ok = s["all_rescued_pct"] >= 95
    ax.barh(y, s["mission_s"] / 60, 0.62, color=S1 if ok else "#c9c9c9")
    ax.text(s["mission_s"] / 60 + 0.08, y, f"{int(s['mission_s'] // 60)}:{int(s['mission_s'] % 60):02d}  ·  all 10 kitted in {s['all_rescued_pct']}% of runs",
            va="center", fontsize=8.5, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([f"{s['strategy']}  {lab[s['strategy']]}" for s in st])
ax.set_xlim(0, 13.5); ax.set_xlabel("Mean time until every drone is back on the pad (min), 10 ha, 20 random layouts")
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/strategy.png"); plt.close(fig)

# 4. status by area (stacked horizontal, sequential blue: darker = further along)
sc = json.load(open("/home/claude/orig/status_counts.json"))
order = ["Validated", "Built, not field-tested", "Partial / designed", "Not started"]
cols = ["#1b64be", "#338ced", "#84b9f3", "#cce3fd"]
areas = list(sc["by"])
short = {a: a.split(": ")[-1] if ":" in a else a for a in areas}
fig, ax = plt.subplots(figsize=(7.2, 2.4))
for i, a in enumerate(areas[::-1]):
    left = 0
    for k, c in zip(order, cols):
        n = sc["by"][a].get(k, 0)
        if n:
            ax.barh(i, n, 0.6, left=left, color=c, edgecolor="white", linewidth=2)
            ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=8.5, color="white" if c in cols[:2] else INK)
        left += n
ax.set_yticks(range(len(areas))); ax.set_yticklabels([short[a] for a in areas[::-1]])
ax.set_xlabel("Checklist items")
ax.tick_params(length=0); ax.spines["left"].set_visible(False)
from matplotlib.patches import Patch
ax.legend([Patch(color=c) for c in cols], order, frameon=False, ncol=4, fontsize=8.5, loc="upper left", bbox_to_anchor=(-0.32, 1.22), columnspacing=1.2, handlelength=1.2)
fig.tight_layout(); fig.savefig(f"{OUT}/status.png"); plt.close(fig)
print("ok")
