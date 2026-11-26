"""Compare evaluation runs side by side (same held-out frames).

    python -m rakshak_ml.compare reports/baseline reports/public_v1 reports/own_v1

Reads each run's metrics.json + pr_sweep.csv and prints one markdown table:
recall at each run's scout threshold, the best recall the model can reach at
all, recall at fixed false-alarm rates (fair across runs whose thresholds
differ), and recall per source and per person size. A model only replaces
the previous one if it is better HERE, on the same frames.
"""

import argparse
import csv
import json
from pathlib import Path


def _load(run):
    run = Path(run)
    m = json.loads((run / "metrics.json").read_text())
    with open(run / "pr_sweep.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("thr", "recall", "precision", "fp_per_frame", "fp_per_ha"):
            r[k] = float(r[k])
    return m, rows


def recall_at_fp(rows, fp_per_frame):
    ok = [r["recall"] for r in rows if r["fp_per_frame"] <= fp_per_frame and r["recall"] == r["recall"]]
    return max(ok) if ok else 0.0


def compare(runs, fp_levels=(0.5, 1.0, 3.0)):
    loaded = [(Path(r).name, *_load(r)) for r in runs]
    pct = lambda v: "n/a" if v is None or v != v else f"{v * 100:.1f}%"
    head = ["Model", "Scout thr", "Recall @ scout", "False alarms/ha @ scout",
            "Best recall (any thr)"] + [f"Recall @ ≤{f:g} FA/frame" for f in fp_levels]
    L = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for name, m, rows in loaded:
        s = m["scout"]
        L.append("| " + " | ".join([
            name, f"{s['thr']:.2f}", pct(s["recall"]), f"{s['fp_per_ha']:.2f}",
            pct(max(r["recall"] for r in rows))] +
            [pct(recall_at_fp(rows, f)) for f in fp_levels]) + " |")
    for key, title in (("source", "Recall @ scout threshold, by source"),
                       ("size", "Recall @ scout threshold, by person size"),
                       ("pose", "Recall @ scout threshold, by pose")):
        cats = sorted({c for _, m, _ in loaded for c in m["breakdown"].get(key, {})})
        if not cats:
            continue
        L += ["", f"**{title}**", "", "| Model | " + " | ".join(cats) + " |",
              "|" + " --- |" * (len(cats) + 1)]
        for name, m, _ in loaded:
            b = m["breakdown"].get(key, {})
            L.append(f"| {name} | " + " | ".join(
                f"{pct(b[c]['recall'])} (n={b[c]['n']})" if c in b else "-" for c in cats) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Compare evaluation runs")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    md = compare(a.runs)
    print(md)
    if a.out:
        Path(a.out).write_text(md)


if __name__ == "__main__":
    main()
