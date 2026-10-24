"""Bundle recorded traces into the browser replay viewer.

    python record.py          # 1. record real-brain missions -> traces/*.json
    python build_viewer.py    # 2. bundle them -> viewer/rescue_swarm_replay.html

Open viewer/rescue_swarm_replay.html in any browser -- it is one
self-contained file (fonts load from Google Fonts when online, with system
fallbacks), so you can email it or put it on a USB stick for a sponsor
meeting. The viewer can also load any single trace JSON via its Load button.
"""

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def build(trace_glob=os.path.join(HERE, "traces", "*.json")):
    traces = {}
    for path in sorted(glob.glob(trace_glob)):
        with open(path) as f:
            tr = json.load(f)
        traces[tr["meta"]["name"]] = tr
    if not traces:
        raise SystemExit("no traces found -- run `python record.py` first")

    with open(os.path.join(HERE, "viewer", "template.html"), encoding="utf-8") as f:
        tpl = f.read()
    blob = json.dumps(traces, separators=(",", ":")).replace("</", "<\\/")
    fragment = tpl.replace("/*__TRACES__*/", blob)

    # fragment: for hosting inside a page skeleton (e.g. a published artifact)
    with open(os.path.join(HERE, "viewer", "artifact.html"), "w", encoding="utf-8") as f:
        f.write(fragment)
    # standalone: a complete HTML document you can double-click
    out = os.path.join(HERE, "viewer", "rescue_swarm_replay.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '</head><body>\n' + fragment + '\n</body></html>\n')
    kb = os.path.getsize(out) / 1024
    print(f"bundled {len(traces)} traces ({', '.join(traces)}) -> {out} ({kb:.0f} KB)")


if __name__ == "__main__":
    build()
