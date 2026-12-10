"""Count the STATUS.md checklist by state, for the report's status chart.

    python docs/report/status_counts.py STATUS.md > status_counts.json

Rules (first match wins): starts with ☐ -> Not started; VALIDATED / "+ tested" / ✔ -> Validated;
DESIGNED / partial -> Partial / designed; IMPLEMENTED / TOOL READY -> Built, not field-tested;
anything else -> Not started.
"""
import json
import re
import sys

SECTIONS = ("Member 1", "Member 2", "Member 3", "Member 4", "Competition compliance")


def state(text):
    t = text.strip()
    if t.startswith("☐"):
        return "Not started"
    if "VALIDATED" in t or "+ tested" in t or "✔" in t:
        return "Validated"
    if "DESIGNED" in t or "partial" in t.lower():
        return "Partial / designed"
    if "IMPLEMENTED" in t or "TOOL READY" in t:
        return "Built, not field-tested"
    return "Not started"


def main(path):
    section, rows = None, []
    for line in open(path, encoding="utf-8"):
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            section = re.sub(r"\s*\(.*\)$", "", title) if title.startswith(SECTIONS) else None
            continue
        if section is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or set(cells[0]) <= set("-: ") or cells[0] in ("Task", "Requirement"):
            continue
        rows.append([section, cells[0], cells[1], state(cells[1])])
    counts, by = {}, {}
    for sec, _, _, st in rows:
        counts[st] = counts.get(st, 0) + 1
        by.setdefault(sec, {})
        by[sec][st] = by[sec].get(st, 0) + 1
    print(json.dumps(dict(total=len(rows), counts=counts, by=by, rows=rows), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "STATUS.md")
