"""Download every training dataset into Google Drive, one after another.

    python -m rakshak_ml.data.download_all --drive /content/drive/MyDrive/rakshak

Used by notebooks/download_datasets.ipynb. For each dataset in QUEUE, in
order:
  1. skip it if a complete copy is already in Drive (re-running is safe);
  2. check Drive has room for it;
  3. download to Colab's local disk (fast), resuming a half-finished file
     where the server allows it, retrying on network errors;
  4. check the zip is intact, then move it into Drive under the exact name
     the training notebook looks for.
One dataset failing doesn't stop the queue. A summary table and
download_log.json are written at the end.

Layout in Drive (what notebooks/train_colab.ipynb reads when
CACHE_ZIPS_ON_DRIVE is ticked):
  cache/roboflow/heridal.zip, seadronessee.zip, uav_sar_human.zip
  cache/kios/Images.zip, cache/kios/Annotations.zip
  cache/VisDrone2019-DET-train.zip
"""

import argparse
import datetime
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from rakshak_ml.data import fetch

ROBOFLOW_API = "https://api.roboflow.com"

# Ordered by value to the mission: rescue data and the outside exam first,
# the big urban set last (if Drive runs out of space, it is the one to lose).
QUEUE = [
    dict(name="heridal", kind="roboflow", dest="cache/roboflow/heridal.zip",
         about="wilderness search and rescue, 40-65 m"),
    dict(name="uav_sar_human", kind="roboflow", dest="cache/roboflow/uav_sar_human.zip",
         about="outside exam: 15/30 m, never trained on"),
    dict(name="kios_annotations", kind="url", url=fetch.KIOS_URLS["Annotations.zip"],
         dest="cache/kios/Annotations.zip", about="KIOS small people: labels"),
    dict(name="kios_images", kind="url", url=fetch.KIOS_URLS["Images.zip"],
         dest="cache/kios/Images.zip", about="KIOS small people: photos"),
    dict(name="seadronessee", kind="roboflow", dest="cache/roboflow/seadronessee.zip",
         about="swimmers in open water"),
    dict(name="visdrone_train", kind="url", url=fetch.VISDRONE_URL.format(split="train"),
         dest="cache/VisDrone2019-DET-train.zip", about="urban pedestrians, 1.55 GB"),
]


def _fmt_mb(n):
    return f"{n / 1e6:,.0f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def zip_ok(path):
    """Cheap integrity check: the zip's central directory is readable."""
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def _remote_size(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def download_resumable(url, dest, log=print, chunk=1 << 20, timeout=120):
    """Download url -> dest, continuing a partial dest if the server supports it."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if have and r.status != 206:          # server ignored Range: start over
            have = 0
        mode = "ab" if have else "wb"
        total = int(r.headers.get("Content-Length") or 0) + have
        if have:
            log(f"    resuming at {_fmt_mb(have)}")
        done, next_report = have, have + max(total // 10, 50_000_000)
        with open(dest, mode) as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if done >= next_report:
                    pct = f" ({100 * done / total:.0f}%)" if total else ""
                    log(f"    {_fmt_mb(done)}{pct}")
                    next_report = done + max(total // 10, 50_000_000)
    return dest


def roboflow_export_link(api_key, workspace, project, version, fmt="yolov8", wait_s=900,
                         log=print):
    """Ask Roboflow to prepare the export and return its zip link."""
    url = f"{ROBOFLOW_API}/{workspace}/{project}/{version}/{fmt}?api_key={api_key}&nocache=true"
    t0 = time.time()
    while True:
        with urllib.request.urlopen(url, timeout=120) as r:
            status, info = r.status, json.load(r)
        if status == 200 and "export" in info:
            return info["export"]["link"]
        if time.time() - t0 > wait_s:
            raise TimeoutError(f"Roboflow export not ready after {wait_s} s")
        log(f"    Roboflow is preparing the export ({100 * float(info.get('progress', 0)):.0f}%)")
        time.sleep(5)


def _http_reason(e, api_key=None):
    """Roboflow's own explanation from an HTTPError body (key redacted)."""
    try:
        body = e.read()[:300].decode(errors="replace")
    except Exception:
        body = ""
    if api_key:
        body = body.replace(api_key, "<key>")
    return f"HTTP {getattr(e, 'code', '?')} {body}".strip()


def _source_url(item, roboflow_key, log, max_versions=4):
    """Export link for a URL or Roboflow item. Roboflow sometimes refuses to
    export a project's newest version (HTTP 400, e.g. a version with heavy
    augmentation that the free plan cannot export); then older versions are
    tried, newest first."""
    if item["kind"] == "url":
        return item["url"]
    ws, proj, _ = fetch.ROBOFLOW[item["name"]]
    versions = fetch.roboflow_versions(roboflow_key, ws, proj)
    errors = []
    for v in versions[:max_versions]:
        log(f"    Roboflow {ws}/{proj} version {v}")
        try:
            return roboflow_export_link(roboflow_key, ws, proj, v, log=log)
        except urllib.error.HTTPError as e:
            if e.code not in (400, 403, 404):
                raise
            why = _http_reason(e, roboflow_key)
            errors.append(f"v{v}: {why}")
            log(f"    version {v} refused ({why}); trying an older version")
    raise RuntimeError("Roboflow refused every version tried: " + " | ".join(errors))


def run_queue(drive_root, roboflow_key=None, only=None, tmp_dir="/content/dl_tmp",
              retries=3, log=print, queue=None, url_resolver=None):
    """Download the queue sequentially. Returns a list of result dicts."""
    drive_root, tmp_dir = Path(drive_root), Path(tmp_dir)
    drive_root.mkdir(parents=True, exist_ok=True)     # first run: folder may not exist yet
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results = []
    items = [q for q in (queue or QUEUE) if not only or q["name"] in only]
    for i, item in enumerate(items, 1):
        dest = drive_root / item["dest"]
        log(f"[{i}/{len(items)}] {item['name']}: {item['about']}")
        res = dict(name=item["name"], dest=str(dest))
        try:
            if dest.exists() and zip_ok(dest):
                res.update(status="already in Drive", size=dest.stat().st_size)
                log(f"    already in Drive ({_fmt_mb(dest.stat().st_size)}), skipping")
                results.append(res)
                continue
            if item["kind"] == "roboflow" and not roboflow_key and url_resolver is None:
                res.update(status="skipped: no ROBOFLOW_API_KEY in Colab Secrets")
                log("    skipped: add ROBOFLOW_API_KEY to Colab Secrets to get this one")
                results.append(res)
                continue
            part = tmp_dir / (Path(item["dest"]).name + ".part")
            last_err = None
            for attempt in range(1, retries + 1):
                try:
                    url = (url_resolver or _source_url)(item, roboflow_key, log)
                    need = _remote_size(url)
                    free = shutil.disk_usage(drive_root).free
                    if need and need > free:
                        raise OSError(f"not enough Drive space: need {_fmt_mb(need)}, "
                                      f"free {_fmt_mb(free)}")
                    download_resumable(url, part, log=log)
                    if not zip_ok(part):
                        part.unlink(missing_ok=True)
                        raise IOError("downloaded file is not a valid zip")
                    break
                except Exception as e:
                    if "not enough Drive space" in str(e):
                        raise                      # retrying won't make room
                    last_err = e
                    log(f"    attempt {attempt} failed: {e}")
                    time.sleep(min(60, 5 * attempt))
            else:
                raise RuntimeError(f"gave up after {retries} attempts: {last_err}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_in_drive = dest.with_name(dest.name + ".copying")
            shutil.copyfile(part, tmp_in_drive)          # copy, then rename: no half files
            os.replace(tmp_in_drive, dest)
            part.unlink(missing_ok=True)
            res.update(status="downloaded", size=dest.stat().st_size)
            log(f"    saved to Drive: {item['dest']} ({_fmt_mb(dest.stat().st_size)})")
        except Exception as e:
            res.update(status=f"FAILED: {e}")
            log(f"    FAILED: {e} -- moving on to the next dataset")
        results.append(res)

    log("\nSummary")
    for r in results:
        size = f" ({_fmt_mb(r['size'])})" if r.get("size") else ""
        log(f"  {r['name']:<18} {r['status']}{size}")
    log_path = drive_root / "cache" / "download_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps({"finished": datetime.datetime.now().isoformat(
        timespec="seconds"), "results": results}, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser(description="Download all datasets into Drive, in order")
    ap.add_argument("--drive", default="/content/drive/MyDrive/rakshak")
    ap.add_argument("--only", nargs="*", help="names from QUEUE")
    ap.add_argument("--tmp", default="/content/dl_tmp")
    a = ap.parse_args()
    run_queue(a.drive, os.environ.get("ROBOFLOW_API_KEY"), a.only, a.tmp)


if __name__ == "__main__":
    main()
