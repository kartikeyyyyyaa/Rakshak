"""Download public aerial-person datasets and turn them into dataset sources.

Used by notebooks/train_colab.ipynb (Colab has open internet; the training
workspace may not). Every fetcher returns a list of source dicts for
configs/datasets.yaml-style `sources:` entries, already pointing at the
downloaded files. Nothing here decides train/val/test except where a
dataset ships its own split; routing is done with split groups.

Datasets (check each licence before use; all below allow research use):
  VisDrone2019-DET   Ultralytics GitHub mirror            pedestrian/people
  HERIDAL            Roboflow (brook-6frnw/heridal-frmmn)  CC BY 4.0, wilderness SAR, 40-65 m
  SeaDronesSee v2    Roboflow mirror                       swimmers in open water
  UAV-SAR-Human      Roboflow (hamzaghitri/...)            CC BY 4.0, 15/30 m, 45/90 deg
  KIOS small-person  Zenodo 7740081                        CC BY 4.0, 2092/523/521 images
  any zip you drop in Google Drive (SARD, our own flights) via fetch_local_zip
"""

import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

VISDRONE_URL = ("https://github.com/ultralytics/assets/releases/download/v0.0.0/"
                "VisDrone2019-DET-{split}.zip")
KIOS_URLS = {
    "Images.zip": "https://zenodo.org/records/7740081/files/Images.zip?download=1",
    "Annotations.zip": "https://zenodo.org/records/7740081/files/Annotations.zip?download=1",
}

ROBOFLOW = {
    # name: (workspace, project, role)
    "heridal": ("brook-6frnw", "heridal-frmmn", "sar"),
    "seadronessee": ("ahmed-alazzani", "seadronesee-v2", "water"),
    "uav_sar_human": ("hamzaghitri", "uav-sar-human-detection-dataset", "external_test"),
}


def _download(url, dest, quiet=False):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"[get] {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    return dest


def _unzip(zp, dest):
    dest = Path(dest)
    marker = dest / f".unzipped_{Path(zp).name}"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(dest)
    marker.touch()
    return dest


# ---------------------------------------------------------------- VisDrone
def fetch_visdrone(root, splits=("train", "val"), cache_dir=None):
    """cache_dir: keep the zips there (e.g. Google Drive) so a new Colab
    session doesn't download again; files are always extracted under root."""
    root = Path(root)
    cache = Path(cache_dir) if cache_dir else root
    out = []
    for sp in splits:
        zp = _download(VISDRONE_URL.format(split=sp), cache / f"VisDrone2019-DET-{sp}.zip")
        _unzip(zp, root)
        out.append(dict(name=f"visdrone_{sp}", path=str(root / f"VisDrone2019-DET-{sp}"),
                        format="visdrone", group="regex:^(\\d{7})_", scale="auto"))
    return out


# ---------------------------------------------------------------- Roboflow
def roboflow_latest_version(api_key, workspace, project):
    url = f"https://api.roboflow.com/{workspace}/{project}?api_key={api_key}"
    with urllib.request.urlopen(url) as r:
        meta = json.load(r)
    versions = [int(str(v["id"]).rsplit("/", 1)[-1]) for v in meta.get("versions", [])]
    if not versions:
        raise RuntimeError(f"{workspace}/{project}: no published versions")
    return max(versions)


def fetch_roboflow(api_key, name, root, version=None, fmt="yolov8"):
    """Download one Roboflow Universe dataset (YOLOv8 export) -> source dict."""
    ws, proj, _ = ROBOFLOW[name]
    dest = Path(root) / name
    if not (dest / "data.yaml").exists():
        from roboflow import Roboflow            # pip install roboflow
        v = version or roboflow_latest_version(api_key, ws, proj)
        print(f"[roboflow] {ws}/{proj} v{v}")
        Roboflow(api_key=api_key).workspace(ws).project(proj).version(v).download(
            fmt, location=str(dest), overwrite=True)
    return dict(name=name, path=str(dest), format="roboflow", classes="match",
                group="source", scale="auto")


# ---------------------------------------------------------------- KIOS / generic
def find_coco_jsons(root):
    hits = []
    for p in Path(root).rglob("*.json"):
        try:
            with open(p) as f:
                head = f.read(4096)
            if '"images"' in head or '"annotations"' in head or '"categories"' in head:
                d = json.loads(p.read_text())
                if isinstance(d, dict) and "images" in d and "annotations" in d:
                    hits.append(p)
        except Exception:
            continue
    return sorted(hits)


def _guess_split(path):
    s = str(path).lower()
    for key, sp in (("test", "test"), ("val", "val"), ("train", "train")):
        if key in Path(s).name or f"/{key}" in s:
            return sp
    return None


def coco_sources(root, name):
    """One source per COCO json found under root, with its image folder resolved."""
    root = Path(root)
    out = []
    for js in find_coco_jsons(root):
        d = json.loads(js.read_text())
        if not d["images"]:
            continue
        first = Path(d["images"][0]["file_name"])
        match = next(root.rglob(first.name), None)
        if match is None:
            print(f"[warn] {js}: cannot find image {first.name}; skipped")
            continue
        img_root = Path(str(match)[: -len(str(first))]) if str(match).endswith(str(first)) \
            else match.parent
        sp = _guess_split(js)
        src = dict(name=f"{name}_{sp or js.stem}", path=str(root), format="coco",
                   classes="match", group="source", scale="auto",
                   reader_args=dict(annotation_file=str(js.relative_to(root)),
                                    images_dir=str(img_root.relative_to(root))
                                    if img_root != root else "."))
        if sp:
            src["split"] = sp
        out.append(src)
    return out


def fetch_kios(root, cache_dir=None):
    root = Path(root) / "kios"
    cache = Path(cache_dir) / "kios" if cache_dir else root
    for fn, url in KIOS_URLS.items():
        _unzip(_download(url, cache / fn), root)
    srcs = coco_sources(root, "kios")
    if not srcs:
        raise RuntimeError("KIOS: no COCO json found after unzip -- inspect the folder "
                           f"tree under {root} and add a source by hand")
    return srcs


def detect_sources(root, name):
    """Best-effort format detection for a dataset folder (e.g. SARD from Drive)."""
    root = Path(root)
    if (root / "data.yaml").exists() and any((root / s / "images").exists()
                                              for s in ("train", "valid", "test")):
        return [dict(name=name, path=str(root), format="roboflow", classes="match",
                     group="source", scale="auto")]
    cs = coco_sources(root, name)
    if cs:
        return cs
    if next(root.rglob("*.xml"), None) is not None:
        return [dict(name=name, path=str(root), format="voc",
                     classes=["person", "human", "people", "victim"], group="parent",
                     scale="auto")]
    if (root / "images").exists() and (root / "labels").exists():
        return [dict(name=name, path=str(root), format="yolo", classes="all",
                     group="parent", scale="auto")]
    raise RuntimeError(f"{root}: could not detect the annotation format")


def fetch_local_zip(zip_path, root, name):
    """A zip you put in Google Drive (SARD, our own labelled flights, ...)."""
    dest = Path(root) / name
    _unzip(zip_path, dest)
    return detect_sources(dest, name)


def disk_free_gb(path="/"):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9
