"""Read datasets in their native annotation formats into one common form.

Every reader yields `Sample(image, boxes, group, source)` with boxes in
pixels. Supported formats:

  yolo      images/<...>/x.jpg + labels/<...>/x.txt, "cls cx cy w h" normalised
            (our own flights, Roboflow exports, SARD in YOLO form)
  voc       Pascal-VOC XML next to or beside the images (HERIDAL, SARD)
  coco      one COCO JSON file (TinyPerson, many exports)
  visdrone  VisDrone-DET txt: left,top,w,h,score,category,trunc,occl

Class handling is per source (configs/datasets.yaml):
  classes: own        -> our 5-class annotation scheme (rakshak_ml.classes)
  classes: [names]    -> these class names / ids count as person, pose unknown
"""

import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from rakshak_ml.boxes import GTBox
from rakshak_ml.classes import IGNORE, OWN_LABEL_TO_POSE, POSE_UNKNOWN

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Sample:
    image: str                       # absolute path
    boxes: list                      # [GTBox] persons
    group: str                       # split unit: site/session/flight
    source: str                      # source dataset name
    ignore: list = field(default_factory=list)   # [GTBox] regions to mask
    width: int = 0
    height: int = 0


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def group_of(rel_path, rule, source_name):
    """Derive the split group of an image from its path.

    rule: "source"         one group for the whole source
          "parent"         the image's parent directory name
          "parent:N"       the Nth parent (1 = immediate parent)
          "regex:<re>"     first capture group of <re> matched on the path
    """
    p = Path(rel_path)
    if rule == "source":
        return source_name
    if rule.startswith("parent"):
        n = int(rule.split(":")[1]) if ":" in rule else 1
        parts = p.parent.parts
        return f"{source_name}/{parts[-n]}" if len(parts) >= n else source_name
    if rule.startswith("regex:"):
        m = re.search(rule[len("regex:"):], str(rel_path))
        if not m:
            raise ValueError(f"group regex did not match {rel_path}")
        return f"{source_name}/{m.group(1)}"
    raise ValueError(f"unknown group rule {rule!r}")


PERSON_WORDS = ("person", "people", "human", "pedestrian", "swimmer", "victim")


def _person_pose(cls, classes):
    """Map a source class to (is_person, is_ignore, pose).

    classes: "own"     our 5-class scheme (rakshak_ml.classes)
             "all"     every box is a person
             "match"   class NAME contains a person word (PERSON_WORDS)
             [names]   these class names / ids are persons
    """
    if classes == "all":
        return True, False, POSE_UNKNOWN
    if classes == "match":
        n = str(cls).lower()
        return any(w in n for w in PERSON_WORDS), False, POSE_UNKNOWN
    if classes == "own":
        cls = int(cls)
        if cls == IGNORE:
            return False, True, None
        if cls in OWN_LABEL_TO_POSE:
            return True, False, OWN_LABEL_TO_POSE[cls]
        raise ValueError(f"unknown own-label class {cls}")
    wanted = {str(c).lower() for c in classes}
    return str(cls).lower() in wanted, False, POSE_UNKNOWN


def _walk_images(root):
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if Path(f).suffix.lower() in IMG_EXTS:
                yield Path(dirpath) / f


def read_yolo(root, classes, group_rule, name, images_dir="images", labels_dir="labels",
              names=None):
    """names: optional {id: class name} so `classes` can refer to names."""
    root = Path(root)
    img_root = root / images_dir
    for img in _walk_images(img_root):
        rel = img.relative_to(img_root)
        lbl = (root / labels_dir / rel).with_suffix(".txt")
        w, h = image_size(img)
        boxes, ignore = [], []
        if lbl.exists():
            for line in lbl.read_text().split("\n"):
                parts = line.split()
                if len(parts) < 5:
                    continue
                c, cx, cy, bw, bh = parts[0], *map(float, parts[1:5])
                if names is not None and classes != "own":
                    c = names.get(int(c), c)
                person, ign, pose = _person_pose(c, classes)
                b = GTBox((cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h, pose if pose is not None else -1)
                if person:
                    boxes.append(b)
                elif ign:
                    ignore.append(b)
        yield Sample(str(img.resolve()), boxes, group_of(rel, group_rule, name),
                     name, ignore, w, h)


def read_voc(root, classes, group_rule, name, images_dir=".", annotations_dir=None):
    root = Path(root)
    img_root = root / images_dir
    ann_root = root / annotations_dir if annotations_dir else img_root
    for img in _walk_images(img_root):
        rel = img.relative_to(img_root)
        xml = (ann_root / rel).with_suffix(".xml")
        w, h = image_size(img)
        boxes, ignore = [], []
        if xml.exists():
            for obj in ET.parse(xml).getroot().iter("object"):
                person, ign, pose = _person_pose(obj.findtext("name", ""), classes)
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                b = GTBox(*(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")),
                          pose if pose is not None else -1)
                if person:
                    boxes.append(b)
                elif ign:
                    ignore.append(b)
        yield Sample(str(img.resolve()), boxes, group_of(rel, group_rule, name),
                     name, ignore, w, h)


def read_coco(root, classes, group_rule, name, annotation_file="annotations.json",
              images_dir="."):
    root = Path(root)
    data = json.loads((root / annotation_file).read_text())
    cat_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    by_img = {}
    for a in data.get("annotations", []):
        by_img.setdefault(a["image_id"], []).append(a)
    for im in data["images"]:
        rel = Path(im["file_name"])
        path = root / images_dir / rel
        if not path.exists():
            continue
        w, h = im.get("width"), im.get("height")
        if not w or not h:
            w, h = image_size(path)
        boxes, ignore = [], []
        for a in by_img.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            b = GTBox(x, y, x + bw, y + bh, POSE_UNKNOWN)
            if a.get("ignore") or a.get("iscrowd"):
                ignore.append(b)
                continue
            person, ign, _ = _person_pose(cat_name.get(a["category_id"], a["category_id"]),
                                          classes)
            if person:
                boxes.append(b)
            elif ign:
                ignore.append(b)
        yield Sample(str(path.resolve()), boxes, group_of(rel, group_rule, name),
                     name, ignore, w, h)


# VisDrone-DET categories: 0 ignored region, 1 pedestrian, 2 people, 3+ vehicles
VISDRONE_PERSON = {1, 2}


def read_visdrone(root, classes, group_rule, name, images_dir="images",
                  annotations_dir="annotations"):
    root = Path(root)
    img_root = root / images_dir
    for img in _walk_images(img_root):
        rel = img.relative_to(img_root)
        ann = (root / annotations_dir / rel).with_suffix(".txt")
        w, h = image_size(img)
        boxes, ignore = [], []
        if ann.exists():
            for line in ann.read_text().split("\n"):
                parts = [p for p in line.replace(" ", "").split(",") if p != ""]
                if len(parts) < 6:
                    continue
                x, y, bw, bh, score, cat = (int(float(v)) for v in parts[:6])
                b = GTBox(x, y, x + bw, y + bh, POSE_UNKNOWN)
                if cat == 0 or score == 0:
                    ignore.append(b)
                elif cat in VISDRONE_PERSON:
                    boxes.append(b)
        yield Sample(str(img.resolve()), boxes, group_of(rel, group_rule, name),
                     name, ignore, w, h)


def read_roboflow(root, classes, group_rule, name, splits=("train", "valid", "test")):
    """Roboflow "YOLOv8" export: <root>/data.yaml + <split>/images, <split>/labels.

    Each Roboflow split becomes its own group, "<name>/<split>", so configs
    can route it with split.val_groups / split.test_groups. A split whose
    images have no labels at all (e.g. a hidden challenge test set) is
    skipped: scoring it would count every detection as a false alarm.
    """
    import yaml
    root = Path(root)
    meta = yaml.safe_load((root / "data.yaml").read_text())
    names = meta.get("names", {})
    if isinstance(names, list):
        names = dict(enumerate(names))
    for sp in splits:
        if not (root / sp / "images").exists():
            continue
        lbl_dir = root / sp / "labels"
        if not lbl_dir.exists() or not any(f.stat().st_size for f in lbl_dir.glob("*.txt")):
            print(f"[skip] {name}/{sp}: no labels")
            continue
        for smp in read_yolo(root / sp, classes, "source", name, names=names):
            smp.group = f"{name}/{sp}" if group_rule == "source" else group_of(
                Path(smp.image).relative_to((root / sp / "images").resolve()), group_rule, name)
            yield smp


READERS = {"yolo": read_yolo, "voc": read_voc, "coco": read_coco, "visdrone": read_visdrone,
           "roboflow": read_roboflow}


def read_source(cfg):
    """Read one source entry from configs/datasets.yaml."""
    kw = dict(cfg.get("reader_args", {}))
    reader = READERS[cfg["format"]]
    return list(reader(cfg["path"], cfg.get("classes", ["person"]),
                       cfg.get("group", "source"), cfg["name"], **kw))
