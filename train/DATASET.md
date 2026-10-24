# Getting the aerial SAR training data

The detector is only as good as its data. COCO's "person" class is mostly
upright people at eye level; you need **people seen from above, small, prone,
against outdoor/flood-like backgrounds**. Below are the real public datasets
for this, roughly easiest-first. Check each licence before use; most are free
for research with registration.

| Dataset | What it is | Access |
| --- | --- | --- |
| **SARD** | Search-And-Rescue Dataset: ~2k images of people in SAR poses (standing, sitting, **lying down**) in non-urban terrain, box-annotated | IEEE DataPort — search "SARD person detection" |
| **HERIDAL** | High-res aerial images for SAR over Mediterranean terrain, with person annotations; a long-standing SAR benchmark | Search "HERIDAL dataset" (university lab page) |
| **WiSARD** | Wilderness SAR: large **visual + thermal** frame set from real flights — useful if you add a thermal camera | sites.google.com/uw.edu/wisard |
| **VisDrone** | Big general aerial dataset with `pedestrian` / `people` classes — great for extra small-person volume and pretraining | github.com/VisDrone/VisDrone-Dataset |
| **Roboflow Universe** | Many community "aerial person / SAR / drone person" sets already in **YOLO format** — fastest to start | universe.roboflow.com — search "aerial person" |

There is also a 2024-25 survey, *Aerial Person Detection for Search and
Rescue: Survey and Benchmarks* (Journal of Remote Sensing), which compares
these and is the best single map of the landscape.

## Target format (what `data.yaml` expects)

```
dataset/
  images/train/*.jpg    labels/train/*.txt
  images/val/*.jpg      labels/val/*.txt
```

Each `.txt` has one line per person: `0 cx cy w h`, all normalised to 0-1,
class `0` = person. Roboflow can export straight to this. For datasets in
Pascal-VOC XML or COCO JSON, convert with Ultralytics' converters or a short
script.

## Practical tips for THIS problem

- **Merge several datasets** into one `person` class. More varied small,
  overhead, prone people beats one clean source.
- **Tile large images for training too.** HERIDAL images are huge; slicing
  them into 1280 px tiles (with boxes remapped) turns tiny targets into
  trainable ones and multiplies your image count. The same `detector/tiling.py`
  logic applies.
- **Include dummies / mannequins if you can.** Half the competition
  "survivors" are dummies; a few images of prone mannequins from above help.
- **Optimise for recall, not mAP.** In SAR a missed person is the worst
  outcome; a false alarm just costs a wasted look. Pick the confidence
  threshold that maximises recall at an acceptable false-positive rate.
- **Validate on YOUR altitude.** Hold out images near 40-50 m — that is the
  regime the mission actually flies (see the build plan's physics table).
