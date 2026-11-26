# Datasets

Each source's role in training, and its terms. **Check every licence yourself before
publishing results or models.** Use for the NIDAR competition is research/educational.

| Dataset | What it adds | Role | Access in the notebook | Licence / terms |
| --- | --- | --- | --- | --- |
| **Our own flights** (40 m + 15 m) | Our camera, height, sites, mannequins, decoys | Train + **the test that counts** | `OWN_DATA_ZIPS` (zip on Drive) | Ours (with consent of every volunteer) |
| [HERIDAL](https://universe.roboflow.com/brook-6frnw/heridal-frmmn) | Wilderness search-and-rescue, people from 40–65 m | Train, val, test | Roboflow key | CC BY 4.0 (Roboflow page) |
| [KIOS small-object aerial person](https://zenodo.org/records/7740081) | 2,092 / 523 / 521 drone images of small people (campus + civil-defence exercises) | Train, val, test | direct download | CC BY 4.0 |
| [SeaDronesSee v2](https://universe.roboflow.com/ahmed-alazzani/seadronesee-v2) (Roboflow mirror) | Swimmers in open water, closest to flood victims in water | Train, val, test | Roboflow key | Not stated on the dataset site. Check with the authors. |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | Large urban drone set, many small pedestrians (oblique views) | Train only (volume) | direct (Ultralytics GitHub mirror) | Academic use. See the VisDrone terms. |
| [UAV-SAR-Human](https://universe.roboflow.com/hamzaghitri/uav-sar-human-detection-dataset) | 300 frames at 15/30 m, straight down and 45° | **Outside test only**, never trained on | Roboflow key | CC BY 4.0 |
| SARD | Actors in SAR poses (lying, sitting) in grass, quarry, forest | Train | Download from IEEE DataPort (free login), zip to Drive → `EXTRA_ZIPS` | See IEEE DataPort page |
| NOMAD | Occluded people at 5 distances, incl. swimming/drowning routines | Train (optional) | Google Drive folder from github.com/ArtRuss/NOMAD → zip → `EXTRA_ZIPS` | No licence stated. Ask the authors. |

## Not used, and why

- **YouTube / random drone videos**: no labels. Auto-labelling with our own model would teach it
  its own mistakes, the footage doesn't match our camera or height, and the platform's terms
  don't allow downloading.
- **TinyPerson**: tiny people at sea from very far away, hosted on Google Drive/Baidu. It can
  be added later through `EXTRA_ZIPS` if recall on the smallest people stays low.

## How sources are combined

`rakshak_ml/data/prepare.py` rescales every source to our flight resolution (2.25 cm/px), cuts
the same 640 px tiles the drone uses, and keeps whole flights/splits apart. The training-only
cap (`max_images`) stops the big urban set from swamping the search-and-rescue data.
