# Annotation guide

Use any tool that exports **YOLO 1.1** text files (CVAT, Label Studio,
Roboflow). One `.txt` per image, same name, same sub-folder under `labels/`.

## Classes

| Id | Class | Use for |
| --- | --- | --- |
| 0 | `person_lying` | Lying or prone person, face up or down, any orientation |
| 1 | `person_sitting` | Sitting, kneeling, crouching |
| 2 | `person_standing` | Standing or walking (from above: head and shoulders) |
| 3 | `ignore` | A region you can't label honestly (see below) |
| 4 | `dummy` | A mannequin or dummy, any pose |

All of 0, 1, 2 and 4 become the single class `person` for training. The
split only lets us measure recall per pose and for mannequins. Class 3 is
greyed out in training and ignored in evaluation.

## Boxes

- **Tight** around the visible body, including arms and legs. Don't
  include the shadow.
- **One box per person**, even when people touch.
- **Partly hidden** (water, a tree, a sheet): box the visible part if at
  least ~30% of the person shows. If less, or you can't tell whether it is
  a person, draw an `ignore` box over the area.
- **Cut by the frame edge**: box the visible part.
- **Decoys** (clothes, tarps, logs, bags): **don't label them.** They're
  what the model must learn to ignore.
- People too small or blurred to be sure of: `ignore`.

## Quality control

- A second person re-checks 10% of the images. Disagreements go in a short
  log, and the rules here get updated.
- Run `python -m rakshak_ml.data.prepare ...` after each labelling batch.
  The dataset report shows counts per site, session and split. A sudden
  drop in people per frame usually means labels were saved to the wrong
  folder.
- After each training round, label the `misses/` and `false_alarms/` crops
  from `reports/.../` first. Those are the examples the model gets wrong.
