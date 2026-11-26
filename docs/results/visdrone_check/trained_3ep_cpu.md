# Evaluation report

Model `runs/visdrone_smoke/weights/selected.pt` (pt) on 64 held-out frames (1236 people), 0.675 s/frame on this machine.

## Operating points

| Stage | Threshold | Recall | Precision | False alarms / ha | False alarms / frame |
| --- | --- | --- | --- | --- | --- |
| Scout (recall-first) | 0.55 | 12.1% | 97.4% | 1.19 | 0.06 |
| Confirm (precision-first) | 0.55 | 12.1% | 97.4% | 1.19 | 0.06 |

## Acceptance gates (at the scout threshold)

| Gate | Target | Value | Result |
| --- | --- | --- | --- |
| recall_overall | >= 0.9 | 12.1% | **FAIL** |
| recall_lying | >= 0.9 | n/a | **NO DATA** |
| recall_sitting | >= 0.85 | n/a | **NO DATA** |
| recall_standing | >= 0.8 | n/a | **NO DATA** |
| recall_dummy | >= 0.9 | n/a | **NO DATA** |
| fp_per_ha | <= 3.0 | 1.19 | **PASS** |

## Recall by pose

| | People | Found | Recall |
| --- | --- | --- | --- |
| unknown | 1236 | 150 | 12.1% |

## Recall by person size

| | People | Found | Recall |
| --- | --- | --- | --- |
| 0-16 px | 277 | 2 | 0.7% |
| 16-32 px | 634 | 57 | 9.0% |
| 32-64 px | 318 | 89 | 28.0% |
| 64-inf px | 7 | 2 | 28.6% |

## Recall by source

| | People | Found | Recall |
| --- | --- | --- | --- |
| visdrone_val | 1236 | 150 | 12.1% |

## Recall by flight / group

| | People | Found | Recall |
| --- | --- | --- | --- |
| visdrone_val/0000276 | 199 | 13 | 6.5% |
| visdrone_val/0000327 | 514 | 67 | 13.0% |
| visdrone_val/0000330 | 523 | 70 | 13.4% |

Misses at the scout threshold: 1086. False alarms: 4. Crops in `misses/` and `false_alarms/` -- label these first next round.
