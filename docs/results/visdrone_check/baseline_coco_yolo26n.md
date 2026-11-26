# Evaluation report

Model `/home/claude/weights/yolo26n.pt` (pt) on 64 held-out frames (1236 people), 0.764 s/frame on this machine.

## Operating points

| Stage | Threshold | Recall | Precision | False alarms / ha | False alarms / frame |
| --- | --- | --- | --- | --- | --- |
| Scout (recall-first) | 0.45 | 12.2% | 95.6% | 2.08 | 0.11 |
| Confirm (precision-first) | 0.45 | 12.2% | 95.6% | 2.08 | 0.11 |

## Acceptance gates (at the scout threshold)

| Gate | Target | Value | Result |
| --- | --- | --- | --- |
| recall_overall | >= 0.9 | 12.2% | **FAIL** |
| recall_lying | >= 0.9 | n/a | **NO DATA** |
| recall_sitting | >= 0.85 | n/a | **NO DATA** |
| recall_standing | >= 0.8 | n/a | **NO DATA** |
| recall_dummy | >= 0.9 | n/a | **NO DATA** |
| fp_per_ha | <= 3.0 | 2.08 | **PASS** |

## Recall by pose

| | People | Found | Recall |
| --- | --- | --- | --- |
| unknown | 1236 | 151 | 12.2% |

## Recall by person size

| | People | Found | Recall |
| --- | --- | --- | --- |
| 0-16 px | 277 | 0 | 0.0% |
| 16-32 px | 634 | 31 | 4.9% |
| 32-64 px | 318 | 114 | 35.8% |
| 64-inf px | 7 | 6 | 85.7% |

## Recall by source

| | People | Found | Recall |
| --- | --- | --- | --- |
| visdrone_val | 1236 | 151 | 12.2% |

## Recall by flight / group

| | People | Found | Recall |
| --- | --- | --- | --- |
| visdrone_val/0000276 | 199 | 14 | 7.0% |
| visdrone_val/0000327 | 514 | 61 | 11.9% |
| visdrone_val/0000330 | 523 | 76 | 14.5% |

Misses at the scout threshold: 1085. False alarms: 7. Crops in `misses/` and `false_alarms/` -- label these first next round.
