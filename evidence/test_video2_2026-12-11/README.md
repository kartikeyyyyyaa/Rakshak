# Test video 2 and the conditions sweep (11 Dec 2026)

Test video 1 (`tools/flood_test/`, 9 Dec) is clean daylight at 40 m. These two sets add the conditions
a real mission can meet. Both use the same real FloodNet flood photos and the same real people cut out
of held-out VisDrone frames as video 1. Every person's box is known in every frame.

The videos themselves are not in the repo (190 MB and 278 MB). They are on the team PC in
`rakshax/test_videos/`, and each can be rebuilt with one command.

## Test video 2: `flood_test_hard.mp4` (`tools/flood_test/compose_hard.py`)

The video runs 115 s at 2304 x 1296 and 30 fps. It shows 65 people in new places, on 8 scenes, one
condition per scene:

| Scene | Condition | People | Our model: recall at conf 0.15 / false alarms per frame / people found | YOLO26n (COCO, test only) |
| --- | --- | --- | --- | --- |
| 10169 | clean, flown at 34 m | 9 | 0.50 / 0.77 / 5 of 9 | 0.19 / 0.00 / 3 of 9 |
| 6287 | haze | 8 | 0.04 / 0.02 / 1 of 8 | 0.08 / 0.02 / 1 of 8 |
| 6598 | rain | 8 | 0.15 / 0.25 / 4 of 8 | 0.07 / 0.00 / 2 of 8 |
| 6629 | evening | 8 | 0.00 / 0.13 / 0 of 8 | 0.01 / 0.00 / 1 of 8 |
| 6630 | sun glare | 8 | 0.04 / 0.00 / 2 of 8 | 0.04 / 0.00 / 1 of 8 |
| 6279 | motion blur | 8 | 0.00 / 0.01 / 0 of 8 | 0.04 / 0.00 / 1 of 8 |
| 10165 | clean, flown at 46 m | 8 | 0.02 / 0.00 / 1 of 8 | 0.03 / 0.00 / 2 of 8 |
| 6333 | dusk + rain, 46 m | 8 | 0.28 / 0.12 / 4 of 8 | 0.11 / 0.00 / 1 of 8 |
| all | | 65 | recall 0.14, precision 0.63 | recall 0.07, precision 0.99 |

People in water are the weak spot: recall is 0.04 swimming, 0.08 waist-deep, 0.00 lying. In this video
each condition sits on its own scene, so a hard scene and a hard condition look the same. The sweep
below separates them.

```bash
python3 tools/flood_test/compose_hard.py /path/out      # needs the FloodNet photos + cut-outs (see compose.py)
python3 tools/flood_test/evaluate_video.py --video /path/out/flood_test_hard.mp4 \
    --labels /path/out/labels.json --weights selected.pt --name mymodel --step 6 --out eval
```

## Conditions sweep: `conditions_sweep.mp4` (`tools/flood_test/conditions_sweep.py`)

The sweep takes 375 frames of test video 1 and shows them once in each of 7 conditions, with the same
boxes. Any change in recall comes from the condition alone. Results at conf 0.15 (`sweep/by_condition.json`):

| Condition | Our model: recall / false alarms per frame | YOLO26n |
| --- | --- | --- |
| clean | 0.21 / 0.22 | 0.13 / 0.01 |
| haze | 0.15 / 0.19 | 0.12 / 0.02 |
| rain | 0.26 / **0.42** | 0.05 / 0.02 |
| evening | 0.20 / 0.17 | 0.11 / 0.18 |
| glare | 0.20 / 0.26 | 0.15 / 0.01 |
| **motion blur** | **0.04** / 0.19 | 0.04 / 0.02 |
| dusk + rain | 0.13 / 0.42 | 0.04 / 0.18 |

**What this changes in training.** Motion blur removes most of what the model finds, and rain streaks
double its false alarms. Neither appears in the public training sets. `ml/rakshak_ml/data/weather.py`
now gives 25 % of the training tiles one of blur, haze, rain, low light or glare
(`target.weather_aug` in `ml/configs/*.yaml`). Validation and test tiles are left untouched.
`weather_tiles.jpg` shows one tile in each effect.

The model scored here is the CPU-trained 4-epoch model. These sets are the before-and-after check
for the GPU training: run both again on the new `selected.pt`.
