# AIML workflow: from raw flights to a model on the drone

Each step has a command and a gate. Don't move on until the gate passes.

## 0. Setup

```bash
git clone https://github.com/kartikeyyyyyaa/Rakshak && cd Rakshak/ml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"            # training machine
python -m unittest discover -s tests -t .
```

Training needs a GPU. **Easiest: the Colab notebook does steps 1–6 for you**
([docs/COLAB.md](COLAB.md)). By hand: a free Colab or Kaggle T4 is enough for YOLO26n/s on
a few thousand tiles: about 1–2 min per epoch, versus about 4 min per epoch
on a 2-core CPU for only 15% of the VisDrone check set. Mount the dataset
folder, clone this repo, run the same commands.

## 1. Get the data

- **Own flights**: see `DATA_COLLECTION.md` and `ANNOTATION_GUIDE.md`. Put
  them in `data/raw/own_40m/` and `data/raw/own_15m/`.
- **Public** (optional, adds variety):
  - SARD: IEEE DataPort, doi `10.21227/ahxm-k331` (free registration) → `data/raw/sard/`
  - HERIDAL: from its authors' lab page → `data/raw/heridal/`
  - VisDrone-DET train: `curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip` → `data/raw/visdrone/`
  - TinyPerson: github.com/ucas-vg/TinyBenchmark → `data/raw/tinyperson/`

  Check each licence. Most are free for research and non-commercial use.

## 2. Build the dataset

```bash
python -m rakshak_ml.data.prepare --config configs/datasets.yaml --out data/built
```

Gate: `data/built/dataset_report.md` shows people in train **and** val,
and at least one **test** flight of our own.

## 3. Train

```bash
python -m rakshak_ml.train --config configs/train.yaml            # yolo26n
python -m rakshak_ml.train --config configs/train.yaml --model yolo26s.pt --name sar_s
```

Output: `runs/<name>/weights/selected.pt` and `model_meta.json`.

## 4. Evaluate on the held-out flight, as flown

```bash
python -m rakshak_ml.evaluate --weights runs/sar/weights/selected.pt \
    --frames data/built/test_frames --out reports/sar_test
```

Gate: every gate in `reports/sar_test/report.md` is **PASS**. If not,
label the `misses/` and `false_alarms/` crops, fly more where the model is
weak (the per-size and per-pose tables show where), rebuild, retrain.

## 5. Export

```bash
python -m rakshak_ml.export onnx --weights runs/sar/weights/selected.pt
# on Linux x86_64 with the Hailo Dataflow Compiler (v3.x) installed:
python -m rakshak_ml.export hailo --weights runs/sar/weights/selected.pt \
    --calib data/built/calib.yaml --arch hailo8        # hailo8l for the 13 TOPS HAT
```

## 6. Check the exported model, then bundle

INT8 shifts scores, so re-evaluate the *exported* model and use its
thresholds. Run the Hailo version on the Pi (`sudo apt install hailo-all`):

```bash
python -m rakshak_ml.evaluate --weights runs/sar/weights/selected_hailo_model \
    --frames data/built/test_frames --out reports/sar_test_int8
python -m rakshak_ml.export bundle --model runs/sar/weights/selected_hailo_model \
    --thresholds reports/sar_test_int8/thresholds.json \
    --meta runs/sar/weights/model_meta.json
```

Gate: recall drops by no more than 3 points between `reports/sar_test` and
`reports/sar_test_int8`.

## 7. On the drone

```bash
python -m rakshak_ml.bench --weights models/deploy/rakshak_person_hailo_model --seconds 1800
python -m rakshak_ml.runtime.service --drone D1 --role scout          # scout
python -m rakshak_ml.runtime.service --drone D2 --role confirm        # each quad
```

Gate: the bench passes (≥ 3 frames/s for 30 min), then the joint tests in
`HANDOFF.md`.

## 8. Fill in the model card

Copy the numbers from steps 4–7 into `docs/MODEL_CARD.md` and commit it
with the bundle.
