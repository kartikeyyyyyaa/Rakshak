# Training on Google Colab

[**Open the notebook in Colab**](https://colab.research.google.com/github/kartikeyyyyyaa/Rakshak/blob/main/ml/notebooks/train_colab.ipynb)

## Step 0: download all datasets to Drive (once, optional but recommended)

[**Open the download notebook in Colab**](https://colab.research.google.com/github/kartikeyyyyyaa/Rakshak/blob/main/ml/notebooks/download_datasets.ipynb)

*Runtime → Run all*. It downloads HERIDAL, UAV-SAR-Human, KIOS, SeaDronesSee and VisDrone
**one after another** into *My Drive › rakshak › cache*. It skips anything already there,
resumes interrupted files, retries failures, checks Drive space first, and prints a summary.
No GPU needed. The three Roboflow datasets need `ROBOFLOW_API_KEY` in Colab Secrets. Once
they're in Drive, the training notebook needs no key for them.

## One-time setup (about 10 minutes)

1. **Roboflow key** (free): sign up at roboflow.com → *Settings → API Keys* → copy the private key.
2. **GitHub token** (optional, so Colab can push results): github.com → *Settings → Developer
   settings → Personal access tokens → Fine-grained tokens → Generate new token*.
   *Repository access: Only select repositories → Rakshak*.
   *Permissions → Repository permissions → Contents: Read and write*. Copy the token.
3. Open the notebook (link above) → click the **key icon** in the left bar (*Secrets*) → add
   `ROBOFLOW_API_KEY` and `GITHUB_TOKEN`, and switch on **Notebook access** for both.
4. *Runtime → Change runtime type → **T4 GPU** → Save.*

## Every run

1. Check the **Settings** cell (datasets, model, epochs, run name).
2. *Runtime → **Run all***. Keep the tab open. Free Colab stops idle or very long sessions.
3. If it disconnects: reconnect → **Run all** again. Downloads are cached on Drive, the
   dataset is rebuilt identically, and training **continues from the last finished epoch**.
   A run that already finished is not trained again.

## What you get

All in *Google Drive → rakshak/*:

| Folder | Contents |
| --- | --- |
| `runs/<run>/weights/` | `selected.pt` (the model), `selected.onnx`, `model_meta.json`, training curves |
| `reports/<run>/baseline/`, `trained/` | Mission evaluation on the held-out frames: report, thresholds, misses and false-alarm crops |
| `reports/<run>/comparison.md` | Off-the-shelf model vs our trained model, overall, per dataset and per person size |
| `deploy/<run>/` | Deploy bundle (ONNX + thresholds + checksum) |

The notebook pushes to GitHub **only if the trained model beats the baseline** on the same
held-out frames (`models/public_pretrain/<run>/` + `docs/results/<run>/`). Otherwise it
pushes the reports, marked as rejected, and leaves the weights out.

## Suggested runs

| Run | Settings | Purpose |
| --- | --- | --- |
| `public_v1` | all public datasets, yolo26n, 60 epochs | Learn people-from-above. The start point for everything else. |
| `public_s_v1` | same, yolo26s | Bigger model. Keep it only if the on-Pi benchmark still reaches 3 frames/s. |
| `own_v1` | `OWN_DATA_ZIPS` = our flights, `START_FROM` = public_v1's `selected.pt`, 40 epochs | **The mission model.** Judged on our own held-out flight. |

Each run takes roughly 4–8 hours on a free T4 with all datasets. To try things faster, untick
VisDrone and SeaDronesSee first.
