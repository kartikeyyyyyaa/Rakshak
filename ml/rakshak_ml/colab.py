"""Helpers behind notebooks/train_colab.ipynb (kept here so they are tested).

build_config()   download the selected datasets, return a prepare.py config
publish()        copy a finished run's model + reports into the git repo and push
"""

import datetime
import json
import shutil
import subprocess
from pathlib import Path

import yaml

from rakshak_ml.data import fetch


def build_config(selection, work, cache=None, roboflow_key=None, own_zips=(), extra_zips=(),
                 base="configs/colab_public.yaml"):
    """selection: names from {"visdrone_train", "visdrone_val", "heridal",
    "seadronessee", "uav_sar_human", "kios"}. own_zips: zips of OUR labelled
    flights (5-class scheme). extra_zips: other labelled zips, e.g. SARD.
    """
    cfg = yaml.safe_load(Path(base).read_text())
    opts = cfg.pop("dataset_options", {})
    raw = Path(work) / "raw"
    sources = []
    vd = [s for s in ("train", "val") if f"visdrone_{s}" in selection]
    if vd:
        sources += fetch.fetch_visdrone(raw / "visdrone", vd, cache_dir=cache)
    for name in ("heridal", "seadronessee", "uav_sar_human"):
        if name in selection:
            cached = Path(cache) / "roboflow" / f"{name}.zip" if cache else None
            if cached and cached.exists():
                # put there by notebooks/download_datasets.ipynb: no key needed
                print(f"[data] {name}: using {cached}")
                sources += fetch.fetch_local_zip(cached, raw / "roboflow", name)
                continue
            if not roboflow_key:
                raise SystemExit(f"{name}: not in Drive cache and no ROBOFLOW_API_KEY. Run "
                                 "notebooks/download_datasets.ipynb or add the key")
            sources.append(fetch.fetch_roboflow(roboflow_key, name, raw / "roboflow"))
    if "kios" in selection:
        sources += fetch.fetch_kios(raw, cache_dir=cache)
    for i, z in enumerate(own_zips):
        for s in fetch.fetch_local_zip(z, raw / "own", f"own{i}"):
            s.update(classes="own", group="parent", **opts.get("own", {}))
            sources.append(s)
    for z in extra_zips:
        sources += fetch.fetch_local_zip(z, raw / "extra", Path(z).stem.lower())
    for s in sources:
        s.update(opts.get(s["name"], {}))
        if s["name"].startswith("kios") and s.get("split") == "train":
            s.update(opts.get("kios_train", {}))
    cfg["sources"] = sources
    return cfg


def _git(args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def is_better(new_dir, old_dir):
    """Accept a model only if it beats the previous one on the SAME frames:
    higher recall at the scout operating point (same false-alarm budget)."""
    new, old = summary(new_dir), summary(old_dir)
    return new["recall"] > old["recall"], new, old


def publish(repo_dir, run_name, weights_dir, eval_dirs, compare_md, token=None,
            remote="https://github.com/kartikeyyyyyaa/Rakshak", push=True, accepted=True):
    """Copy model + reports into the repo, commit, optionally push.

    accepted=False: the run did not beat the baseline -- reports are kept
    (so the team can see why) but the weights are NOT published.

    models/public_pretrain/<run_name>/  selected.pt, selected.onnx, thresholds.json,
                                        model_meta.json
    docs/results/<run_name>/            report.md, metrics.json per eval + comparison.md
    """
    repo = Path(repo_dir)
    weights_dir = Path(weights_dir)
    mdir = repo / "models" / "public_pretrain" / run_name
    rdir = repo / "docs" / "results" / run_name
    mdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    for f in (("selected.pt", "selected.onnx", "model_meta.json") if accepted
              else ("model_meta.json",)):
        if (weights_dir / f).exists():
            shutil.copy2(weights_dir / f, mdir / f)
    for name, d in eval_dirs.items():
        d = Path(d)
        for f in ("report.md", "metrics.json", "pr_sweep.csv"):
            if (d / f).exists():
                shutil.copy2(d / f, rdir / f"{name}_{f}")
        if name == "trained" and (d / "thresholds.json").exists():
            shutil.copy2(d / "thresholds.json", mdir / "thresholds.json")
    (rdir / "comparison.md").write_text(compare_md)
    verdict = ("ACCEPTED: better than the baseline on the held-out frames." if accepted else
               "REJECTED: not better than the baseline on the held-out frames, so the "
               "weights are not published. See the comparison for why.")
    (mdir / "README.md").write_text(
        f"# {run_name}\n\n**{verdict}**\n\nTraining run ({datetime.date.today()}). "
        "A start point for fine-tuning on our own flights -- NOT a mission model until it "
        "passes the gates on our own held-out flight. Results: "
        f"`docs/results/{run_name}/comparison.md`.\n")
    _git(["add", str(mdir), str(rdir)], repo)
    status = _git(["status", "--porcelain"], repo)
    if not status:
        print("[publish] nothing new to commit")
        return
    _git(["-c", "user.name=rakshak-colab", "-c", "user.email=rakshak-colab@users.noreply.github.com",
          "commit", "-m", f"Training run {run_name} ({'accepted' if accepted else 'rejected'}): "
          "evaluation" + (" + model" if accepted else "")], repo)
    if push:
        if not token:
            raise SystemExit("set GITHUB_TOKEN in Colab Secrets to push")
        url = remote.replace("https://", f"https://x-access-token:{token}@")
        subprocess.check_call(["git", "push", url, "HEAD:main"], cwd=repo)
        print(f"[publish] pushed {run_name}")


def summary(eval_dir):
    m = json.loads((Path(eval_dir) / "metrics.json").read_text())
    return {k: m["scout"].get(k) for k in ("thr", "recall", "precision", "fp_per_ha")}
