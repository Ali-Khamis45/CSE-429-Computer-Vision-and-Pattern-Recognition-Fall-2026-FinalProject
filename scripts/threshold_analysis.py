"""Threshold analysis: does a threshold set from REAL images only fix the accuracy?

Model C ranks fake images well (best average precision) but at the usual
threshold of 0.5 it calls almost every fake of an unseen generator "real". This
script tests another threshold, placed with the REAL holdout images only (see
src/thresholds.py). Fake images of the test generators are never used for it.

Nothing is trained here. The script has two steps:

  1. For the main-table run of every model: compute the logit (the output
     before the sigmoid) of the 4,000 holdout images and of the test images of
     the 8 generators with the saved best.pt, and save them in
     runs/<run>/logits/<part>.csv. A run that has these files is skipped.
       - models on saved CLIP features (B, D): a few seconds
       - models on images (A, C): one pass over 20,000 images each, a few minutes
     The old files in runs/<run>/predictions/ hold scores rounded to 6 digits;
     for Model C most of them are 0.000..., too coarse for this analysis.
  2. Rebuild the report. src/report.py reads the logits and writes table T5
     (results/tables/T5_threshold) and a section of results/RESULTS.md.

Run:  .venv\\Scripts\\python scripts\\threshold_analysis.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd
import torch

# the model definitions come from the training scripts in this folder
import causal_clip
import causal_mask
import clip_lora
import resnet50
from src import config, metrics, runs, thresholds
from src.data import CropDataset, load_features, load_index, load_split
from src.lora import TrainableWeights
from src.report import load_finished_runs, main_run, write_results_md


def holdout_and_test_rows():
    """path, label and part of every image that is scored: the test images first, then the holdout.

    part = the generator name for a test image, "holdout" for a holdout image.
    """
    index, split = load_index(), load_split()
    test = index[index.split == "val"].assign(part=lambda rows: rows.generator)
    holdout = split[split.subset == "holdout"].assign(part="holdout")
    return pd.concat([test, holdout], ignore_index=True)[["path", "label", "part"]]


# ---- models on saved CLIP features: B, B + aug, D v1, D v2, D v2 + aug ----------

def feature_model(run_dir, cfg):
    """The model of best.pt as a function: CLIP features -> logits."""
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    if cfg["model"].startswith("linearprobe"):                     # Model B: one linear layer
        state = ckpt["model"]
        linear = torch.nn.Linear(state["weight"].shape[1], 1)
        linear.load_state_dict(state)
        return lambda x: linear(x).squeeze(1)
    state = ckpt["parts"]["model"]
    if cfg["model"] == "causalmask":                               # Model D v1
        model = causal_mask.MaskedClassifier(state["mask_logits"].shape[0], cfg["temperature"],
                                             cfg["mask_init_logit"])
        model.load_state_dict(state)
        model.eval()
        return lambda x: model(x)[0]
    model = causal_clip.CausalCLIP(state["classifier.weight"].shape[1], cfg["temperature"])   # Model D v2
    model.load_state_dict(state)
    return model.eval()


def logits_from_features(run_dir, cfg):
    """Logits of a model that works on the saved CLIP features. Returns path, label, part, logit."""
    model = feature_model(run_dir, cfg)
    holdout_paths = set(load_split().query("subset == 'holdout'").path)
    frames = []
    for part in thresholds.PARTS:
        if part == "holdout":       # the holdout images are rows of the SD v1.4 train features
            X, info = load_features(cfg["variant"], config.TRAIN_GENERATOR, "train")
            keep = info.path.isin(holdout_paths).to_numpy()
            X, info = X[keep], info[keep]
        else:
            X, info = load_features(cfg["variant"], part, "val")
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32)).numpy()
        frames.append(pd.DataFrame({"path": info.path.to_numpy(), "label": info.label.to_numpy(),
                                    "part": part, "logit": logits}))
    return pd.concat(frames, ignore_index=True)


# ---- models on images: A (ResNet-50) and C (CLIP + LoRA) --------------------------

def logits_resnet50(run_dir, cfg, workers):
    """Logits of Model A: one pass over the test and holdout images, preprocessed as in its run."""
    rows = holdout_and_test_rows()
    model = resnet50.build_model(imagenet_weights=False)
    model.load_state_dict(runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")["parts"]["model"])
    dataset = CropDataset(rows.path, rows.label, cfg["variant"], train=False,
                          resize=resnet50.RESIZE, crop=resnet50.CROP)
    loader = resnet50.make_loader(dataset, resnet50.EVAL_BATCH, workers)
    rows["logit"] = resnet50.predict(model, loader, "Model A")
    return rows


def logits_clip_lora(run_dir, cfg, workers):
    """Logits of Model C: one pass over the test and holdout images, preprocessed as in its run."""
    model, preprocess = clip_lora.build_model(cfg)
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    TrainableWeights(model).load_state_dict(ckpt["parts"]["weights"])
    data = clip_lora.make_data(cfg, preprocess, workers)
    # test images first, generator by generator, as in the run itself; then the holdout
    which = np.concatenate([clip_lora.rows_of(data, part) for part in config.GENERATORS + ["holdout"]])
    rows = data.eval_rows.copy()
    rows.loc[which, "logit"] = clip_lora.predict(model, data, which, "Model C")
    return rows


# ---- saving and checking -----------------------------------------------------------

def save_logits(run_dir, rows):
    """Write runs/<run>/logits/<part>.csv (path, label, logit) for the holdout and every generator."""
    folder = thresholds.logits_dir(run_dir)
    folder.mkdir(exist_ok=True)
    for part in thresholds.PARTS:
        file = folder / f"{part}.csv"
        rows.loc[rows.part == part, ["path", "label", "logit"]].round({"logit": 6}).to_csv(
            str(file) + ".tmp", index=False)                # temporary name first, then rename
        os.replace(str(file) + ".tmp", file)


def check_against_run(run_dir):
    """The saved logits must give the numbers the run folder already has.

    At the usual threshold (score 0.5 = logit 0) the accuracy per generator and
    on the holdout has to be equal to the one in metrics.json. Returns the list
    of differences (empty = everything is equal).
    """
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    old = {g: saved["per_generator"][g]["accuracy"] for g in config.GENERATORS}
    old["holdout"] = saved["holdout"]["accuracy"]
    differences = []
    for part, (labels, logits) in thresholds.load_logits(run_dir).items():
        new = round(metrics.accuracy(labels, logits, threshold=0.0), 4)
        if new != round(old[part], 4):
            differences.append(f"{part}: {old[part]:.4f} in metrics.json, {new:.4f} from the logits")
    return differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6,
                        help="processes that load images for models A and C (speed only)")
    args = parser.parse_args()

    finished = load_finished_runs()
    for model, label in config.MODEL_LABELS.items():
        run = main_run(model, finished)
        if run is None:
            print(f"{label}: not run yet, skipped")
            continue
        cfg, run_dir = run["config"], config.RUNS_DIR / run["config"]["run_name"]
        if thresholds.has_logits(run_dir):
            print(f"{run_dir.name}: logits already saved")
        else:
            print(f"{run_dir.name}: computing logits with best.pt")
            if model == "resnet50":
                rows = logits_resnet50(run_dir, cfg, args.workers)
            elif model == "cliplora":
                rows = logits_clip_lora(run_dir, cfg, args.workers)
            else:
                rows = logits_from_features(run_dir, cfg)
            save_logits(run_dir, rows)
            torch.cuda.empty_cache()                        # free the GPU for the next model
        differences = check_against_run(run_dir)
        print("    check: accuracy at 0.5 is equal to metrics.json" if not differences
              else "    CHECK FAILED: " + "; ".join(differences))

    print(f"wrote {write_results_md().relative_to(config.ROOT)}")
    print("table T5: results/tables/T5_threshold.md and .csv")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
