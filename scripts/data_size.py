"""Experiment 4: how much training data does Model B need?

Model B (one linear layer on the frozen CLIP ViT-L/14 features, `jpeg` protocol) is
trained again on 1,000 / 2,500 / 5,000 / 10,000 / 18,000 images per class from the
SD v1.4 training split, with seeds 42, 43 and 44 (15 runs).

  train on    n real + n fake images of the 36,000-image SD v1.4 training split
  select on   the full SD v1.4 holdout (2,000 + 2,000), the same in every run
  test on     the val images of all 8 generators (never used for any decision)

Everything else is Model B's setting (lr 1e-2, Adam, cosine, 100 epochs at most,
batch 256, early stopping with patience 10 on the holdout accuracy). The training
loop is the one of scripts/linear_probe.py, imported, not copied.

Subsets: for each seed, one random order of the training images of each class; a
run with n per class takes the first n (so for one seed the small sets are inside
the large ones), then keeps the rows in their original order. At 18,000 per class
every seed uses all images; seed 42 there must give back Model B itself (checked).

t_95 is set from each run's own 2,000 REAL holdout logits (src/thresholds.py).

Output (one folder per run, one level below runs/E4_data_size/, so that
scripts/make_report.py does not mistake them for main-table runs):
  runs/E4_data_size/experiment.yaml          settings of the whole experiment
  runs/E4_data_size/n<n>_seed<s>/            config.yaml, train_log.csv, metrics.json,
                                             per_generator.csv, checkpoints/ (not in git)
  runs/E4_data_size/per_run.csv              one row per run
  runs/E4_data_size/per_generator.csv        one row per run and generator
  runs/E4_data_size/summary.csv              mean, lowest and highest over the seeds
  runs/E4_data_size/figures/accuracy_vs_size.png
  runs/E4_data_size/run_log.txt              what was printed

Skip-if-done: a run whose metrics.json exists with the same config hash is not
trained again. Run:  .venv\\Scripts\\python scripts\\data_size.py
"""
import argparse
import contextlib
import importlib.util
import io
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd
import torch
import yaml

from src import config, metrics, runs, thresholds
from src.data import load_features, load_train_features
from src.plots import AQUA, AXIS, BLUE, ORANGE, TEXT, TEXT_SOFT, plt

# the training loop of Model B, imported from scripts/linear_probe.py
_spec = importlib.util.spec_from_file_location("linear_probe", Path(__file__).with_name("linear_probe.py"))
linear_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(linear_probe)

OUT_DIR = config.RUNS_DIR / "E4_data_size"
SIZES = [1000, 2500, 5000, 10000, 18000]      # images per class
SEEDS = [42, 43, 44]
MODEL_B_RUN = config.FROZEN_RUNS["linearprobe"]
UNSEEN = [g for g in config.GENERATORS if g != config.TRAIN_GENERATOR]


def subset_rows(y_train, n_per_class, seed):
    """Row numbers of n real + n fake training images, in their original order."""
    rng = np.random.default_rng(seed)
    picked = []
    for label in (0, 1):
        rows = np.flatnonzero(y_train == label)
        picked.append(rows[rng.permutation(len(rows))[:n_per_class]])
    return np.sort(np.concatenate(picked))


def run_config(n_per_class, seed, n_holdout):
    """Model B's settings with the smaller training set. Its hash decides skip-if-done."""
    return {
        "model": "linearprobe",
        "experiment": "E4_data_size",
        "variant": config.MAIN_VARIANT,
        "backbone": f"{config.CLIP_MODEL} / {config.CLIP_PRETRAINED} (frozen)",
        "features": "L2-normalised image embedding",
        "optimizer": "adam",
        "lr": 1e-2,
        "weight_decay": 0.0,
        "scheduler": "cosine",
        "epochs": 100,
        "patience": 10,
        "batch_size": 256,
        "seed": seed,
        "selection_metric": "holdout accuracy",
        "train_data": {
            "generator": config.TRAIN_GENERATOR,
            "split_file": config.SPLIT_CSV.relative_to(config.ROOT).as_posix(),
            "split_sha1": runs.file_hash(config.SPLIT_CSV),
            "n_per_class": n_per_class,
            "n_train": 2 * n_per_class,
            "n_holdout": n_holdout,
            "subset_rule": "per class: first n of a random order drawn with the run's seed, "
                           "rows kept in file order",
        },
    }


def logits_of(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)


def evaluate(run_dir, X_hold, y_hold, test):
    """Logits of the best epoch on the holdout and the 8 generators -> per-generator table and summary."""
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    model = torch.nn.Linear(ckpt["model"]["weight"].shape[1], 1)
    model.load_state_dict(ckpt["model"])
    model.eval()

    parts = {"holdout": (y_hold, logits_of(model, X_hold))}
    for generator, (X, y) in test.items():
        parts[generator] = (y, logits_of(model, X))
    cut, table = thresholds.analyse(parts)
    table["average_precision"] = [metrics.average_precision(*parts[g]) for g in table.generator]

    log = pd.read_csv(run_dir / "train_log.csv")
    hold_labels, hold_logits = parts["holdout"]
    unseen = table[table.generator.isin(UNSEEN)]
    summary = {
        "best_epoch": int(ckpt["epoch"]),
        "epochs_trained": int(log.epoch.max()),
        "holdout_accuracy": float(((hold_logits > 0) == (hold_labels == 1)).mean()),
        "holdout_average_precision": metrics.average_precision(hold_labels, hold_logits),
        "t_95": cut["t_95"],
        "t_99": cut["t_99"],
        "mean_unseen": {k: float(unseen[k].mean()) for k in
                        ("accuracy_0.5", "accuracy_t_95", "fpr_t_95", "tpr_t_95", "tpr_at_5pct_fpr",
                         "average_precision")},
        "sdv14": {k: float(table.set_index("generator").loc["sdv14", k]) for k in
                  ("accuracy_0.5", "accuracy_t_95", "average_precision")},
    }
    return table, summary, parts


def check_against_model_b(parts):
    """Seed 42 at 18,000 per class trains Model B again: compare with its saved logits."""
    saved_dir = config.RUNS_DIR / MODEL_B_RUN / "logits"
    if not saved_dir.exists():
        return {"note": f"no saved logits in {saved_dir}"}
    out, largest = {}, 0.0
    for part in thresholds.PARTS:
        saved = pd.read_csv(saved_dir / f"{part}.csv")
        diff = float(np.abs(saved.logit.to_numpy() - parts[part][1]).max())
        largest = max(largest, diff)
        agree = float(((saved.logit.to_numpy() > 0) == (parts[part][1] > 0)).mean())
        out[part] = {"largest_logit_difference": round(diff, 4), "same_decision_at_0.5": round(agree, 4)}
    out["largest_logit_difference"] = round(largest, 4)
    return out


def figure(summary, out_path):
    """Accuracy and AP against training size: mean over the seeds, bars from the lowest to the highest seed."""
    panels = [
        ("Accuracy", [("holdout_accuracy", "holdout (SD v1.4), threshold 0.5", ORANGE),
                      ("mean_unseen_accuracy_t_95", "7 unseen, threshold t_95", AQUA),
                      ("mean_unseen_accuracy_0.5", "7 unseen, threshold 0.5", BLUE)]),
        ("Average precision (no threshold)", [("holdout_average_precision", "holdout (SD v1.4)", ORANGE),
                                              ("mean_unseen_average_precision", "7 unseen", AQUA)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    x = summary.n_per_class.to_numpy()
    for ax, (ylabel, lines) in zip(axes, panels):
        ends = []
        for key, label, colour in lines:
            mean = 100 * summary[f"{key}_mean"].to_numpy()
            low, high = 100 * summary[f"{key}_min"].to_numpy(), 100 * summary[f"{key}_max"].to_numpy()
            ax.errorbar(x, mean, yerr=[mean - low, high - mean], color=colour, linewidth=2, marker="o",
                        markersize=4, markeredgecolor="white", markeredgewidth=1, capsize=5, elinewidth=1.5)
            ends.append((mean[-1], label, colour))
        # direct labels under the line ends, pushed apart if two lines end close together
        height, ends = None, sorted(ends, reverse=True)
        for i, (value, label, colour) in enumerate(ends):
            close_below = [w for w, _, _ in ends[i + 1:] if value - w < 6]   # lines ending just below this one
            base = min([value] + close_below) - 1.5
            height = base if height is None else min(base, height - 3.5)
            ax.annotate(f"{label}: {value:.1f}%", (x[-1], height), xytext=(0, 0), textcoords="offset points",
                        ha="right", va="top", fontsize=8.5, color=TEXT)
        ax.axhline(50, color=TEXT_SOFT, linewidth=1)
        ax.text(x[0], 51, "random guess", fontsize=8.5, color=TEXT_SOFT, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n:,}" for n in x])
        ax.minorticks_off()
        ax.set_xlim(x[0] / 1.2, x[-1] * 1.2)
        ax.set_ylim(45, 102)
        ax.set_yticks([50, 60, 70, 80, 90, 100])
        ax.set_yticklabels([f"{v}%" for v in (50, 60, 70, 80, 90, 100)])
        ax.set_xlabel("Training images per class (real = fake), SD v1.4, log scale")
        ax.set_title(ylabel, loc="left", fontsize=10, color=TEXT)
        ax.spines["bottom"].set_color(AXIS)
    fig.suptitle("Model B (linear probe on frozen CLIP) trained on smaller parts of the SD v1.4 training set",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.01, -0.02, "Points: mean of 3 seeds (42, 43, 44). Bars: lowest to highest seed. At 18,000 per class "
             "the seeds use the same images. t_95 is set from each run's own real holdout images. "
             "7 unseen = mean over the 7 test generators that are not SD v1.4.",
             fontsize=8.5, color=TEXT_SOFT, va="top")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def summarise(per_run):
    """Mean, lowest and highest over the seeds for every size."""
    keys = ["holdout_accuracy", "holdout_average_precision", "t_95", "best_epoch",
            "mean_unseen_accuracy_0.5", "mean_unseen_accuracy_t_95", "mean_unseen_fpr_t_95",
            "mean_unseen_tpr_t_95", "mean_unseen_tpr_at_5pct_fpr", "mean_unseen_average_precision",
            "sdv14_accuracy_0.5"]
    rows = []
    for n, part in per_run.groupby("n_per_class"):
        row = {"n_per_class": n, "seeds": len(part)}
        for k in keys:
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = part[k].mean(), part[k].min(), part[k].max()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)
    log_lines = []

    def say(text=""):
        print(text)
        log_lines.append(text)

    X_train, y_train, X_hold, y_hold = load_train_features(config.MAIN_VARIANT)
    test = {}
    for generator in config.GENERATORS:
        X, info = load_features(config.MAIN_VARIANT, generator, "val")
        test[generator] = (X, info.label.to_numpy())
    say(f"{datetime.now():%Y-%m-%d %H:%M}  device {linear_probe.DEVICE}  "
        f"train {len(X_train)} (real {int((y_train == 0).sum())}, fake {int((y_train == 1).sum())})  "
        f"holdout {len(X_hold)}")

    experiment = {
        "experiment": "E4_data_size",
        "question": "How much SD v1.4 training data does Model B need?",
        "script": "scripts/data_size.py",
        "sizes_per_class": args.sizes,
        "seeds": args.seeds,
        "model_b_run": MODEL_B_RUN,
        "thresholds": "t_95 and t_99 from each run's own 2,000 real holdout logits",
        "git_commit": runs.git_commit(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (OUT_DIR / "experiment.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")

    per_run, per_generator = [], []
    for n in args.sizes:
        for seed in args.seeds:
            name = f"n{n}_seed{seed}"
            run_dir = OUT_DIR / name
            cfg = run_config(n, seed, len(X_hold))
            cfg_hash = runs.config_hash(cfg)
            metrics_path = run_dir / "metrics.json"
            done = metrics_path.exists() and json.loads(metrics_path.read_text())["config_hash"] == cfg_hash
            if not done:
                rows = subset_rows(y_train, n, seed)
                (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                saved = dict(cfg, run_name=f"E4_data_size/{name}", config_hash=cfg_hash,
                             git_commit=runs.git_commit(), created=datetime.now().isoformat(timespec="seconds"))
                (run_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
                start = datetime.now()
                with contextlib.redirect_stdout(io.StringIO()):     # the per-epoch lines go to train_log.csv
                    linear_probe.train(run_dir, cfg, (X_train[rows], y_train[rows], X_hold, y_hold),
                                       resume=False)
                seconds = (datetime.now() - start).total_seconds()
                table, summary, parts = evaluate(run_dir, X_hold, y_hold, test)
                result = {"run_name": f"E4_data_size/{name}", "config_hash": cfg_hash,
                          "n_per_class": n, "seed": seed, "train_seconds": round(seconds, 1), **summary}
                if n == 18000 and seed == 42:
                    result["check_against_model_b"] = check_against_model_b(parts)
                metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                table.to_csv(run_dir / "per_generator.csv", index=False, float_format="%.4f")
                status = f"trained in {seconds:.0f} s"
            else:
                status = "already done, skipped"
            result = json.loads(metrics_path.read_text())
            table = pd.read_csv(run_dir / "per_generator.csv")
            say(f"{name:<16} {status:<22} best epoch {result['best_epoch']:3d}  "
                f"holdout {100 * result['holdout_accuracy']:.2f}  "
                f"unseen@0.5 {100 * result['mean_unseen']['accuracy_0.5']:.2f}  "
                f"unseen@t95 {100 * result['mean_unseen']['accuracy_t_95']:.2f}  "
                f"unseen AP {100 * result['mean_unseen']['average_precision']:.2f}")
            if "check_against_model_b" in result:
                say(f"  check against Model B ({MODEL_B_RUN}): largest logit difference "
                    f"{result['check_against_model_b'].get('largest_logit_difference')}")
            row = {"n_per_class": n, "seed": seed, "best_epoch": result["best_epoch"],
                   "epochs_trained": result["epochs_trained"], "holdout_accuracy": result["holdout_accuracy"],
                   "holdout_average_precision": result["holdout_average_precision"], "t_95": result["t_95"],
                   "t_99": result["t_99"]}
            row.update({f"mean_unseen_{k}": v for k, v in result["mean_unseen"].items()})
            row.update({f"sdv14_{k}": v for k, v in result["sdv14"].items()})
            per_run.append(row)
            table.insert(0, "seed", seed)
            table.insert(0, "n_per_class", n)
            per_generator.append(table)

    per_run = pd.DataFrame(per_run)
    per_run.to_csv(OUT_DIR / "per_run.csv", index=False, float_format="%.4f")
    pd.concat(per_generator).to_csv(OUT_DIR / "per_generator.csv", index=False, float_format="%.4f")
    summary = summarise(per_run)
    summary.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.4f")
    figure(summary, OUT_DIR / "figures" / "accuracy_vs_size.png")

    say("")
    say("mean over seeds (lowest - highest), in %:")
    for d in summary.to_dict("records"):     # (itertuples would rename the columns with a dot)
        def cell(key):
            return (f"{100 * d[key + '_mean']:.1f} ({100 * d[key + '_min']:.1f}-"
                    f"{100 * d[key + '_max']:.1f})")
        say(f"  n={int(d['n_per_class']):>6}  holdout {cell('holdout_accuracy')}  unseen@0.5 "
            f"{cell('mean_unseen_accuracy_0.5')}  unseen@t95 {cell('mean_unseen_accuracy_t_95')}  "
            f"unseen AP {cell('mean_unseen_average_precision')}")
    (OUT_DIR / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    say(f"wrote {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
