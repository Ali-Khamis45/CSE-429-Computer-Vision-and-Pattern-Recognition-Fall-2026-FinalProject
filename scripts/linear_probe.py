"""Step 3: linear probe on the saved CLIP features (the UnivFD baseline).

One linear layer + sigmoid on top of the frozen CLIP embedding. This is
logistic regression, trained here with PyTorch so that it has epochs,
checkpoints and a loss curve like the bigger models that come later.

  train on    SD v1.4 train minus the holdout   (36,000 images)
  select on   the SD v1.4 holdout               (4,000 images: best epoch + early stopping)
  test on     the val images of all 8 generators (never used for any decision)

A scikit-learn logistic regression is fitted on the same features as a cross-check.

Each variant gets its own run folder in runs/ (see src/runs.py). Rules:
  - same settings as a finished run  -> training is skipped, the saved best.pt is evaluated
  - same settings as a stopped run   -> pass --resume to continue from last.pt
  - any setting changed, or --force  -> a new run is started
  - Ctrl+C                           -> last.pt is saved before exiting

Run:  .venv\\Scripts\\python scripts\\linear_probe.py
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src import config, metrics, plots, runs
from src.data import augmentation_description, load_features, load_train_features
from src.report import write_results_md

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOG_COLUMNS = ["epoch", "lr", "train_loss", "holdout_loss", "holdout_accuracy",
               "holdout_average_precision", "is_best"]
SKLEARN_C_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]   # regularisation strengths to try


def holdout_metrics(model, X, y):
    """Loss, accuracy and average precision on the holdout set."""
    with torch.no_grad():
        logits = model(X).squeeze(1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item()
    scores = torch.sigmoid(logits).cpu().numpy()
    labels = y.cpu().numpy().astype(int)
    return loss, metrics.accuracy(labels, scores), metrics.average_precision(labels, scores)


def train(run_dir, cfg, data, resume):
    """Train the linear layer. Saves last.pt after every epoch and best.pt at the best epoch."""
    X_train, y_train, X_hold, y_hold = [torch.tensor(a, dtype=torch.float32, device=DEVICE)
                                        for a in data]
    last_path = run_dir / "checkpoints" / "last.pt"
    best_path = run_dir / "checkpoints" / "best.pt"
    log_path = run_dir / "train_log.csv"

    runs.seed_everything(cfg["seed"])
    model = torch.nn.Linear(X_train.shape[1], 1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    shuffle_rng = torch.Generator().manual_seed(cfg["seed"])   # decides the batch order
    epoch, best_metric, best_epoch = 0, -1.0, 0

    def snapshot(finished=False):
        """Everything needed to continue training exactly where it stopped (copied, not linked)."""
        return {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "scheduler": copy.deepcopy(scheduler.state_dict()),
            "epoch": epoch,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "rng": runs.get_rng_state(),
            "shuffle_rng": shuffle_rng.get_state(),
            "finished": finished,
            "config": cfg,
        }

    if resume:
        ckpt = runs.load_checkpoint(last_path)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        epoch, best_metric, best_epoch = ckpt["epoch"], ckpt["best_metric"], ckpt["best_epoch"]
        runs.set_rng_state(ckpt["rng"])
        shuffle_rng.set_state(ckpt["shuffle_rng"])
        # drop log rows of an epoch that was started but not finished
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= epoch])
        print(f"resuming after epoch {epoch}")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(LOG_COLUMNS)
        runs.save_checkpoint(last_path, snapshot())      # so last.pt exists from the start

    last_state = snapshot()   # state after the latest FINISHED epoch
    n = len(X_train)
    try:
        while epoch < cfg["epochs"]:
            # ---- one epoch over the training set, in a new random order ----
            model.train()
            order = torch.randperm(n, generator=shuffle_rng).to(DEVICE)
            loss_sum = 0.0
            for i in range(0, n, cfg["batch_size"]):
                batch = order[i:i + cfg["batch_size"]]
                logits = model(X_train[batch]).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_train[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(batch)
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            epoch += 1

            # ---- check on the holdout set, log, save ----
            model.eval()
            hold_loss, hold_acc, hold_ap = holdout_metrics(model, X_hold, y_hold)
            is_best = hold_acc > best_metric
            if is_best:
                best_metric, best_epoch = hold_acc, epoch
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, f"{lr:.6g}", f"{loss_sum / n:.6f}", f"{hold_loss:.6f}",
                                        f"{hold_acc:.4f}", f"{hold_ap:.4f}", int(is_best)])
            last_state = snapshot()
            runs.save_checkpoint(last_path, last_state)
            if is_best:
                runs.save_checkpoint(best_path, last_state)
            print(f"epoch {epoch:3d}  train loss {loss_sum / n:.4f}  holdout loss {hold_loss:.4f}  "
                  f"holdout acc {hold_acc:.4f}{'  (best)' if is_best else ''}")

            # ---- early stopping: no better holdout accuracy for `patience` epochs ----
            if epoch - best_epoch >= cfg["patience"]:
                print(f"early stopping: best epoch was {best_epoch}")
                break
    except KeyboardInterrupt:
        # Ctrl+C: write the state of the latest finished epoch, then stop.
        # The half-finished epoch is repeated after --resume.
        runs.save_checkpoint(last_path, last_state)
        print(f"\nstopped by Ctrl+C. Saved last.pt (epoch {last_state['epoch']}). "
              f"Continue with: python scripts/linear_probe.py --resume")
        sys.exit(130)

    runs.save_checkpoint(last_path, snapshot(finished=True))


def fit_sklearn_reference(path, data, seed):
    """Cross-check: scikit-learn logistic regression, C chosen on the holdout set."""
    X_train, y_train, X_hold, y_hold = data
    best_model, best_acc = None, -1.0
    for C in SKLEARN_C_GRID:
        model = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(X_train, y_train)
        acc = metrics.accuracy(y_hold, model.predict_proba(X_hold)[:, 1])
        print(f"sklearn cross-check  C={C:<7g} holdout acc {acc:.4f}")
        if acc > best_acc:
            best_model, best_acc = model, acc
    joblib.dump(best_model, path)


def evaluate(run_dir, cfg):
    """Test the saved best.pt on all 8 generators. Only loads files, never trains."""
    variant = cfg["variant"]
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    model = torch.nn.Linear(ckpt["model"]["weight"].shape[1], 1)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sk_model = joblib.load(run_dir / "checkpoints" / "sklearn_logreg.joblib")

    probe_scores, sk_scores = {}, {}
    for generator in config.GENERATORS:
        X, info = load_features(variant, generator, "val")
        labels = info.label.to_numpy()
        with torch.no_grad():
            scores = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32)).squeeze(1)).numpy()
        probe_scores[generator] = (labels, scores)
        sk_scores[generator] = (labels, sk_model.predict_proba(X)[:, 1])
    probe = metrics.generator_table("linear_probe", probe_scores)
    sk = metrics.generator_table("sklearn_logreg", sk_scores)

    # ---- per_generator.csv ----
    table = pd.concat([probe, sk], ignore_index=True)
    table.round({"accuracy": 4, "average_precision": 4}).to_csv(run_dir / "per_generator.csv",
                                                                index=False)

    # ---- metrics.json ----
    log = pd.read_csv(run_dir / "train_log.csv")
    best_row = log[log.epoch == ckpt["epoch"]].iloc[0]
    probe_dict, sk_dict = metrics.table_to_dict(probe), metrics.table_to_dict(sk)
    result = {
        "run_name": run_dir.name,
        "model": cfg["model"],
        "variant": variant,
        "best_epoch": int(ckpt["epoch"]),
        "epochs_trained": int(log.epoch.max()),
        "holdout": {"loss": float(best_row.holdout_loss),
                    "accuracy": float(best_row.holdout_accuracy),
                    "average_precision": float(best_row.holdout_average_precision)},
        "per_generator": {g: probe_dict[g] for g in config.GENERATORS},
        "mean": {k: probe_dict["mean"][k] for k in ("accuracy", "average_precision")},
        "mean_unseen": metrics.mean_unseen(probe),
        "sklearn_reference": {
            "C": float(sk_model.C),
            "per_generator": {g: sk_dict[g] for g in config.GENERATORS},
            "mean": {k: sk_dict["mean"][k] for k in ("accuracy", "average_precision")},
        },
        "random_baseline": {"accuracy": metrics.RANDOM_GUESS,
                            "average_precision": metrics.RANDOM_GUESS},
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # ---- figures ----
    aug = " + augmentation" if "train_augmentation" in cfg else ""
    plots.accuracy_bar_chart(
        probe, f"Test accuracy per generator: linear probe on CLIP ViT-L/14, {variant} features{aug}",
        run_dir / "figures" / "accuracy_per_generator.png")
    plots.loss_curve(log, int(ckpt["epoch"]), f"Linear probe training, {variant} features{aug}",
                     run_dir / "figures" / "loss_curve.png")
    return table


def wide_rows(table, variant, run_name):
    """Per-generator table -> one row per (classifier, metric), in percent."""
    rows = []
    for classifier, part in table.groupby("classifier", sort=False):
        part = part.set_index("generator")
        for metric in ("accuracy", "average_precision"):
            row = {"variant": variant, "classifier": classifier, "metric": metric, "run": run_name}
            row.update({g: round(100 * part.loc[g, metric], 2) for g in config.GENERATORS + ["mean"]})
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=config.VARIANTS, choices=config.VARIANTS)
    # 1e-2 matches the scikit-learn cross-check; 1e-3 left the probe under-trained (see EXPERIMENTS_LOG)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=10,
                        help="stop after this many epochs without a better holdout accuracy")
    parser.add_argument("--aug", action="store_true",
                        help="Model 'B + aug': also train on the augmented copy of the training "
                             "images (jpeg protocol only; first run extract_clip.py --variants jpeg_aug)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run from last.pt")
    parser.add_argument("--force", action="store_true", help="start a new run even if one exists")
    args = parser.parse_args()
    if args.aug:
        args.variants = [config.MAIN_VARIANT]    # the augmented copy exists for the main protocol only

    for variant in args.variants:
        print(f"\n===== linear probe, {variant} features{' + augmentation' if args.aug else ''} =====")
        data = load_train_features(variant, augmented=args.aug)

        # Every setting of the experiment. Its hash decides whether an old run is reused.
        cfg = {
            "model": "linearprobe-aug" if args.aug else "linearprobe",
            "variant": variant,
            "backbone": f"{config.CLIP_MODEL} / {config.CLIP_PRETRAINED} (frozen)",
            "features": "L2-normalised image embedding",
            "optimizer": "adam",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "scheduler": "cosine",
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "seed": config.SEED,
            "selection_metric": "holdout accuracy",
            "sklearn_C_grid": SKLEARN_C_GRID,
            "train_data": {
                "generator": config.TRAIN_GENERATOR,
                "split_file": config.SPLIT_CSV.relative_to(config.ROOT).as_posix(),
                "split_sha1": runs.file_hash(config.SPLIT_CSV),
                "n_train": int(len(data[0])),
                "n_holdout": int(len(data[2])),
            },
        }
        if args.aug:   # only added for "+ aug" runs, so the settings of Model B itself do not change
            cfg["train_augmentation"] = augmentation_description()

        run_dir = None if args.force else runs.find_run(runs.config_hash(cfg))
        if run_dir is None:
            run_dir = runs.create_run(cfg)
            print(f"new run: {run_dir.name}")
            train(run_dir, cfg, data, resume=False)
        else:
            last_path = run_dir / "checkpoints" / "last.pt"
            finished = last_path.exists() and runs.load_checkpoint(last_path)["finished"]
            if finished:
                print(f"{run_dir.name}: same settings already trained, loading best.pt")
            elif args.resume:
                print(f"continuing run: {run_dir.name}")
                train(run_dir, cfg, data, resume=last_path.exists())
            else:
                raise SystemExit(f"{run_dir.name} has the same settings but did not finish. "
                                 f"Pass --resume to continue it, or --force to start a new run.")

        sk_path = run_dir / "checkpoints" / "sklearn_logreg.joblib"
        if not sk_path.exists():
            fit_sklearn_reference(sk_path, data, config.SEED)

        evaluate(run_dir, cfg)

    # ---- results/linear_probe.csv: the newest run of every variant + the random-guess baseline ----
    summary = []
    for variant in config.VARIANTS:
        run_dir = runs.newest_finished_run("linearprobe", variant)
        if run_dir is not None:
            table = pd.read_csv(run_dir / "per_generator.csv")
            summary += wide_rows(table, variant, run_dir.name)
    for metric in ("accuracy", "average_precision"):
        row = {"variant": "-", "classifier": "random_guess", "metric": metric, "run": "-"}
        row.update({g: 100 * metrics.RANDOM_GUESS for g in config.GENERATORS + ["mean"]})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(config.RESULTS_DIR / "linear_probe.csv", index=False)
    print("\nAll numbers in percent. Random guess = 50.")
    print(summary.to_string(index=False))
    print("\nwrote results/linear_probe.csv")
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
