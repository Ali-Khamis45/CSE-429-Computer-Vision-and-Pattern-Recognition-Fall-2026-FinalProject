"""Writes the result files of a run: per_generator.csv, metrics.json and the two figures."""
import json

import pandas as pd

from src import config, metrics, plots


def save_run_results(run_dir, cfg, table, best_epoch, extra=None, checks_per_epoch=1):
    """Save the test results of one run.

    table       per-generator table from metrics.generator_table() (8 generators + mean)
    best_epoch  the epoch of best.pt (its row number in train_log.csv)
    extra       optional dict with model-specific numbers for metrics.json
    checks_per_epoch  log rows per epoch (Model C checks the holdout several times per epoch)
    """
    table.round({"accuracy": 4, "average_precision": 4}).to_csv(run_dir / "per_generator.csv",
                                                                index=False)

    log = pd.read_csv(run_dir / "train_log.csv")
    best_row = log[log.epoch == best_epoch].iloc[0]
    numbers = metrics.table_to_dict(table)
    result = {
        "run_name": run_dir.name,
        "model": cfg["model"],
        "variant": cfg["variant"],
        "best_epoch": int(best_epoch),
        "epochs_trained": int(log.epoch.max()),
        "holdout": {"loss": float(best_row.holdout_loss),
                    "accuracy": float(best_row.holdout_accuracy),
                    "average_precision": float(best_row.holdout_average_precision)},
        "per_generator": {g: numbers[g] for g in config.GENERATORS},
        "mean": {k: numbers["mean"][k] for k in ("accuracy", "average_precision")},
        "mean_unseen": metrics.mean_unseen(table),
        "random_baseline": {"accuracy": metrics.RANDOM_GUESS,
                            "average_precision": metrics.RANDOM_GUESS},
    }
    result.update(extra or {})
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    label = config.MODEL_LABELS.get(cfg["model"], cfg["model"])
    plots.accuracy_bar_chart(table, f"Test accuracy per generator. {label}, {cfg['variant']}",
                             run_dir / "figures" / "accuracy_per_generator.png")
    plots.loss_curve(log, int(best_epoch), f"Training. {label}, {cfg['variant']}",
                     run_dir / "figures" / "loss_curve.png", checks_per_epoch)
