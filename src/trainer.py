"""The training loop shared by the models (D, A, C).

It takes care of everything that is the same for every model:
  - checkpoints/last.pt after every epoch, checkpoints/best.pt at the best holdout epoch
  - resuming from last.pt (same numbers as a run that was never stopped)
  - train_log.csv with one row per epoch
  - early stopping on the holdout accuracy
  - Ctrl+C saves last.pt before exiting

Each training script only supplies two functions:
  train_epoch()  trains for one epoch, returns the numbers to log, e.g. {"train_loss": 0.21}
  evaluate()     returns the holdout numbers; must include "holdout_accuracy"
"""
import copy
import csv
import sys

import torch

from src import runs

SELECTION_METRIC = "holdout_accuracy"   # higher is better; decides best.pt and early stopping


def _copy_state(obj):
    """A copy of obj.state_dict() that later training steps cannot change."""
    state = obj.state_dict()
    if isinstance(obj, torch.nn.Module):
        return {k: v.detach().cpu().clone() for k, v in state.items()}
    return copy.deepcopy(state)


def fit(run_dir, cfg, parts, train_epoch, evaluate, resume, generators=None,
        max_epochs=None, patience=None, unit="epoch"):
    """Train until cfg["epochs"] or early stopping.

    parts       {"model": ..., "optimizer": ..., "scheduler": ..., (others)}: every object
                whose state must be saved (anything with state_dict / load_state_dict)
    generators  {"name": torch.Generator}: random generators that decide e.g. the batch order

    Model C checks the holdout several times per epoch. For it, one "epoch" of this
    loop is one such check: max_epochs and patience are then counted in checks
    (default: cfg["epochs"] and cfg["patience"]) and unit="check" is the word printed.
    """
    generators = generators or {}
    max_epochs = max_epochs or cfg["epochs"]
    patience = patience or cfg["patience"]
    last_path = run_dir / "checkpoints" / "last.pt"
    best_path = run_dir / "checkpoints" / "best.pt"
    log_path = run_dir / "train_log.csv"
    epoch, best_metric, best_epoch = 0, -1.0, 0

    def snapshot(finished=False):
        return {
            "parts": {name: _copy_state(obj) for name, obj in parts.items()},
            "generators": {name: g.get_state() for name, g in generators.items()},
            "epoch": epoch,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "rng": runs.get_rng_state(),
            "finished": finished,
            "config": cfg,
        }

    if resume:
        ckpt = runs.load_checkpoint(last_path)
        for name, obj in parts.items():
            obj.load_state_dict(ckpt["parts"][name])
        for name, g in generators.items():
            g.set_state(ckpt["generators"][name])
        epoch, best_metric, best_epoch = ckpt["epoch"], ckpt["best_metric"], ckpt["best_epoch"]
        runs.set_rng_state(ckpt["rng"])
        if log_path.exists():   # drop log rows of an epoch that was started but not finished
            with open(log_path, newline="") as f:
                rows = list(csv.reader(f))
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= epoch])
        print(f"resuming after epoch {epoch}")
    else:
        if log_path.exists():
            log_path.unlink()
        runs.save_checkpoint(last_path, snapshot())      # so last.pt exists from the start

    last_state = snapshot()   # state after the latest FINISHED epoch
    try:
        while epoch < max_epochs:
            lr = parts["optimizer"].param_groups[0]["lr"]
            train_numbers = train_epoch()
            parts["scheduler"].step()
            epoch += 1

            holdout_numbers = evaluate()
            is_best = holdout_numbers[SELECTION_METRIC] > best_metric
            if is_best:
                best_metric, best_epoch = holdout_numbers[SELECTION_METRIC], epoch

            row = {"epoch": epoch, "lr": lr, **train_numbers, **holdout_numbers, "is_best": int(is_best)}
            new_file = not log_path.exists()
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(row.keys())
                writer.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row.values()])

            last_state = snapshot()
            runs.save_checkpoint(last_path, last_state)
            if is_best:
                runs.save_checkpoint(best_path, last_state)
            shown = "  ".join(f"{k} {v:.4f}" for k, v in {**train_numbers, **holdout_numbers}.items()
                              if isinstance(v, float))
            print(f"{unit} {epoch:3d}  {shown}{'  (best)' if is_best else ''}")

            # early stopping: no better holdout accuracy for `patience` epochs
            if epoch - best_epoch >= patience:
                print(f"early stopping: best {unit} was {best_epoch}")
                break
    except KeyboardInterrupt:
        # Ctrl+C: write the state of the latest finished epoch, then stop.
        # The half-finished epoch is repeated after --resume.
        runs.save_checkpoint(last_path, last_state)
        print(f"\nstopped by Ctrl+C. Saved last.pt (epoch {last_state['epoch']}). "
              f"Run the same command with --resume to continue.")
        sys.exit(130)

    runs.save_checkpoint(last_path, snapshot(finished=True))


def find_or_create_run(cfg, resume, force):
    """Apply the project rules. Returns (run_dir, action) with action = train | resume | skip.

    - same settings as a finished run  -> skip   (the saved best.pt is used)
    - same settings as a stopped run   -> resume (only with --resume)
    - new settings, or --force         -> train  (a new run folder)
    """
    run_dir = None if force else runs.find_run(runs.config_hash(cfg))
    if run_dir is None:
        run_dir = runs.create_run(cfg)
        print(f"new run: {run_dir.name}")
        return run_dir, "train"
    last_path = run_dir / "checkpoints" / "last.pt"
    if last_path.exists() and runs.load_checkpoint(last_path)["finished"]:
        print(f"{run_dir.name}: same settings already trained, loading best.pt")
        return run_dir, "skip"
    if resume:
        print(f"continuing run: {run_dir.name}")
        return run_dir, "resume" if last_path.exists() else "train"
    raise SystemExit(f"{run_dir.name} has the same settings but did not finish. "
                     f"Pass --resume to continue it, or --force to start a new run.")
