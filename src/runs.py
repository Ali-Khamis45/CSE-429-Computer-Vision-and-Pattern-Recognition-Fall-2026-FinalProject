"""Run folders, config hashes, checkpoints and seeding.

Shared by every training script (linear probe now; ResNet-50, LoRA and the
CausalCLIP mask later), so they all resume and document themselves the same way.

A run folder looks like this:
  runs/<YYYYMMDD-HHMM>_<model>_<variant>/
      config.yaml          every setting, plus the config hash and git commit
      train_log.csv        one row per epoch
      metrics.json         final test numbers
      per_generator.csv    the same numbers as a table
      checkpoints/last.pt  state after the latest finished epoch (used by --resume)
      checkpoints/best.pt  state at the best holdout epoch (used for evaluation)
      figures/             charts
"""
import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
import yaml

from src import config

# keys that are added to config.yaml when the run is created; they describe the
# run, not the experiment, so they are not part of the config hash
RUN_INFO_KEYS = ("run_name", "config_hash", "git_commit", "created")


def seed_everything(seed):
    """Same seed for every random number generator, so a rerun gives the same numbers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def file_hash(path):
    """Short fingerprint of a text file's content (used to pin the training data in the config).

    Line endings are ignored, because git may store the same file with Windows or Unix ones.
    """
    content = open(path, "rb").read().replace(b"\r\n", b"\n")
    return hashlib.sha1(content).hexdigest()[:10]


def config_hash(cfg):
    """Short fingerprint of ALL settings. Two runs share a hash only if every setting is equal."""
    text = json.dumps(cfg, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def git_commit():
    """Current commit, with '-dirty' added if src/ or scripts/ have uncommitted changes."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        commit = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--", "src", "scripts")
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_run_config(run_dir):
    return yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))


def list_runs():
    """All run folders that have a config.yaml, oldest first."""
    runs = [f.parent for f in config.RUNS_DIR.glob("*/config.yaml")]
    return sorted(runs, key=lambda d: load_run_config(d)["created"])


def find_run(cfg_hash):
    """The newest run made with exactly these settings, or None."""
    matches = [d for d in list_runs() if load_run_config(d).get("config_hash") == cfg_hash]
    return matches[-1] if matches else None


def newest_finished_run(model, variant):
    """The newest run of this model + variant that has final metrics, or None."""
    matches = [d for d in list_runs()
               if (d / "metrics.json").exists()
               and load_run_config(d)["model"] == model
               and load_run_config(d)["variant"] == variant]
    return matches[-1] if matches else None


def create_run(cfg):
    """Make a new run folder and write its config.yaml. Returns the folder."""
    name = f"{datetime.now():%Y%m%d-%H%M}_{cfg['model']}_{cfg['variant']}"
    run_dir, k = config.RUNS_DIR / name, 2
    while run_dir.exists():                       # two runs in the same minute
        run_dir, k = config.RUNS_DIR / f"{name}-{k}", k + 1
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "figures").mkdir()

    saved = dict(cfg)
    saved["run_name"] = run_dir.name
    saved["config_hash"] = config_hash(cfg)
    saved["git_commit"] = git_commit()
    saved["created"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    return run_dir


# ---- checkpoints -----------------------------------------------------------

def get_rng_state():
    """State of every random number generator, stored in each checkpoint."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def replace_with_retry(tmp, path, tries=5, wait=1.0):
    """os.replace(tmp, path), tried again if Windows refuses it.

    On Windows a file that was just written can be held open for a moment by
    another program (most likely the virus scanner), and the rename then fails
    with PermissionError. This happened once in Experiment 4. We wait and try
    again, up to `tries` times, `wait` seconds apart; after the last try the
    error is raised as before.
    """
    for attempt in range(1, tries + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as error:
            if attempt == tries:
                raise
            print(f"rename refused, try {attempt} of {tries}, waiting {wait:g} s: {error}", flush=True)
            time.sleep(wait)


def save_checkpoint(path, state):
    """Write under a temporary name, then rename, so a checkpoint file is never half-written."""
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    replace_with_retry(tmp, path)


def load_checkpoint(path):
    # weights_only=False because our checkpoints also hold RNG states and settings
    return torch.load(path, map_location="cpu", weights_only=False)
