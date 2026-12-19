"""What the backend reads from the project's result files (results/ and runs/)."""
import io

import pandas as pd

from src import config, thresholds

# the letter of a model in the app -> its name in src/config.py
MODEL_KEYS = {"A": "resnet50", "B": "linearprobe", "C": "cliplora"}


def run_dir(letter):
    """The run folder of the main-table run of Model A, B or C."""
    return config.RUNS_DIR / config.FROZEN_RUNS[MODEL_KEYS[letter]]


def read_table(name):
    """A report table from results/tables/<name>*.csv. Returns (caption, DataFrame).

    The first line of the file is the caption (it starts with "# "), the rest is a normal CSV.
    """
    file = next((config.RESULTS_DIR / "tables").glob(f"{name}_*.csv"))
    caption, _, body = file.read_text(encoding="utf-8").partition("\n")
    return caption.lstrip("# ").strip(), pd.read_csv(io.StringIO(body))


def model_thresholds(letter):
    """{"t_95": logit, "t_99": logit} of a model, set on the real holdout images only.

    Computed from the saved holdout logits with the same function that made table
    T5 (src/thresholds.py), so the values are exact. T5 shows them rounded to two
    decimals; if the two do not agree, something is out of date and we stop.
    """
    holdout = pd.read_csv(thresholds.logits_dir(run_dir(letter)) / "holdout.csv")
    real = holdout.logit[holdout.label == 0].to_numpy()
    values = {name: thresholds.threshold_for(real, rate) for name, rate in thresholds.FALSE_POSITIVE_RATES.items()}

    _, t5 = read_table("T5")
    row = t5[t5["Model"] == config.MODEL_LABELS[MODEL_KEYS[letter]]].dropna(subset=["t_95 (logit)"]).iloc[0]
    for name, value in values.items():
        in_table = float(row[f"{name} (logit)"])
        if abs(value - in_table) > 0.005 + 1e-9:
            raise RuntimeError(f"Model {letter}: {name} from the holdout logits is {value:.4f} but table T5 says "
                               f"{in_table}. Run scripts/make_report.py, then start the server again.")
    return values
