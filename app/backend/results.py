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


# ---- /api/results: the report tables and figures ----------------------------------------------

TABLES = ["T1", "T2", "T5", "T6"]
FIGURES_DIR = config.RESULTS_DIR / "figures_report"
# what each kind of figure shows (the end of its file name, see src/report.py write_report_figures)
FIGURE_KINDS = {
    "accuracy_per_generator": "Accuracy per generator (threshold 0.5).",
    "loss_curve": "Loss curve of the training.",
    "test_per_epoch_ap": "Average precision on the test generators after each epoch.",
    "test_per_epoch": "Accuracy on the test generators after each epoch.",
    "heatmap_examples": "Example heatmaps.",
    "heatmap_deletion": "Deletion test of the heatmaps: drop of the fake logit against the share of deleted cells.",
}


def plain(value):
    """A table cell as JSON can hold it: a number, a string, or None for an empty cell."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def table_json(name):
    """One report table as {caption, columns, rows}. rows are lists in the order of columns."""
    caption, table = read_table(name)
    return {"caption": caption, "columns": list(table.columns),
            "rows": [[plain(value) for value in row] for row in table.itertuples(index=False)]}


def figure_caption(file_name):
    """A short caption made from the file name: which model, which kind of figure."""
    stem = file_name.removesuffix(".png")
    kind = next((k for k in FIGURE_KINDS if stem.endswith("_" + k)), None)
    if kind is None:
        return stem
    start = stem.removesuffix("_" + kind)
    names = {file: config.MODEL_LABELS[model] for model, file in config.MODEL_FILE_NAMES.items()}
    names["modelB_linear_probe_orig_no_jpeg_step"] = (config.MODEL_LABELS["linearprobe"]
                                                      + ", on the original files (no JPEG step)")
    return f"{names.get(start, start)}. {FIGURE_KINDS[kind]}"


def figures_json():
    """Every PNG in results/figures_report/ as {name, url, caption}."""
    return [{"name": file.name, "url": f"/api/results/figures/{file.name}", "caption": figure_caption(file.name)}
            for file in sorted(FIGURES_DIR.glob("*.png"))]


def results_json():
    return {"tables": {name: table_json(name) for name in TABLES}, "figures": figures_json()}
