"""Builds results/RESULTS.md from the run folders. Nothing is trained or evaluated here."""
import json

import pandas as pd

from src import config, runs
from src.metrics import RANDOM_GUESS

COLUMNS = config.GENERATORS + ["mean"]
NO_BIGGAN = [g for g in config.GENERATORS if g != "biggan"]
PUBLISHED_CSV = config.RESULTS_DIR / "published_baselines.csv"   # typed in by hand, with sources
MISSING = "n/a"

VARIANT_NOTES = {
    "orig": "standard CLIP preprocess only; kept as the shortcut comparison",
    "jpeg": "every image, real and fake, is re-encoded to JPEG quality 95 first",
    "jpeg_res": "shorter side resized to 256 px, center crop 256 x 256, then JPEG quality 95",
    "res_only": "shorter side resized to 256 px, center crop 256 x 256, no JPEG step",
}
METRIC_TITLES = {"accuracy": "accuracy (%)", "average_precision": "average precision (%)"}


def load_finished_runs():
    """Config and metrics of every run that has a metrics.json, oldest first."""
    finished = []
    for run_dir in runs.list_runs():
        metrics_file = run_dir / "metrics.json"
        if metrics_file.exists():
            finished.append({
                "config": runs.load_run_config(run_dir),
                "metrics": json.loads(metrics_file.read_text(encoding="utf-8")),
            })
    return finished


def pct(x):
    return f"{100 * x:.1f}"


def markdown_table(header, rows, text_columns=1):
    """Markdown table. The first `text_columns` columns are left-aligned, numbers right-aligned."""
    align = ["---"] * text_columns + ["---:"] * (len(header) - text_columns)
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ---- main table --------------------------------------------------------------

def main_run(model, finished):
    """The run that represents a model in the main table.

    The frozen run if config.FROZEN_RUNS names one, otherwise the newest run of
    the model on the main protocol. None if the model has not been run yet.
    """
    candidates = [r for r in finished if r["config"]["model"] == model
                  and r["config"]["variant"] == config.MAIN_VARIANT]
    frozen = config.FROZEN_RUNS.get(model)
    if frozen:
        candidates = [r for r in candidates if r["config"]["run_name"] == frozen]
    return candidates[-1] if candidates else None


def main_table(finished, published, metric):
    """Rows = models A to D, published rows and random guess; columns = 8 generators + means."""
    header = ["Model"] + COLUMNS + ["mean w/o biggan"]
    rows = []
    for model, label in config.MODEL_LABELS.items():
        run = main_run(model, finished)
        if run is None:
            continue                      # not run yet: listed in the notes below the table
        values ={g: 100 * run["metrics"]["per_generator"][g][metric] for g in config.GENERATORS}
        rows.append([label] + [f"{values[g]:.1f}" for g in config.GENERATORS]
                    + [f"{sum(values.values()) / len(values):.1f}",
                       f"{sum(values[g] for g in NO_BIGGAN) / len(NO_BIGGAN):.1f}"])
    for _, r in published[published.metric == metric].iterrows():
        cells = [f"{float(r[g]):.1f}" if pd.notna(r[g]) else MISSING for g in config.GENERATORS]
        known = [float(r[g]) for g in NO_BIGGAN if pd.notna(r[g])]
        mean7 = f"{sum(known) / len(known):.1f}" if len(known) == len(NO_BIGGAN) else MISSING
        rows.append([f"{r['method']} (published)"] + cells + [MISSING, mean7])
    rows.append(["random guess"] + [pct(RANDOM_GUESS)] * (len(header) - 1))
    return markdown_table(header, rows)


def main_table_notes(finished, published):
    out = ["Notes on the main tables:", "",
           "- `mean` is over all 8 generators. `mean w/o biggan` is over the 7 generators that the "
           "published rows also report; it is computed by us for every row.",
           f"- `{MISSING}`: the paper has no number for this cell."]
    not_run = []
    for model, label in config.MODEL_LABELS.items():
        run = main_run(model, finished)
        if run is None:
            not_run.append(label)
        else:
            frozen = " (frozen)" if model in config.FROZEN_RUNS else ""
            out.append(f"- {label.split(':')[0]} is run `{run['config']['run_name']}`{frozen}.")
    if not_run:
        out.append("- Not run yet, so not in the tables: " + "; ".join(not_run) + ".")
    if any(main_run(model, finished) for model in config.MODEL_LABELS if model.endswith("-aug")):
        low, high = config.AUG_JPEG_QUALITY
        out.append(
            "- `+ aug` rows: the same model, trained on the original training features plus one "
            "augmented copy of every training image. The test images and the holdout are not "
            f"augmented. Augmentation, applied after the JPEG step of the protocol: Gaussian blur with "
            f"probability {config.AUG_BLUR_PROB} (sigma {config.AUG_BLUR_SIGMA[0]:g} to "
            f"{config.AUG_BLUR_SIGMA[1]:g}), then JPEG compression with probability "
            f"{config.AUG_JPEG_PROB} (quality {low} to {high}). **This recipe is our choice** (Wang "
            "et al., CVPR 2020, \"CNN-generated images are surprisingly easy to spot... for now\"). "
            "It is not taken from the CausalCLIP paper, which shows augmented inputs in its Figure 2 "
            "but does not say which augmentation it uses.")
    out += ["- Published rows are copied by hand into `results/published_baselines.csv`. Their "
            "setups differ from ours, so they are a rough reference, not a like-for-like comparison:"]
    for _, r in published.iterrows():
        out.append(f"  - **{r['method']}, {r['metric']}**: {r['source']}. {r['note']}")
    out.append("")
    return out


# ---- other tables ------------------------------------------------------------

def newest_per_variant(finished, model):
    """{variant: newest run of this model}, in the order of config.VARIANTS."""
    newest = {}
    for run in finished:                       # later runs replace earlier ones
        if run["config"]["model"] == model:
            newest[run["config"]["variant"]] = run
    return {v: newest[v] for v in config.VARIANTS if v in newest}


def variant_table(finished, model, metric, key=None, label=None):
    """Rows = the same model on each preprocessing variant.

    key=None reads the model's own numbers; key="sklearn_reference" reads the cross-check.
    """
    rows = []
    for variant, run in newest_per_variant(finished, model).items():
        table = run["metrics"] if key is None else run["metrics"][key]
        values = dict(table["per_generator"], mean=table["mean"])
        rows.append([f"{label or model} ({variant})"] + [pct(values[c][metric]) for c in COLUMNS])
    rows.append(["random guess"] + [pct(RANDOM_GUESS)] * len(COLUMNS))
    return markdown_table(["Model"] + COLUMNS, rows)


def causal_mask_table(finished):
    """Every setting tried for Model D v1, so the choice of the main-table row can be checked."""
    tried = [r for r in finished if r["config"]["model"] == "causalmask"]
    if not tried:
        return []
    chosen = main_run("causalmask", finished)
    rows = []
    for r in tried:
        cfg, m = r["config"], r["metrics"]
        mark = " **(main table)**" if chosen and cfg["run_name"] == chosen["config"]["run_name"] else ""
        rows.append([f"`{cfg['run_name']}`{mark}", cfg["sparsity_weight"], cfg["hsic_weight"],
                     f"{m['mask']['kept_dims']} / {m['mask']['total_dims']}",
                     pct(m["holdout"]["accuracy"]), pct(m["mean"]["accuracy"]),
                     pct(m["mean"]["average_precision"])])
    return ["## Model D v1 (simplified): settings tried", "",
            "Kept dimensions = mask value above 0.5. Holdout = 4,000 SD v1.4 images (used to choose); "
            "the mean columns are the test results over 8 generators (not used to choose).", "",
            markdown_table(["Run", "Sparsity weight", "HSIC weight", "Kept dimensions",
                            "Holdout accuracy (%)", "Mean accuracy (%)", "Mean AP (%)"], rows), ""]


def causal_clip_table(finished):
    """Every setting tried for Model D v2, so the choice of the main-table row can be checked."""
    models = {"causalclip": "original", "causalclip-aug": "original + augmented"}
    tried = [r for r in finished if r["config"]["model"] in models]
    if not tried:
        return []
    chosen = [run["config"]["run_name"] for run in (main_run(m, finished) for m in models) if run]
    rows = []
    for r in sorted(tried, key=lambda r: list(models).index(r["config"]["model"])):   # no-aug runs first
        cfg, m = r["config"], r["metrics"]
        mark = " **(main table)**" if cfg["run_name"] in chosen else ""
        rows.append([f"`{cfg['run_name']}`{mark}", models[cfg["model"]], cfg["lr"], cfg["alpha"],
                     cfg["beta"], cfg["sparsity_weight"], cfg["hsic_weight"], cfg["temperature"],
                     cfg["drop_prob"], f"{m['mask']['mean_value']:.3f}",
                     pct(m["adversary_holdout_accuracy"]), pct(m["holdout"]["accuracy"]),
                     pct(m["mean"]["accuracy"]), pct(m["mean"]["average_precision"])])
    return ["## Model D v2 (faithful): settings tried", "",
            "The paper gives no loss weights, temperature or drop probability, so these are our "
            "choices. alpha = adversarial term, beta = consistency term, p = drop probability of the "
            "consistency term. Mask mean = average mask value on the holdout (1 = keep everything). "
            "Adversary = how often the adversary gets the label right from the non-causal part "
            "(holdout; 50% = it found nothing). Holdout = 4,000 SD v1.4 images, never augmented (used "
            "to choose); the mean columns are the test results over 8 generators (not used to choose). "
            "The main-table run of each kind is the sparsest mask among the runs within 0.5 points of "
            "the best holdout accuracy.", "",
            markdown_table(["Run", "Training features", "lr", "alpha", "beta", "Sparsity weight",
                            "HSIC weight", "Temperature", "p", "Mask mean", "Adversary (%)",
                            "Holdout accuracy (%)", "Mean accuracy (%)", "Mean AP (%)"],
                           rows, text_columns=2), ""]


def flatten(d, prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}, so two configs can be compared key by key."""
    flat = {}
    for key, value in d.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def what_changed(previous, current):
    """One line listing the settings that differ between two runs."""
    a = flatten({k: v for k, v in previous.items() if k not in runs.RUN_INFO_KEYS})
    b = flatten({k: v for k, v in current.items() if k not in runs.RUN_INFO_KEYS})
    changes = [f"{k}: {a.get(k, '(not set)')} -> {b.get(k, '(not set)')}"
               for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return "; ".join(changes) if changes else "same settings (rerun)"


def write_results_md():
    finished = load_finished_runs()
    published = pd.read_csv(PUBLISHED_CSV) if PUBLISHED_CSV.exists() else pd.DataFrame(
        columns=["method", "metric", "source", "note"] + config.GENERATORS)
    out = ["# Results", "",
           "Generated by `scripts/make_report.py` from the folders in `runs/`. Do not edit by hand.",
           "",
           "All models are trained on Stable Diffusion v1.4 only and tested on the val images of "
           "8 generators (1,000 real + 1,000 fake each). Accuracy uses a threshold of 0.5. "
           "`sdv14` is the training generator; the other 7 were never seen in training.",
           "",
           f"**Main protocol: `{config.MAIN_VARIANT}`**: {VARIANT_NOTES[config.MAIN_VARIANT]}. "
           "Real GenImage images are JPEG files and fake ones are PNG, so without this step a "
           "detector can use the file format as a shortcut.",
           ""]

    for metric, title in METRIC_TITLES.items():
        out += [f"## Main table: cross-generator {title}, `{config.MAIN_VARIANT}` protocol", "",
                main_table(finished, published, metric), ""]
    out += main_table_notes(finished, published)

    out += causal_mask_table(finished)
    out += causal_clip_table(finished)

    out += ["## Shortcut comparison: Model B on each preprocessing variant", ""]
    out += [f"- `{v}`: {VARIANT_NOTES[v]}" for v in config.VARIANTS]
    for metric, title in METRIC_TITLES.items():
        out += ["", f"{title[0].upper() + title[1:]}:", "",
                variant_table(finished, "linearprobe", metric)]
    out.append("")

    out += ["## Cross-check of Model B: scikit-learn logistic regression on the same features", "",
            "Accuracy (%). These rows should be close to the Model B rows above.", "",
            variant_table(finished, "linearprobe", "accuracy", key="sklearn_reference",
                          label="sklearn logreg"), ""]

    out += ["## All runs", ""]
    rows = [[f"`{r['config']['run_name']}`", r["config"]["model"], r["config"]["variant"],
             pct(r["metrics"]["mean"]["accuracy"]), pct(r["metrics"]["mean"]["average_precision"]),
             r["config"]["created"][:10]] for r in finished]
    out += [markdown_table(["Run", "Model", "Variant", "Mean accuracy (%)", "Mean AP (%)", "Date"],
                           rows, text_columns=3), ""]

    out += ["## What changed between runs", ""]
    for i, run in enumerate(finished):
        name = run["config"]["run_name"]
        if i == 0:
            out.append(f"- `{name}`: first run")
        else:
            out.append(f"- `{name}`: {what_changed(finished[i - 1]['config'], run['config'])}")
    out.append("")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / "RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path
