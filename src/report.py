"""Builds results/RESULTS.md from the run folders. Nothing is trained or evaluated here.

Also writes the report-ready copies: the tables T1 to T5 in results/tables/ (.md and
.csv) and the key figures in results/figures_report/.
"""
import json
import math
import shutil

import pandas as pd

from src import config, runs, thresholds
from src.metrics import RANDOM_GUESS

COLUMNS = config.GENERATORS + ["mean"]
NO_BIGGAN = [g for g in config.GENERATORS if g != "biggan"]
PUBLISHED_CSV = config.RESULTS_DIR / "published_baselines.csv"   # typed in by hand, with sources
TABLES_DIR = config.RESULTS_DIR / "tables"            # report-ready tables T1 to T5 (.md and .csv)
FIGURES_DIR = config.RESULTS_DIR / "figures_report"   # copies of the key figures
T1_VARIANTS = ["orig", "res_only", "jpeg", "jpeg_res"]   # row order of table T1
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
    """The main table as markdown, with a last row for random guess."""
    header, rows = main_table_rows(finished, published, metric)
    rows.append(["random guess"] + [pct(RANDOM_GUESS)] * (len(header) - 1))
    return markdown_table(header, rows)


def main_table_rows(finished, published, metric):
    """Rows = our models and the published rows; columns = 8 generators + means. Returns (header, rows)."""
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
        # a mean is only given if the paper has a number for every generator in it
        means = []
        for generators in (config.GENERATORS, NO_BIGGAN):
            known = [float(r[g]) for g in generators if pd.notna(r[g])]
            means.append(f"{sum(known) / len(known):.1f}" if len(known) == len(generators) else MISSING)
        rows.append([f"{r['method']} (published)"] + cells + means)
    return header, rows


def published_sources(published, metric):
    """One sentence part naming where each published row of this metric was copied from."""
    rows = published[published.metric == metric]
    return "; ".join(f"{r['method']}: {r['source']}" for _, r in rows.iterrows())


def main_table_notes(finished, published):
    out = ["Notes on the main tables:", "",
           "- `mean` is over all 8 generators. `mean w/o biggan` is over the 7 generators that every "
           "published row reports. Both are computed by us for every row.",
           f"- `{MISSING}`: the paper has no number for this cell (or for one of the cells of this mean)."]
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
    header, rows = causal_mask_rows(finished)
    return ["## Model D v1 (simplified): settings tried", "",
            "Kept dimensions = mask value above 0.5. Holdout = 4,000 SD v1.4 images (used to choose); "
            "the mean columns are the test results over 8 generators (not used to choose).", "",
            markdown_table(header, code_first_column(rows), text_columns=2), ""]


def code_first_column(rows):
    """The same rows with the run name (first column) in code style, for markdown."""
    return [[f"`{row[0]}`"] + row[1:] for row in rows]


def causal_mask_rows(finished):
    """(header, rows) of the D v1 settings table. 'Main table' = yes for the chosen run."""
    chosen = main_run("causalmask", finished)
    rows = []
    for r in finished:
        cfg, m = r["config"], r["metrics"]
        if cfg["model"] != "causalmask":
            continue
        mark = "yes" if chosen and cfg["run_name"] == chosen["config"]["run_name"] else ""
        rows.append([cfg["run_name"], mark, cfg["sparsity_weight"], cfg["hsic_weight"],
                     f"{m['mask']['kept_dims']} / {m['mask']['total_dims']}",
                     pct(m["holdout"]["accuracy"]), pct(m["mean"]["accuracy"]),
                     pct(m["mean"]["average_precision"])])
    return ["Run", "Main table", "Sparsity weight", "HSIC weight", "Kept dimensions",
            "Holdout accuracy (%)", "Mean accuracy (%)", "Mean AP (%)"], rows


def causal_clip_rows(finished):
    """(header, rows) of the D v2 settings table. 'Main table' = yes for the chosen run of each kind."""
    models = {"causalclip": "original", "causalclip-aug": "original + augmented"}
    tried = [r for r in finished if r["config"]["model"] in models]
    chosen = [run["config"]["run_name"] for run in (main_run(m, finished) for m in models) if run]
    rows = []
    for r in sorted(tried, key=lambda r: list(models).index(r["config"]["model"])):   # no-aug runs first
        cfg, m = r["config"], r["metrics"]
        rows.append([cfg["run_name"], "yes" if cfg["run_name"] in chosen else "", models[cfg["model"]],
                     cfg["lr"], cfg["alpha"], cfg["beta"], cfg["sparsity_weight"], cfg["hsic_weight"],
                     cfg["temperature"], cfg["drop_prob"], f"{m['mask']['mean_value']:.3f}",
                     pct(m["adversary_holdout_accuracy"]), pct(m["holdout"]["accuracy"]),
                     pct(m["mean"]["accuracy"]), pct(m["mean"]["average_precision"])])
    return ["Run", "Main table", "Training features", "lr", "alpha", "beta", "Sparsity weight",
            "HSIC weight", "Temperature", "p", "Mask mean", "Adversary (%)",
            "Holdout accuracy (%)", "Mean accuracy (%)", "Mean AP (%)"], rows


def causal_clip_table(finished):
    """Every setting tried for Model D v2, so the choice of the main-table row can be checked."""
    header, rows = causal_clip_rows(finished)
    if not rows:
        return []
    return ["## Model D v2 (faithful): settings tried", "",
            "The paper gives no loss weights, temperature or drop probability, so these are our "
            "choices. alpha = adversarial term, beta = consistency term, p = drop probability of the "
            "consistency term. Mask mean = average mask value on the holdout (1 = keep everything). "
            "Adversary = how often the adversary gets the label right from the non-causal part "
            "(holdout; 50% = it found nothing). Holdout = 4,000 SD v1.4 images, never augmented (used "
            "to choose); the mean columns are the test results over 8 generators (not used to choose). "
            "The main-table run of each kind is the sparsest mask among the runs within 0.5 points of "
            "the best holdout accuracy.", "",
            markdown_table(header, code_first_column(rows), text_columns=3), ""]


# ---- report-ready tables and figures -------------------------------------------

def shortcut_rows(finished):
    """(header, rows): Model B on the four preprocessing variants, accuracy then average precision."""
    runs_by_variant = newest_per_variant(finished, "linearprobe")
    if main_run("linearprobe", finished):                       # jpeg: the frozen Model B run
        runs_by_variant[config.MAIN_VARIANT] = main_run("linearprobe", finished)
    rows = []
    for metric, title in METRIC_TITLES.items():
        for variant in T1_VARIANTS:
            if variant in runs_by_variant:
                m = runs_by_variant[variant]["metrics"]
                values = dict(m["per_generator"], mean=m["mean"])
                rows.append([f"B on {variant}", title] + [pct(values[c][metric]) for c in COLUMNS])
    return ["Model", "Metric"] + COLUMNS, rows


def write_table(name, caption, parts):
    """Write results/tables/<name>.md and results/tables/<name>.csv.

    parts = [(subtitle, header, rows, text_columns), ...]. Most tables have one
    part with subtitle "". Both files start with the caption. In the .csv the
    caption is a comment line starting with '#', so pandas reads the file with
    pd.read_csv(file, comment="#").
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    number = name.split("_")[0]
    md, frames = [f"**Table {number}.** {caption}", ""], []
    for subtitle, header, rows, text_columns in parts:
        if subtitle:
            md += [f"{subtitle}:", ""]
        md += [markdown_table(header, rows, text_columns), ""]
        frame = pd.DataFrame(rows, columns=header).replace(MISSING, "")
        if subtitle:
            frame.insert(0, "Part", subtitle)
        frames.append(frame)
    (TABLES_DIR / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    with open(TABLES_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        f.write(f"# Table {number}. {caption}\n")
        pd.concat(frames).to_csv(f, index=False)


def write_report_tables(finished, published):
    """The tables of the written report, each as its own .md and .csv file in results/tables/."""
    setup = ("trained on SD v1.4 only, tested on the val images of 8 generators "
             "(1,000 real + 1,000 fake each)")
    jpeg = f"`{config.MAIN_VARIANT}` protocol (every image, real and fake, re-encoded to JPEG quality {config.JPEG_QUALITY})"
    not_run = [label.split(":")[0] for model, label in config.MODEL_LABELS.items()
               if main_run(model, finished) is None]
    missing = f" Not run yet: {', '.join(not_run)}." if not_run else ""

    header, rows = shortcut_rows(finished)
    write_table("T1_format_shortcut",
                "File-format shortcut: Model B (linear probe on frozen CLIP ViT-L/14) trained and tested "
                "on four preprocessing variants, in %. orig = files as they are (real = JPEG, fake = PNG); "
                "res_only = every image resized to 256 px, no JPEG step; jpeg = every image re-encoded to "
                f"JPEG quality {config.JPEG_QUALITY} (the main protocol); jpeg_res = resized, then JPEG. "
                f"Each row is {setup}.",
                [("", header, rows, 2)])
    for name, metric in (("T2_main", "accuracy"), ("T3_main_ap", "average_precision")):
        header, rows = main_table_rows(finished, published, metric)
        threshold = " (threshold 0.5)" if metric == "accuracy" else ""
        write_table(name,
                    f"Cross-generator {METRIC_TITLES[metric]}{threshold} of all models, {setup}. Our rows use "
                    f"the {jpeg}. The published rows are copied from other papers and use those papers' "
                    f"setups, which mention no JPEG step ({published_sources(published, metric)}); "
                    f"{MISSING} = not reported. Random guess = {pct(RANDOM_GUESS)}.{missing}",
                    [("", header, rows, 1)])
    v1_header, v1_rows = causal_mask_rows(finished)
    v2_header, v2_rows = causal_clip_rows(finished)
    write_table("T4_d_settings",
                f"All settings tried for Model D on the {jpeg}, {setup}. The main-table run of each kind "
                "was chosen on the holdout only (4,000 SD v1.4 images): the sparsest mask among the runs "
                "within 0.5 points of the best holdout accuracy. The mean test columns were not used to "
                "choose. All numbers in %, except the weights and the mask columns.",
                [("D v1 (simplified mask)", v1_header, v1_rows, 2),
                 ("D v2 (CausalCLIP as in the paper)", v2_header, v2_rows, 3)])
    parts = threshold_parts(finished)
    if parts:                                   # only after scripts/threshold_analysis.py has run
        write_table("T5_threshold", f"{THRESHOLD_CAPTION} Rows: our models on the {jpeg}, {setup}.", parts)


# ---- threshold analysis (table T5) -----------------------------------------------

THRESHOLD_CAPTION = (
    "Threshold analysis. Instead of 0.5, the decision threshold is set from the 2,000 REAL holdout "
    "images only (ImageNet photos from the SD v1.4 training folder, not trained on): t_95 and t_99 are "
    "the 95th and 99th percentile of their logits, so 5% and 1% of the real holdout images are called "
    "fake. Fake images of the test generators are never used to choose a threshold. The two 'TPR at a "
    "fixed FPR' parts are for comparison only: there the threshold is set on each generator's own "
    "real test images. FPR = share of real images called fake, TPR = share of fake images called "
    "fake. All numbers in %, except the thresholds.")


def threshold_parts(finished):
    """The parts of table T5, as [(subtitle, header, rows, text_columns), ...].

    One row per model whose main-table run has saved logits (runs/<run>/logits/,
    written by scripts/threshold_analysis.py). Empty list if no run has them.
    """
    analysed = []                               # (model label, thresholds, per-generator table)
    for model, label in config.MODEL_LABELS.items():
        run = main_run(model, finished)
        run_dir = config.RUNS_DIR / run["config"]["run_name"] if run else None
        if run_dir and thresholds.has_logits(run_dir):
            cut, table = thresholds.analyse(thresholds.load_logits(run_dir))
            analysed.append((label, cut, table.set_index("generator")))
    if not analysed:
        return []

    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    def part(subtitle, column):
        """One part: the given column of every model's table, in %, with the two means."""
        rows = []
        for label, _, table in analysed:
            values = 100 * table[column]
            unseen = values.drop(config.TRAIN_GENERATOR)
            rows.append([label] + [f"{values[g]:.1f}" for g in config.GENERATORS]
                        + [f"{values.mean():.1f}", f"{unseen.mean():.1f}"])
        return (subtitle, ["Model"] + config.GENERATORS + ["mean", "mean unseen (7)"], rows, 1)

    threshold_rows = [[label, f"{cut['t_95']:.2f}", f"{sigmoid(cut['t_95']):.6f}",
                       f"{cut['t_99']:.2f}", f"{sigmoid(cut['t_99']):.6f}"] for label, cut, _ in analysed]
    return [
        ("Thresholds, set on the real holdout images only (score = sigmoid of the logit; the usual "
         "threshold is logit 0 = score 0.5)",
         ["Model", "t_95 (logit)", "t_95 (score)", "t_99 (logit)", "t_99 (score)"], threshold_rows, 1),
        part("Accuracy at the usual threshold 0.5, as in T2 (for comparison)", "accuracy_0.5"),
        part("Accuracy at t_95", "accuracy_t_95"),
        part("Accuracy at t_99", "accuracy_t_99"),
        part("FPR that t_95 gives on each generator's real test images (5.0 on the holdout)", "fpr_t_95"),
        part("FPR that t_99 gives on each generator's real test images (1.0 on the holdout)", "fpr_t_99"),
        part("TPR that t_95 gives on each generator's fake test images", "tpr_t_95"),
        part("Comparison only: TPR at 5% FPR, threshold set on each generator's own real test images",
             "tpr_at_5pct_fpr"),
        part("Comparison only: TPR at 1% FPR, threshold set on each generator's own real test images",
             "tpr_at_1pct_fpr"),
    ]


def threshold_section(finished):
    """The threshold analysis as a section of RESULTS.md (the same parts as table T5)."""
    parts = threshold_parts(finished)
    if not parts:
        return []
    out = ["## Threshold analysis: threshold set from real holdout images only", "",
           THRESHOLD_CAPTION + " Made by `scripts/threshold_analysis.py` from the main-table runs.", ""]
    for subtitle, header, rows, text_columns in parts:
        out += [f"{subtitle}:", "", markdown_table(header, rows, text_columns), ""]
    return out


def write_report_figures(finished):
    """Copy the key figures from the run folders to results/figures_report/ under clear names."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIGURES_DIR.glob("*.png"):
        old.unlink()
    # (file name start, run, figures to copy)
    picks = []
    for model in config.MODEL_LABELS:
        figures = ["accuracy_per_generator"]
        if model in ("resnet50", "cliplora"):           # trained on images: the curves are worth showing
            figures += ["loss_curve", "test_per_epoch", "test_per_epoch_ap"]
        picks.append((config.MODEL_FILE_NAMES[model], main_run(model, finished), figures))
    picks.append(("modelB_linear_probe_orig_no_jpeg_step",
                  newest_per_variant(finished, "linearprobe").get("orig"), ["accuracy_per_generator"]))

    index = ["# Figures for the report", "",
             "Copied by `scripts/make_report.py` from the run folders. Do not edit by hand.", ""]
    for name, run, figures in picks:
        if run is None:
            continue
        run_name = run["config"]["run_name"]
        for figure in figures:
            source = config.RUNS_DIR / run_name / "figures" / f"{figure}.png"
            if source.exists():
                shutil.copyfile(source, FIGURES_DIR / f"{name}_{figure}.png")
                index.append(f"- `{name}_{figure}.png`: from `runs/{run_name}/figures/{figure}.png`")
    (FIGURES_DIR / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")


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

    out += threshold_section(finished)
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

    # the same numbers once more, as separate files for the written report
    write_report_tables(finished, published)
    write_report_figures(finished)
    return path
