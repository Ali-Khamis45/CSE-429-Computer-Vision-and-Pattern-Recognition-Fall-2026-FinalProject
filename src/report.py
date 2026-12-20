"""Builds results/RESULTS.md from the run folders. Nothing is trained or evaluated here.

Also writes the report-ready copies: the tables T1 to T10 in results/tables/ (.md and
.csv) and the key figures in results/figures_report/. T7 to T10 come from
src/report_experiments.py and appear once their experiment has run.
"""
import json
import math
import shutil

import numpy as np
import pandas as pd

from src import config, heatmaps, report_experiments, runs, thresholds
from src.metrics import RANDOM_GUESS

COLUMNS = config.GENERATORS + ["mean"]
NO_BIGGAN = [g for g in config.GENERATORS if g != "biggan"]
PUBLISHED_CSV = config.RESULTS_DIR / "published_baselines.csv"   # typed in by hand, with sources
TABLES_DIR = config.RESULTS_DIR / "tables"            # report-ready tables T1 to T6 (.md and .csv)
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
    parts = faithfulness_parts(finished)
    if parts:                                   # only after scripts/heatmaps.py has run
        write_table("T6_faithfulness", f"{FAITHFULNESS_CAPTION} Models: A, B and C on the {jpeg}.", parts)
    for name, caption, parts in report_experiments.tables():   # T7 to T10, once their experiment has run
        write_table(name, caption, parts)


def experiment_sections():
    """T7 to T10 as sections of RESULTS.md (the same parts as the table files)."""
    out = []
    for name, caption, parts in report_experiments.tables():
        out += [f"## Table {name.split('_')[0]}", "", caption, ""]
        for subtitle, header, rows, text_columns in parts:
            out += [f"{subtitle}:", "", markdown_table(header, rows, text_columns), ""]
    return out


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


# ---- heatmaps and the deletion test (table T6) --------------------------------------

HEATMAP_MODELS = ["resnet50", "linearprobe", "cliplora"]         # Models A, B and C
EASY_GENERATORS = ["sdv14", "sdv15", "wukong"]                   # the training generator and the two closest to it (F7)
FILL_NOTES = {"blur": "deleted cells replaced by a blurred copy of the image (main test)",
              "gray": "deleted cells replaced by gray (second test)"}

FAITHFULNESS_CAPTION = (
    "Deletion test of the heatmaps (after Kuturin et al. 2026): does a map find the parts of the image "
    "that the model uses? Images: a fixed random sample of 50 fake + 50 real test images per generator "
    "(800 images, seed 42, `results/heatmap_sample.csv`), the same for every model and every map. A map "
    "is a 16 x 16 grid of cells (one cell = 14 x 14 pixels of the 224 x 224 model input). The 10%, 20% "
    "and 30% of the cells that a map ranks highest are deleted and the drop of the fake logit is "
    "measured (positive = the image looks less fake to the model). Mean drop = mean of the three drops. "
    "Two controls never look at the model: a random map and a center map (highest in the middle). "
    "'Over random' and 'over best control' = how much larger the mean drop of a map is than the mean "
    "drop of that control on the same image, averaged over the images, with a 95% bootstrap interval "
    "(2,000 resamples of the images). The best control is the control with the larger mean drop in "
    "that part of the table. A map 'beats the best control' only if the lower end of that interval is "
    "above zero. Detected fakes = fake images with a logit above the model's t_95 (table T5); flips = "
    "share of them that fall to t_95 or below after 30% of the cells are deleted. Occlusion maps are "
    "made with a gray patch, so the gray fill favours occlusion; the blur fill is the main test. "
    "Model A (a ResNet) has no attention, so it has no attention rollout. All drops are in logit units. "
    "Two parts split the detected fakes into SD v1.4, SD v1.5 and Wukong (the training generator and the "
    "two generators closest to it) and the other five generators.")


def heatmap_results(finished):
    """What scripts/heatmaps.py saved for Models A, B and C.

    Returns [(model letter, run folder, t_95 of the model, its deletion.csv as a table), ...].
    """
    found = []
    for model in HEATMAP_MODELS:
        run = main_run(model, finished)
        run_dir = config.RUNS_DIR / run["config"]["run_name"] if run else None
        if run_dir and (run_dir / "heatmaps" / "deletion.csv").exists() and thresholds.has_logits(run_dir):
            t_95 = thresholds.analyse(thresholds.load_logits(run_dir))[0]["t_95"]
            found.append((config.MODEL_LABELS[model].split(":")[0], run_dir, t_95,
                          pd.read_csv(run_dir / "heatmaps" / "deletion.csv")))
    return found


def with_interval(advantage):
    """(mean, low, high) -> '+1.23 [+0.98, +1.50]'."""
    mean, low, high = advantage
    return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"


def faithfulness_parts(finished):
    """The parts of table T6, as [(subtitle, header, rows, text_columns), ...]. Empty list before the heatmap run."""
    results = heatmap_results(finished)
    if not results:
        return []
    parts = []

    def deletion_part(title, fill, group, generators=config.GENERATORS):
        """One part: every model and map, for one fill, one group of images and some of the generators."""
        detected = group == "detected fakes"
        header = ["Model", "Map", "Images", "Drop at 10%", "Drop at 20%", "Drop at 30%", "Mean drop",
                  "Over random [95% interval]", "Over best control [95% interval]", "Beats the best control"]
        header += ["Flips (%)"] if detected else []
        rows, best = [], []
        for letter, _, t_95, deletion in results:
            chosen = deletion[deletion.generator.isin(generators)]
            summary, best_control = heatmaps.faithfulness(chosen, t_95, fill, group)
            best.append(f"{letter}: {best_control}")
            for r in summary:
                name = heatmaps.METHOD_NAMES[r["map"]]
                if r["n"] == 0:                                # the model detects no fake of the sample
                    rows.append([letter, name, 0] + [MISSING] * (len(header) - 3))
                    continue
                control = r["map"] in heatmaps.CONTROLS
                row = [letter, name, r["n"]] + [f"{r[f'drop_{round(100 * f)}']:.2f}" for f in heatmaps.FRACTIONS]
                row += [f"{r['mean_drop']:.2f}",
                        "-" if r["map"] == "random" else with_interval(r["over_random"]),
                        "-" if r["map"] == best_control else with_interval(r["over_best_control"]),
                        "(control)" if control else ("yes" if r["over_best_control"][1] > 0 else "no")]
                row += [pct(r["flips"])] if detected else []
                rows.append(row)
        return (f"{title}, {FILL_NOTES[fill]}. Best control: {', '.join(best)}", header, rows, 2)

    # ---- the deletion test: one part per fill and group of images ----
    for fill in heatmaps.FILLS:
        for group in heatmaps.GROUPS:
            parts.append(deletion_part(group[0].upper() + group[1:], fill, group))

    # ---- the main test again, split by generator group ----
    others = [g for g in config.GENERATORS if g not in EASY_GENERATORS]
    parts.append(deletion_part("Detected fakes of SD v1.4, SD v1.5 and Wukong only", "blur", "detected fakes",
                               EASY_GENERATORS))
    parts.append(deletion_part("Detected fakes of the other five generators only", "blur", "detected fakes", others))

    # ---- how many fakes of the sample each model detects ----
    rows = []
    for letter, _, t_95, deletion in results:
        images = deletion.drop_duplicates("image")
        hits = images[(images.label == 1) & (images.logit_original > t_95)].generator.value_counts()
        counts = [int(hits.get(g, 0)) for g in config.GENERATORS]
        rows.append([letter] + counts + [sum(counts)])
    per_generator = int((results[0][3].drop_duplicates("image").label == 1).sum() / len(config.GENERATORS))
    parts.append((f"Detected fakes in the sample, of {per_generator} fake images per generator (logit above t_95)",
                  ["Model"] + config.GENERATORS + ["total"], rows, 1))

    # ---- how far the detected fakes are above the threshold ----
    rows = []
    for letter, _, t_95, deletion in results:
        images = deletion.drop_duplicates("image")
        margin = images[(images.label == 1) & (images.logit_original > t_95)].logit_original - t_95
        rows.append([letter, f"{t_95:.2f}", len(margin), f"{margin.median() + t_95:.2f}", f"{margin.median():.2f}",
                     pct((margin < 2).mean())])
    parts.append(("Detected fakes: how far their logit is above t_95. A deletion flips the decision only if the "
                  "drop is larger than this distance",
                  ["Model", "t_95 (logit)", "Detected fakes", "Median logit", "Median distance above t_95",
                   "Within 2 logits of t_95 (%)"], rows, 1))

    # ---- do two maps of the same image agree? ----
    saved = {letter: {m: np.load(run_dir / "heatmaps" / f"{m}.npy") for m in heatmaps.METHODS
                      if (run_dir / "heatmaps" / f"{m}.npy").exists()} for letter, run_dir, _, _ in results}
    pairs = [(f"{letter}: Grad-CAM against occlusion", maps["gradcam"], maps["occlusion"])
             for letter, maps in saved.items()]
    if "B" in saved and "C" in saved:
        pairs += [(f"{heatmaps.METHOD_NAMES[m]}: Model B against Model C", saved["B"][m], saved["C"][m])
                  for m in heatmaps.METHODS]
    rows = []
    for title, maps_a, maps_b in pairs:
        agreement = heatmaps.rank_agreement(maps_a, maps_b)
        valid = agreement[np.isfinite(agreement)]
        rows.append([title, len(valid), f"{valid.mean():.2f}", f"{np.median(valid):.2f}",
                     f"{valid.min():.2f}", f"{valid.max():.2f}"])
    parts.append(("Agreement between two maps of the same image: Spearman rank correlation per image "
                  "(1 = the same ranking of the cells, 0 = no relation). Flat maps are left out",
                  ["Maps compared", "Images", "Mean", "Median", "Lowest", "Highest"], rows, 1))

    # ---- maps that cannot rank the cells ----
    rows = []
    for letter, run_dir, t_95, deletion in results:
        images = deletion.drop_duplicates("image").sort_values("image")       # one row per image, in map order
        fake = (images.label == 1).to_numpy()
        logit = images.logit_original.to_numpy()
        detected = fake & (logit > t_95)
        for method in heatmaps.METHODS:
            file = run_dir / "heatmaps" / f"{method}.npy"
            if file.exists():
                maps = np.load(file)
                flat = np.ptp(maps.reshape(len(maps), -1), axis=1) == 0
                rows.append([letter, heatmaps.METHOD_NAMES[method], f"{flat.sum()} of {len(flat)}",
                             f"{flat[detected].sum()} of {detected.sum()}",
                             f"{flat[fake].sum()} of {fake.sum()}", f"{flat[~fake].sum()} of {(~fake).sum()}",
                             f"{np.median(logit[flat]):.2f}" if flat.any() else MISSING,
                             f"{logit[flat].max():.2f}" if flat.any() else MISSING,
                             f"{np.median(logit[~flat]):.2f}"])
    parts.append(("Flat maps: maps with the same value in every cell. Such a map cannot rank the cells, so the "
                  "deletion test deletes random cells for it. For Grad-CAM this happens when no cell has "
                  "positive evidence for 'fake' and the ReLU step sets every cell to zero. The last three "
                  "columns are the fake logit of the images",
                  ["Model", "Map", "All images", "Detected fakes", "All fakes", "Real images",
                   "Median logit, flat maps", "Highest logit, flat maps", "Median logit, other maps"], rows, 2))

    # ---- sanity check: the maps again after the linear head was re-initialised (Model C) ----
    rows = []
    for letter, run_dir, _, _ in results:
        file = run_dir / "heatmaps" / "sanity.csv"
        if file.exists():
            for method, table in pd.read_csv(file).groupby("method", sort=False):
                valid = table.spearman.dropna()
                rows.append([letter, heatmaps.METHOD_NAMES[method], len(table), len(valid),
                             f"{valid.mean():.2f}", f"{valid.median():.2f}",
                             f"{valid.min():.2f}", f"{valid.max():.2f}"])
    if rows:
        parts.append(("Sanity check (model randomisation, Adebayo et al. 2018): the linear head is replaced by "
                      "a random one (seed 42) and the maps are made again. Spearman rank correlation between "
                      "the map of the trained model and the new map, per image; 1 = the map did not change. "
                      "Compared = images where both maps can rank the cells",
                      ["Model", "Map", "Images", "Compared", "Mean", "Median", "Lowest", "Highest"], rows, 2))
    return parts


def faithfulness_section(finished):
    """The heatmap results as a section of RESULTS.md (the same parts as table T6)."""
    parts = faithfulness_parts(finished)
    if not parts:
        return []
    out = ["## Heatmaps: deletion test", "",
           FAITHFULNESS_CAPTION + " Made by `scripts/heatmaps.py` from the main-table runs of Models A, B "
           "and C. Example figures: `results/figures_report/*_heatmap_examples.png` and "
           "`*_heatmap_deletion.png`.", ""]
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
        if model in HEATMAP_MODELS:                     # made by scripts/heatmaps.py
            figures += ["heatmap_examples", "heatmap_deletion"]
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
    for source, name in report_experiments.FIGURES:              # the later experiments (T7 to T10)
        if source.exists():
            shutil.copyfile(source, FIGURES_DIR / name)
            index.append(f"- `{name}`: from `{source.relative_to(config.ROOT).as_posix()}`")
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
    out += faithfulness_section(finished)
    out += experiment_sections()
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
