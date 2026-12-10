"""Builds results/RESULTS.md from the run folders. Nothing is trained or evaluated here."""
import json

import pandas as pd

from src import config, runs
from src.metrics import RANDOM_GUESS

COLUMNS = config.GENERATORS + ["mean"]
PUBLISHED_CSV = config.RESULTS_DIR / "published_baselines.csv"   # typed in by hand, with sources

VARIANT_NOTES = {
    "orig": "standard CLIP preprocess only; kept as the shortcut comparison",
    "jpeg": "every image, real and fake, is re-encoded to JPEG quality 95 first",
    "jpeg_res": "shorter side resized to 256 px, center crop 256 x 256, then JPEG quality 95",
}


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


def newest_per_model(finished, variants):
    """{(model, variant): run}, keeping only the newest run of each, in the order of `variants`."""
    newest = {}
    for run in finished:                       # later runs replace earlier ones
        cfg = run["config"]
        if cfg["variant"] in variants:
            newest[(cfg["model"], cfg["variant"])] = run
    return dict(sorted(newest.items(), key=lambda item: variants.index(item[0][1])))


def cross_generator_table(finished, metric, variants, key=None, label=None, show_variant=True):
    """Rows = models (newest run of each model + variant), columns = generators + mean.

    key=None reads the model's own numbers; key="sklearn_reference" reads the cross-check.
    """
    rows = []
    for (model, variant), run in newest_per_model(finished, variants).items():
        table = run["metrics"] if key is None else run["metrics"][key]
        values = dict(table["per_generator"], mean=table["mean"])
        name = (label or model) + (f" ({variant})" if show_variant else "")
        rows.append([name] + [pct(values[c][metric]) for c in COLUMNS])
    rows.append(["random guess"] + [pct(RANDOM_GUESS)] * len(COLUMNS))
    return markdown_table(["Model"] + COLUMNS, rows)


def published_section(finished):
    """Published numbers next to ours, on the generators that both report.

    The published numbers are typed by hand into results/published_baselines.csv,
    with their source. An empty cell means the paper has no number for that generator.
    """
    if not PUBLISHED_CSV.exists():
        return []
    published = pd.read_csv(PUBLISHED_CSV)
    titles = {"accuracy": "Accuracy (%)", "average_precision": "Average precision (%)"}
    out = ["## Sanity check against published numbers", "",
           "Published rows are copied by hand into `results/published_baselines.csv`. "
           "Only generators that the paper reports are shown, and the mean is computed by us "
           "over these columns for every row. The setups differ (see the notes), so expect "
           "similar numbers, not equal ones.", ""]
    for metric, title in titles.items():
        rows_pub = published[published.metric == metric]
        if rows_pub.empty:
            continue
        shared = [g for g in config.GENERATORS if rows_pub[g].notna().all()]
        rows = []
        for _, r in rows_pub.iterrows():
            values = [float(r[g]) for g in shared]
            rows.append([f"{r['method']} (published)"] + [f"{v:.1f}" for v in values]
                        + [f"{sum(values) / len(values):.1f}"])
        for (model, variant), run in newest_per_model(finished, config.VARIANTS).items():
            values = [100 * run["metrics"]["per_generator"][g][metric] for g in shared]
            rows.append([f"{model} ({variant}), ours"] + [f"{v:.1f}" for v in values]
                        + [f"{sum(values) / len(values):.1f}"])
        out += [f"{title}:", "",
                markdown_table(["Model"] + shared + [f"mean of these {len(shared)}"], rows), ""]
    out.append("Sources and differences:")
    out.append("")
    for _, r in published.iterrows():
        out.append(f"- **{r['method']}, {r['metric']}**: {r['source']}. {r['note']}")
    out.append("")
    return out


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
    main = [config.MAIN_VARIANT]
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

    out += [f"## Main table: cross-generator accuracy (%), `{config.MAIN_VARIANT}` protocol", "",
            cross_generator_table(finished, "accuracy", main, show_variant=False), ""]
    out += [f"## Main table: cross-generator average precision (%), `{config.MAIN_VARIANT}` protocol", "",
            cross_generator_table(finished, "average_precision", main, show_variant=False), ""]

    out += published_section(finished)

    out += ["## Shortcut comparison: the same model on each preprocessing variant", ""]
    out += [f"- `{v}`: {VARIANT_NOTES[v]}" for v in config.VARIANTS]
    out += ["", "Accuracy (%):", "",
            cross_generator_table(finished, "accuracy", config.VARIANTS), "",
            "Average precision (%):", "",
            cross_generator_table(finished, "average_precision", config.VARIANTS), ""]

    with_check = [r for r in finished if "sklearn_reference" in r["metrics"]]
    if with_check:
        out += ["## Cross-check: scikit-learn logistic regression on the same features", "",
                "Accuracy (%). These rows should be close to the linear probe rows above.", "",
                cross_generator_table(with_check, "accuracy", config.VARIANTS,
                                      key="sklearn_reference", label="sklearn logreg"), ""]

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
