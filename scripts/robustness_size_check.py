"""Experiment 3, extra check: do Model C's scores under the image changes follow image size?

Uses only the saved logits of scripts/robustness.py (runs/E3_robustness/logits/) and the
sizes of the test images (read from the file headers). Nothing is chosen here; t_95 is the
clean-holdout threshold of each main run, as in robustness.py.

Output: runs/E3_robustness/size_check.txt
Run:    .venv\\Scripts\\python scripts\\robustness_size_check.py      (about 1 minute)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import pandas as pd
from PIL import Image

from src import config, thresholds
from src.report import load_finished_runs, main_run

OUT_DIR = config.RUNS_DIR / "E3_robustness"
MODELS = {"A": "resnet50", "B": "linearprobe", "C": "cliplora"}


def main():
    finished = load_finished_runs()
    t95 = {}
    for letter, name in MODELS.items():
        saved = pd.read_csv(config.RUNS_DIR / main_run(name, finished)["config"]["run_name"] / "logits" / "holdout.csv")
        t95[letter] = thresholds.threshold_for(saved.logit[saved.label == 0].to_numpy(), 0.05)

    df = pd.concat([pd.read_csv(OUT_DIR / "logits" / f"{g}.csv").assign(generator=g) for g in config.GENERATORS],
                   ignore_index=True)
    sizes = [Image.open(config.ROOT / p).size for p in df.path]
    df["short"] = [min(s) for s in sizes]
    df["long"] = [max(s) for s in sizes]

    lines = [f"t_95: " + ", ".join(f"{k} {v:.3f}" for k, v in t95.items()),
             f"images with longest side > 1600 px: {int((df.long > 1600).sum())} of {len(df)}", "",
             "shorter side in px, median per generator (real / fake):"]
    med = df.groupby(["generator", "label"]).short.median().unstack()
    lines += [f"  {g:<10} {med.loc[g, 0]:6.0f} / {med.loc[g, 1]:6.0f}" for g in config.GENERATORS]
    lines += ["", "Model C, median logit per generator and class: clean / jpeg50 / down50 / blur2"]
    for g in config.GENERATORS:
        for label, kind in ((0, "real"), (1, "fake")):
            s = df[(df.generator == g) & (df.label == label)]
            lines.append(f"  {g:<10} {kind}  {s.C_clean.median():6.2f} / {s.C_jpeg50.median():6.2f} / "
                         f"{s.C_down50.median():6.2f} / {s.C_blur2.median():6.2f}")
    real = df[df.label == 0].copy()
    real["group"] = pd.cut(real.short, [0, 299, 374, 100_000], labels=["under 300", "300 to 374", "375 and more"])
    lines += ["", "Real photos by shorter side: share called fake by Model C at t_95, clean -> jpeg50 (%), "
                  "median logit change"]
    for group, s in real.groupby("group", observed=True):
        lines.append(f"  {group:<13} n={len(s):5d}  {100 * (s.C_clean > t95['C']).mean():5.1f} -> "
                     f"{100 * (s.C_jpeg50 > t95['C']).mean():5.1f}   {(s.C_jpeg50 - s.C_clean).median():+.2f}")
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "size_check.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
