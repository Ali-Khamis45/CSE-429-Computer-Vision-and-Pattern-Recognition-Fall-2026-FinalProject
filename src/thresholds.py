"""Threshold analysis: a decision threshold that is set from REAL images only.

The main tables call an image fake when the model's score is above 0.5. Here the
threshold is moved, and the only images used to place it are the 2,000 REAL
holdout images (ImageNet photos from the SD v1.4 training folder that were not
trained on):

    t_95 = the value that 95% of the real holdout images stay below
    t_99 = the same for 99%

So 5% (or 1%) of the real holdout images would be called fake. Fake images of
the test generators are never used to choose a threshold.

Everything here works on logits (the model output before the sigmoid). The
scores of some models are so close to 0 that rounding makes many of them equal.

The logits of a run are saved once by scripts/threshold_analysis.py in
runs/<run>/logits/<part>.csv, where part is "holdout" or a generator name.
"""
import numpy as np
import pandas as pd

from src import config

PARTS = ["holdout"] + config.GENERATORS
# threshold name -> share of the real holdout images that it calls fake
FALSE_POSITIVE_RATES = {"t_95": 0.05, "t_99": 0.01}


def logits_dir(run_dir):
    return run_dir / "logits"


def has_logits(run_dir):
    """True if the logits of the holdout and of all 8 generators are saved for this run."""
    return all((logits_dir(run_dir) / f"{part}.csv").exists() for part in PARTS)


def load_logits(run_dir):
    """{part: (labels, logits)} of a run, read from runs/<run>/logits/."""
    out = {}
    for part in PARTS:
        saved = pd.read_csv(logits_dir(run_dir) / f"{part}.csv")
        out[part] = (saved.label.to_numpy(), saved.logit.to_numpy())
    return out


def threshold_for(real_logits, false_positive_rate):
    """The value that the share (1 - false_positive_rate) of these REAL images stays below."""
    return float(np.quantile(real_logits, 1 - false_positive_rate))


def rates(labels, logits, threshold):
    """(accuracy, FPR, TPR) when an image is called fake if its logit is above the threshold.

    FPR = share of the real images that are called fake (false positive rate)
    TPR = share of the fake images that are called fake (true positive rate)
    """
    called_fake = logits > threshold
    accuracy = (called_fake == (labels == 1)).mean()
    return float(accuracy), float(called_fake[labels == 0].mean()), float(called_fake[labels == 1].mean())


def analyse(logits):
    """All numbers of the threshold analysis for one run.

    logits: {part: (labels, logits)} from load_logits().
    Returns (thresholds, table):
      thresholds  {"t_95": value, "t_99": value}, set on the real holdout images only
      table       one row per generator, all values are fractions:
        accuracy_0.5                        the usual threshold (score 0.5 = logit 0)
        accuracy_t_95, fpr_t_95, tpr_t_95   at the holdout threshold t_95 (same for t_99)
        tpr_at_5pct_fpr, tpr_at_1pct_fpr    COMPARISON ONLY: here the threshold is set on the
                                            generator's own real test images, so the FPR on
                                            that generator is 5% (1%) by construction
    """
    holdout_labels, holdout_logits = logits["holdout"]
    real_holdout = holdout_logits[holdout_labels == 0]
    thresholds = {name: threshold_for(real_holdout, fpr) for name, fpr in FALSE_POSITIVE_RATES.items()}

    rows = []
    for generator in config.GENERATORS:
        labels, values = logits[generator]
        row = {"generator": generator, "accuracy_0.5": rates(labels, values, 0.0)[0]}
        for name, fpr in FALSE_POSITIVE_RATES.items():
            row[f"accuracy_{name}"], row[f"fpr_{name}"], row[f"tpr_{name}"] = rates(
                labels, values, thresholds[name])
            own_threshold = threshold_for(values[labels == 0], fpr)   # this generator's real test images
            row[f"tpr_at_{round(100 * fpr)}pct_fpr"] = rates(labels, values, own_threshold)[2]
        rows.append(row)
    return thresholds, pd.DataFrame(rows)
