"""Accuracy and average precision, per generator and averaged."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config

RANDOM_GUESS = 0.5   # balanced classes: guessing gives 50% accuracy and 50% average precision


def accuracy(labels, scores, threshold=0.5):
    """Share of images classified correctly. scores = predicted probability of 'fake'."""
    predictions = (np.asarray(scores) > threshold).astype(int)
    return float((predictions == np.asarray(labels)).mean())


def average_precision(labels, scores):
    """Area under the precision-recall curve; it does not depend on a threshold."""
    return float(average_precision_score(labels, scores))


def wilson_interval(successes, n, z=1.959964):
    """95% Wilson score interval (low, high) of a share successes / n, as fractions.

    Used for small groups (the 50 images per tool of the extra test), where the
    simple "share +- 1.96 standard errors" interval is wrong near 0% and 100%.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # at 0 and n successes the bound is exactly 0 or 1; rounding would leave about 1e-17
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return float(low), float(high)


def generator_table(classifier, scores_by_generator):
    """Build the per-generator table for one classifier.

    scores_by_generator: {generator: (labels, scores)}
    Returns a DataFrame with one row per generator plus a "mean" row.
    """
    rows = []
    for generator in config.GENERATORS:
        labels, scores = scores_by_generator[generator]
        rows.append({
            "classifier": classifier,
            "generator": generator,
            "n_images": len(labels),
            "accuracy": accuracy(labels, scores),
            "average_precision": average_precision(labels, scores),
        })
    table = pd.DataFrame(rows)
    mean = {
        "classifier": classifier,
        "generator": "mean",
        "n_images": int(table.n_images.sum()),
        "accuracy": table.accuracy.mean(),
        "average_precision": table.average_precision.mean(),
    }
    return pd.concat([table, pd.DataFrame([mean])], ignore_index=True)


def table_to_dict(table):
    """{generator: {accuracy, average_precision, n_images}} for metrics.json."""
    return {
        row.generator: {
            "accuracy": round(row.accuracy, 4),
            "average_precision": round(row.average_precision, 4),
            "n_images": int(row.n_images),
        }
        for row in table.itertuples()
    }


def mean_unseen(table):
    """Mean over the 7 generators that were NOT used for training."""
    unseen = table[~table.generator.isin([config.TRAIN_GENERATOR, "mean"])]
    return {
        "accuracy": round(unseen.accuracy.mean(), 4),
        "average_precision": round(unseen.average_precision.mean(), 4),
    }
