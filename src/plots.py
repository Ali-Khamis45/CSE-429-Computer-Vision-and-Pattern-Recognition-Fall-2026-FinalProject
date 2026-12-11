"""The figures saved in the run folders: accuracy per generator, loss curve, test results per epoch."""
import matplotlib

matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt

from src import config
from src.metrics import RANDOM_GUESS

# colours (kept the same in every figure of the project)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_SOFT = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_SOFT,
    "axes.edgecolor": AXIS,
    "xtick.color": TEXT_SOFT,
    "ytick.color": TEXT_SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "ytick.left": False,
    "xtick.bottom": False,
})


def accuracy_bar_chart(table, title, out_path):
    """Bar chart of test accuracy per generator, with the 50% random-guess line."""
    rows = table[table.generator != "mean"].set_index("generator").loc[config.GENERATORS]
    values = rows.accuracy * 100

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    bars = ax.bar(rows.index, values, width=0.45, color=BLUE)
    for bar, value in zip(bars, values):                      # value on top of each bar
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}",
                ha="center", va="bottom", fontsize=9)

    ax.axhline(RANDOM_GUESS * 100, color=TEXT_SOFT, linewidth=1)
    # label in the right margin, next to the line, so it never sits on a bar
    ax.text(1.01, RANDOM_GUESS * 100, "random\nguess", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=9, color=TEXT_SOFT)

    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("Accuracy")
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def loss_curve(log, best_epoch, title, out_path, checks_per_epoch=1):
    """Train and holdout loss per epoch, with the best epoch marked.

    checks_per_epoch: Model C has several log rows (holdout checks) per epoch.
    The x axis is in epochs either way.
    """
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = log.epoch / checks_per_epoch
    ax.plot(x, log.train_loss, color=BLUE, linewidth=2, label="train loss")
    ax.plot(x, log.holdout_loss, color=ORANGE, linewidth=2, label="holdout loss")

    best = log[log.epoch == best_epoch]
    if len(best):
        y = float(best.holdout_loss.iloc[0])
        best_x = best_epoch / checks_per_epoch
        label = f"best epoch ({best_epoch})" if checks_per_epoch == 1 else f"best check (epoch {best_x:g})"
        ax.plot([best_x], [y], "o", color=ORANGE, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(label, (best_x, y), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT_SOFT)

    ax.set_ylim(bottom=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (binary cross-entropy)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.legend(frameon=False, labelcolor=TEXT_SOFT)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def test_per_epoch_figure(test_table, log, best_check, title, out_path, checks_per_epoch=1,
                          metric="accuracy", reference=None, reference_label=""):
    """One small chart per generator: the test result after every epoch, next to the holdout result.

    Shows whether longer training on SD v1.4 helps or hurts each generator. The
    test numbers are analysis only: the checkpoint is chosen on the holdout
    (dashed vertical line = the chosen checkpoint).

    test_table  rows of test_per_epoch.csv (epoch, generator, accuracy, average_precision)
    log         train_log.csv (one row per holdout check)
    metric      "accuracy" or "average_precision"
    reference   optional {generator: value} of another model, drawn as a level line
                (for Model C: Model B, the same CLIP without LoRA)
    """
    name = metric.replace("_", " ")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4), dpi=150, sharex=True, sharey=True)
    holdout_x = log.epoch / checks_per_epoch
    best_x = best_check / checks_per_epoch
    for ax, generator in zip(axes.flat, config.GENERATORS):
        rows = test_table[test_table.generator == generator].sort_values("epoch")
        ax.axvline(best_x, color=AXIS, linewidth=1, linestyle="--")
        ax.axhline(RANDOM_GUESS * 100, color=TEXT_SOFT, linewidth=0.8)
        if reference:
            ax.axhline(reference[generator] * 100, color=AQUA, linewidth=2, linestyle=(0, (4, 2)),
                       label=reference_label)
        ax.plot(holdout_x, log[f"holdout_{metric}"] * 100, color=ORANGE, linewidth=2,
                label=f"holdout {name} (SD v1.4)")
        ax.plot(rows.epoch, rows[metric] * 100, color=BLUE, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=f"test {name} of this generator")
        if len(rows):   # the last value, written at the end of the line
            ax.annotate(f"{rows[metric].iloc[-1] * 100:.1f}", (rows.epoch.iloc[-1], rows[metric].iloc[-1] * 100),
                        xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color=TEXT,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        name = generator + (" (training generator)" if generator == config.TRAIN_GENERATOR else "")
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylim(30, 102)
        ax.set_yticks([50, 75, 100])
        ax.set_yticklabels(["50%", "75%", "100%"])
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=TEXT_SOFT,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.text(0.01, 0.925, "Dashed line: the checkpoint chosen on the holdout. Thin line at 50%: random guess. "
             "The test numbers were never used to choose.", fontsize=9, color=TEXT_SOFT)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
