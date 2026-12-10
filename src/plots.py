"""The two figures saved in every run folder."""
import matplotlib

matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt

from src import config
from src.metrics import RANDOM_GUESS

# colours (kept the same in every figure of the project)
BLUE, ORANGE = "#257de0", "#f47230"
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


def loss_curve(log, best_epoch, title, out_path):
    """Train and holdout loss per epoch, with the best epoch marked."""
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.plot(log.epoch, log.train_loss, color=BLUE, linewidth=2, label="train loss")
    ax.plot(log.epoch, log.holdout_loss, color=ORANGE, linewidth=2, label="holdout loss")

    best = log[log.epoch == best_epoch]
    if len(best):
        y = float(best.holdout_loss.iloc[0])
        ax.plot([best_epoch], [y], "o", color=ORANGE, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"best epoch ({best_epoch})", (best_epoch, y), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT_SOFT)

    ax.set_ylim(bottom=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (binary cross-entropy)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.legend(frameon=False, labelcolor=TEXT_SOFT)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
