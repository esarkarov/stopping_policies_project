import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.calibration import LABELS  # noqa: E402
from src.plots import GRID, INK, INK_SECONDARY, SURFACE  # noqa: E402

POINT_COLOR = "#2a78d6"
PANEL_TITLES = {"em": "Label: draft is an exact match", "all_gold": "Label: all gold passages retrieved"}


def plot_reliability(bins, title: str, path, min_n: int = 20) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), facecolor=SURFACE, sharey=True)
    for ax, label in zip(axes, LABELS):
        part = bins[(bins["label"] == label) & (bins["n"] >= min_n)]
        ax.set_facecolor(SURFACE)
        ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=1, label="perfect calibration")
        ax.plot(part["mean_p_yes"], part["observed_rate"], color=POINT_COLOR, linewidth=1.5, zorder=2)
        ax.plot(part["mean_p_yes"], part["observed_rate"], linestyle="none", marker="o", markersize=8, color=POINT_COLOR,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        for _, row in part.iterrows():
            ax.annotate(f"n={int(row['n'])}", (row["mean_p_yes"], row["observed_rate"]), textcoords="offset points",
                        xytext=(0, -15), ha="center", fontsize=7.5, color=INK_SECONDARY)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Mean P(yes) in the bin", color=INK_SECONDARY)
        ax.set_title(PANEL_TITLES[label], loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_SECONDARY)
    axes[0].set_ylabel("Observed share of steps with label = 1", color=INK_SECONDARY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, f"Ten equal-width bins; bins with fewer than {min_n} steps are not shown; n = steps in the bin", fontsize=7.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
