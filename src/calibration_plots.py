import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.calibration import LABELS  # noqa: E402
from src.plots import (  # noqa: E402
    DPI,
    INK,
    INK_SECONDARY,
    LABEL_SIZE,
    LEGEND_SIZE,
    NOTE_SIZE,
    PANEL_TITLE_SIZE,
    SURFACE,
    TITLE_SIZE,
    box_covers_data,
    place_legend,
    style_axes,
)

POINT_COLOR = "#2a78d6"
NOTE_OFFSETS = [(0, -13), (0, 13), (0, -21), (0, 21), (14, -13), (-14, 13), (22, -8), (-22, 8), (22, 8), (-22, -8), (0, -29), (0, 29), (0, -37), (0, 37)]
PANEL_TITLES = {"em": "Label: draft is an exact match", "all_gold": "Label: all gold passages retrieved"}


def plot_reliability(bins, title: str, path, min_n: int = 20) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), facecolor=SURFACE, sharey=True)
    all_notes = []
    for ax, label in zip(axes, LABELS):
        part = bins[(bins["label"] == label) & (bins["n"] >= min_n)]
        style_axes(ax)
        ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=1, label="perfect calibration")
        ax.plot(part["mean_p_yes"], part["observed_rate"], color=POINT_COLOR, linewidth=1.5, zorder=2)
        ax.plot(part["mean_p_yes"], part["observed_rate"], linestyle="none", marker="o", markersize=8, color=POINT_COLOR,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        notes = []
        for _, row in part.iterrows():
            notes.append(ax.annotate(f"n={int(row['n'])}", (row["mean_p_yes"], row["observed_rate"]),
                                     textcoords="offset points", xytext=(0, -13), ha="center", va="center",
                                     fontsize=NOTE_SIZE, color=INK_SECONDARY))
        all_notes.append(notes)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Mean P(yes) in the bin", color=INK_SECONDARY, fontsize=LABEL_SIZE)
        ax.set_title(PANEL_TITLES[label], loc="left", fontsize=PANEL_TITLE_SIZE, color=INK, fontweight="bold")
    axes[0].set_ylabel("Observed share of steps with label = 1", color=INK_SECONDARY, fontsize=LABEL_SIZE)
    fig.suptitle(title, x=0.01, ha="left", fontsize=TITLE_SIZE, color=INK, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    place_legend(fig, axes, handles, labels, ["upper left", "lower right"], (0, 0, 1, 0.95), 1,
                 frameon=False, fontsize=LEGEND_SIZE, labelcolor=INK_SECONDARY)
    fig.canvas.draw()
    for ax, notes in zip(axes, all_notes):
        placed = [ax.get_legend().get_window_extent()] if ax.get_legend() else []
        for note in notes:
            free = []
            for offset in NOTE_OFFSETS:
                note.xyann = offset
                box = note.get_window_extent()
                inside = ax.get_window_extent().contains(box.x0, box.y0) and ax.get_window_extent().contains(box.x1, box.y1)
                if inside and not any(box.overlaps(other.padded(4)) for other in placed):
                    free.append(offset)
                    if not box_covers_data(fig, ax, box.padded(2)):
                        break
            else:
                note.xyann = free[0] if free else NOTE_OFFSETS[0]
            placed.append(note.get_window_extent())
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
