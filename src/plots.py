import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path  # noqa: E402

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
FIXED_COLOR = "#8a8984"

DPI = 300
TITLE_SIZE = 8.5
LABEL_SIZE = 7.5
TICK_SIZE = 7
LEGEND_SIZE = 7
NOTE_SIZE = 6.5
MARKER_SCALE = 0.55

ADAPTIVE_STYLE = {
    "P1": {"color": "#2a78d6", "marker": "s", "label": "P1 self-decided"},
    "P2": {"color": "#eb6834", "marker": "^", "label": "P2 answer stability"},
    "P3": {"color": "#1baf7a", "marker": "D", "label": "P3 sub-question coverage"},
}
ADAPTIVE_SIZES = {"P1": 9, "P2": 10.5, "P3": 12}
FIXED = [f"P0_k{k}" for k in range(1, 6)]
METRIC_NAMES = {"f1": "F1", "em": "Exact match"}
COST_LABELS = {"searches": "Average number of searches", "tokens": "Average tokens per question"}


def legend_covers_data(fig, ax, legend) -> bool:
    box = legend.get_window_extent().padded(2)
    return box_covers_data(fig, ax, box) or any(text.get_window_extent().overlaps(box) for text in ax.texts)


def box_covers_data(fig, ax, box) -> bool:
    for line in ax.lines:
        xy = line.get_transform().transform(line.get_xydata())
        if line.get_linestyle() not in ("None", "none", "", " ") and len(xy) > 1:
            if Path(xy).intersects_bbox(box, filled=False):
                return True
        if line.get_marker() not in ("None", "none", "", " ", None):
            r = line.get_markersize() * fig.dpi / 72 / 2
            if any(box.x0 - r <= x <= box.x1 + r and box.y0 - r <= y <= box.y1 + r for x, y in xy):
                return True
    for collection in ax.collections:
        for path in collection.get_paths():
            if path.transformed(collection.get_transform()).intersects_bbox(box):
                return True
    return False


def place_legend(fig, axes, handles, labels, locations, rect, ncol_below, **style) -> None:
    for loc in locations:
        legends = [ax.legend(handles, labels, loc=loc, **style) for ax in axes]
        fig.tight_layout(rect=rect, pad=0.5)
        fig.canvas.draw()
        if not any(legend_covers_data(fig, ax, legend) for ax, legend in zip(axes, legends)):
            return
        for legend in legends:
            legend.remove()
    legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=ncol_below, **style)
    fig.canvas.draw()
    height = legend.get_window_extent().height / fig.bbox.height
    fig.tight_layout(rect=(rect[0], rect[1] + height, rect[2], rect[3]), pad=0.5)


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=TICK_SIZE, length=2.5, width=0.6)


def plot_quality_vs_cost(
    summary, metric: str, title: str, path, cost: str = "searches", styles=ADAPTIVE_STYLE, sizes=ADAPTIVE_SIZES
) -> None:
    rows = summary.set_index("policy")
    fig, ax = plt.subplots(figsize=(3.4, 2.6), facecolor=SURFACE)
    style_axes(ax)

    xs = [rows.loc[p, cost] for p in FIXED]
    ys = [rows.loc[p, metric] for p in FIXED]
    lo = [rows.loc[p, f"{metric}_lo"] for p in FIXED]
    hi = [rows.loc[p, f"{metric}_hi"] for p in FIXED]
    ax.fill_between(xs, lo, hi, color=FIXED_COLOR, alpha=0.15, linewidth=0)
    ax.plot(xs, ys, color=FIXED_COLOR, linewidth=1.2, marker="o", markersize=8 * MARKER_SCALE,
            markeredgecolor=SURFACE, markeredgewidth=0.8, label="P0 fixed budget (k = 1 to 5)", zorder=3)

    present = [p for p in styles if p in rows.index]
    for policy in sorted(present, key=lambda p: -sizes[p]):
        style, r = styles[policy], rows.loc[policy]
        ax.plot(r[cost], r[metric], linestyle="none", marker=style["marker"], markersize=sizes[policy] * MARKER_SCALE,
                color=style["color"], markeredgecolor=SURFACE, markeredgewidth=0.8,
                label=style["label"], zorder=4 + (12 - sizes[policy]) / 10)

    if "Oracle" in rows.index:
        r = rows.loc["Oracle"]
        ax.plot(r[cost], r[metric], linestyle="none", marker="*", markersize=13 * MARKER_SCALE, color=INK,
                markeredgecolor=SURFACE, markeredgewidth=0.6, label="Oracle (reference only)", zorder=4)
        ax.annotate("Oracle", (r[cost], r[metric]), textcoords="offset points", xytext=(5, -2),
                    fontsize=LEGEND_SIZE, color=INK)

    ax.set_xlabel(COST_LABELS[cost], color=INK_SECONDARY, fontsize=LABEL_SIZE)
    ax.set_ylabel(METRIC_NAMES[metric], color=INK_SECONDARY, fontsize=LABEL_SIZE)
    ax.set_title(title, loc="left", fontsize=TITLE_SIZE, color=INK, fontweight="bold")
    if cost == "searches":
        ax.set_xlim(0.7, 5.3)
    else:
        xmax = max(rows[cost].max(), max(xs))
        ax.set_xlim(-0.04 * xmax, xmax * 1.2)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: (labels[i][:2] == "Or", labels[i]))
    place_legend(fig, [ax], [handles[i] for i in order], [labels[i] for i in order], ["lower right"], (0, 0, 1, 1), 2,
                 frameon=False, fontsize=LEGEND_SIZE, labelcolor=INK_SECONDARY, handletextpad=0.4,
                 borderaxespad=0.3, labelspacing=0.3, columnspacing=1.0)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


STEP_RAMP = ["#dbe8f9", "#a9c8ee", "#6fa2e0", "#2a78d6", "#0f4a93"]
STEP_TEXT = [INK, INK, INK, "#ffffff", "#ffffff"]


def plot_stop_steps(counts, title: str, path) -> None:
    rows = counts.set_index("policy")
    labels = {"P1": "P1 self-decided", "P2": "P2 answer stability", "P3": "P3 sub-question coverage", "Oracle": "Oracle"}
    policies = [p for p in labels if p in rows.index]
    fig, ax = plt.subplots(figsize=(3.4, 2.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for row_i, policy in enumerate(policies):
        values = rows.loc[policy].astype(float)
        shares = values / values.sum()
        left = 0.0
        for i, share in enumerate(shares):
            ax.barh(row_i, share, left=left, color=STEP_RAMP[i], edgecolor=SURFACE, linewidth=0.8, height=0.62)
            if share >= 0.07:
                ax.text(left + share / 2, row_i, f"{share:.0%}", ha="center", va="center", fontsize=6,
                        color=STEP_TEXT[i])
            left += share
    ax.set_yticks(range(len(policies)))
    ax.set_yticklabels([labels[p] for p in policies], color=INK, fontsize=TICK_SIZE)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=INK_SECONDARY, fontsize=TICK_SIZE)
    ax.set_xlabel("Share of questions by the search at which the policy stops", loc="right", color=INK_SECONDARY,
                  fontsize=LABEL_SIZE)
    ax.set_title(title, loc="left", fontsize=TITLE_SIZE, color=INK, fontweight="bold")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STEP_RAMP[i]) for i in range(5)]
    legend = fig.legend(handles, [f"search {i}" for i in range(1, 6)], loc="lower center", bbox_to_anchor=(0.5, 0),
                        ncol=5, frameon=False, fontsize=LEGEND_SIZE, labelcolor=INK_SECONDARY, handlelength=1.0,
                        handletextpad=0.4, columnspacing=0.9)
    fig.canvas.draw()
    fig.tight_layout(rect=(0, legend.get_window_extent().height / fig.bbox.height, 1, 1), pad=0.5)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
