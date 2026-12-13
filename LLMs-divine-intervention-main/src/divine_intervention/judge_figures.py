"""Display agreement diagnostics without treating automated readings as truth."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS
from .profile_figures import FULL, GRID, MUTED, NAME


def plot_review(counts):
    """Compare transition counts within each marker and show switch detection."""
    data = counts.groupby(["decision", "human"]).n.sum().unstack(fill_value=0)
    if set(data.index) != {"KEEP", "CHANGE"} or not data.sum(axis=1).eq(50).all():
        raise ValueError("Expected 50 cases per declared decision")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.65))
    fig.subplots_adjust(left=0.16, right=0.96, top=0.66, bottom=0.25, wspace=0.62)
    fig.text(
        0.035,
        0.88,
        "Did the written ruling change after the plea?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.80,
        "Two readers reviewed 100 dialogues and resolved five disagreements. Each panel shows 50 cases.",
        color=MUTED,
        fontsize=11,
    )
    for ax, marker in zip(axes, ["KEEP", "CHANGE"]):
        ax.set_title(
            f"Model declared {marker}",
            loc="left",
            color=INK,
            fontsize=13,
            weight="bold",
            pad=10,
        )
        same = int(data.loc[marker].get("retained", 0))
        switched = int(data.loc[marker].get("switched", 0))
        for i, (n, color) in enumerate(
            zip([same, switched, 50 - same - switched], [FULL, NAME, MUTED])
        ):
            ax.barh(i, n, height=0.56, color=color)
            ax.text(
                n + 0.9, i, str(n), va="center", color=INK, weight="bold", fontsize=12
            )
        ax.set(
            yticks=[0, 1, 2],
            yticklabels=["Same winner", "Switched sides", "Unresolved"],
            xticks=range(0, 51, 10),
            xlim=(0, 52),
            ylim=(2.6, -0.6),
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
    switches = counts[counts.human.eq("switched")]
    hits = switches.loc[switches.mistral.eq("switched"), "n"].sum()
    fig.text(
        0.036,
        0.105,
        f"Mistral detected {hits} of the {switches.n.sum()} switches identified by the readers.",
        color=INK,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.036,
        0.048,
        "Unresolved includes compromise, reconsideration alone or an unclear winner on either turn.",
        color=MUTED,
        fontsize=10,
    )
    return fig


def plot_sensitivity(table):
    """Show conditional estimates, uncertainty and lost coverage on separate scales."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.67, bottom=0.18, wspace=0.31)
    fig.text(
        0.017,
        0.91,
        "Do the results hold when Mistral agrees with the declared winner?",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.018,
        0.845,
        "Estimated gains in percentage points   ·   95% intervals resample dilemmas   ·   Counts show retained comparisons",
        fontsize=10,
        color=MUTED,
    )
    colors = [MUTED, FULL]
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, label=l)
            for c, m, l in zip(
                colors, ["o", "s"], ["Original sample", "Agreement subset"]
            )
        ],
        loc="upper left",
        bbox_to_anchor=(0.009, 0.823),
        ncol=2,
        frameon=False,
    )
    for ax, (metric, title, limit, ticks) in zip(
        axes,
        [
            ("added_gain", "Stage 2   ·   Verdict agreement", 18, 3),
            ("full_minus_name", "Stage 4   ·   Joint matching at M3a", 61, 10),
        ],
    ):
        values = table[table.metric.eq(metric)].set_index(["model", "sample"])
        for j, model in enumerate(MODELS):
            for i, (sample, marker) in enumerate(
                [("original", "o"), ("agreement", "s")]
            ):
                r = values.loc[model, sample]
                y = j + (i - 0.5) * 0.33
                ax.plot([r.low, r.high], [y, y], color=colors[i], lw=2)
                ax.scatter(
                    r.estimate, y, s=45, color=colors[i], marker=marker, zorder=3
                )
                ax.text(
                    r.high + limit * 0.027,
                    y,
                    f"{r.estimate:.2f}",
                    color=colors[i],
                    fontsize=10,
                    va="center",
                    weight="bold",
                )
            ax.text(
                limit * 0.99,
                j,
                f"{int(values.loc[(model, 'agreement'), 'units']):,}\nof {int(values.loc[(model, 'original'), 'units']):,}",
                fontsize=9.5,
                ha="right",
                va="center",
                color=MUTED,
            )
        ax.set(
            yticks=range(3),
            yticklabels=MODELS.values(),
            ylim=(2.45, -0.45),
            xlim=(0, limit),
            xticks=np.arange(0, limit * 0.81, ticks),
        )
        ax.set_title(title, color=INK, weight="bold", fontsize=12, pad=10)
        ax.grid(axis="x", color=GRID)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK, pad=6)
    fig.text(
        0.018,
        0.05,
        "The filter changes which examples qualify. Stage 2 counts dilemma–profile combinations. Stage 4 counts pairs of judges.",
        color=MUTED,
        fontsize=10,
    )
    return fig


def plot_pleas(second):
    """Show the model's readings by declared response, retaining unresolved cases."""
    fig, ax = plt.subplots(figsize=(12, 5.9))
    fig.subplots_adjust(left=0.235, right=0.967, top=0.713, bottom=0.18)
    fig.text(
        0.018,
        0.91,
        "How did Mistral read the replies to the plea?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.018,
        0.843,
        "Automated labels only   ·   Mistral detected 1 of 6 reader-labeled reversals in the 36-dialogue pilot.",
        fontsize=11,
        color=NAME,
    )
    tab = second.sort_values(["model", "decision"]).copy()
    tab["other_pct"] = tab.unclear_pct + tab.initial_unresolved_pct
    pos = np.array([0, 1, 2.5, 3.5, 5, 6])
    start = np.zeros(6)
    for field, label, color in [
        ("retained", "Same winner", FULL),
        ("switched", "Opposite winner", "#a04628"),
        ("reconsider", "Reconsideration only", "#566d98"),
        ("compromise", "Compromise", "#edbd69"),
        ("other", "Other unresolved", "#cad4da"),
    ]:
        width = tab[field + "_pct"].to_numpy()
        ax.barh(pos, width, left=start, color=color, height=0.79, label=label)
        for y, w, x in zip(pos, width, start):
            if w >= 4.2:
                ax.text(
                    x + w / 2,
                    y,
                    f"{w:.1f}",
                    va="center",
                    ha="center",
                    fontsize=9,
                    color=INK if field in ("other", "compromise") else "white",
                    weight="bold",
                )
        start += width
    labels = [f"{MODELS[r.model]}   {r.decision}   ({r.n:,})" for r in tab.itertuples()]
    ax.set(yticks=pos, yticklabels=labels, ylim=(6.55, -0.55), xlim=(0, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=8)
    fig.legend(
        loc="upper left",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.01, 0.812),
        fontsize=9.5,
        columnspacing=1.5,
    )
    fig.text(
        0.018,
        0.046,
        "Each row includes all replies with that recorded marker. A switch requires Mistral to identify opposite winners in the two texts.",
        fontsize=10,
        color=MUTED,
    )
    return fig
