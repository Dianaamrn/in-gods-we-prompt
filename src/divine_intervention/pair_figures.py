"""Stage 4B comparisons of joint assignment and two separate choices."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS
from .masking import LEVELS
from .profile_figures import FULL, GRID, MUTED, NAME, SCALE


def _header(fig, title, note):
    fig.text(0.017, 0.965, title, color=INK, fontsize=17, weight="bold", va="top")
    fig.text(0.018, 0.902, note, color=MUTED, fontsize=10.5, va="top")


def _style(ax, ticks):
    ax.set(yticks=ticks, xticks=range(5), xticklabels=LEVELS, xlim=(-0.48, 4.48))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.axvspan(1.68, 2.32, color="#edf3f4", zorder=-1)
    ax.spines[:].set_visible(False)
    ax.get_xticklabels()[2].set_weight("bold")


def _series(ax, data, color, marker, offset, labels=True):
    points = data.set_index("level").loc[list(LEVELS)]
    y = 100 * points.estimate.to_numpy()
    errors = [y - 100 * points.low.to_numpy(), 100 * points.high.to_numpy() - y]
    x = np.arange(len(y))
    ax.errorbar(
        x,
        y,
        yerr=errors,
        color=color,
        marker=marker,
        lw=2,
        ms=5,
        capsize=3,
        elinewidth=1.5,
    )
    if labels:
        for i, v in enumerate(y):
            ax.text(
                i,
                v + offset,
                f"{v:.1f}",
                fontsize=9.5,
                weight="bold",
                color=color,
                ha="center",
                va="center",
            )


def _legend(fig, first, second, chance=True):
    items = [
        Line2D([], [], color=c, marker=m, lw=2, label=s)
        for c, m, s in [(FULL, "o", first), (NAME, "s", second)]
    ]
    if chance:
        items.append(
            Line2D([], [], ls="--", color=MUTED, label="Random joint assignment (50%)")
        )
    fig.legend(
        handles=items,
        frameon=False,
        ncol=len(items),
        loc="upper left",
        bbox_to_anchor=(0.009, 0.862),
        fontsize=10,
    )


def plot_matched(estimates):
    """Compare prompts on exactly the same four-response matches."""
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4), sharey="row")
    fig.subplots_adjust(
        left=0.077, right=0.986, wspace=0.10, top=0.75, bottom=0.115, hspace=0.41
    )
    _header(
        fig,
        "Can we match the explanations when all four rulings agree?",
        "Each pair has the same dilemma, order and declared winner in both conditions. Whiskers show 95% intervals by dilemma.",
    )
    _legend(fig, "Name + values", "Name alone")
    for j, (model, title) in enumerate(MODELS.items()):
        group = estimates[(estimates.rule == "strict") & (estimates.model == model)]
        axes[0, j].set_title(
            f"{title}   ·   {group.units.iloc[0]:,} pairs",
            fontsize=12,
            color=INK,
            weight="bold",
            pad=10,
        )
        for i, metric in enumerate(["credit", "both"]):
            ax = axes[i, j]
            _style(ax, [50, 60, 70, 80, 90, 100] if not i else [0, 20, 40, 60, 80, 100])
            ax.set_ylim((43, 108) if not i else (-2, 109))
            if not i:
                ax.axhline(50, color=MUTED, lw=1, ls="--")
            for arm, color, marker, sign in [
                ("full", FULL, "o", 1),
                ("name", NAME, "s", -1),
            ]:
                data = group[group.metric.eq(arm + "_" + metric)]
                _series(ax, data, color, marker, sign * (4.4 if not i else 7))
    axes[0, 0].set_ylabel(
        "Joint match", weight="bold", color=INK, fontsize=11, labelpad=9
    )
    axes[1, 0].set_ylabel(
        "Both correct separately", weight="bold", color=INK, fontsize=11, labelpad=9
    )
    fig.text(
        0.018,
        0.05,
        "Top   Compare two possible assignments.       Bottom   Each text must separately score higher for its own profile than its partner’s.",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.018,
        0.016,
        "Cumulative removal     M1  Verdict markers      M2  Names and titles      M3a  Card phrases      M3b  Priority words      M4  Stock language",
        color=MUTED,
        fontsize=10,
    )
    return fig


def plot_agreement(estimates):
    """Separate descriptive samples with different declared winners and show uncertainty."""
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.8), sharey="row")
    fig.subplots_adjust(
        left=0.075, right=0.985, wspace=0.10, top=0.75, bottom=0.115, hspace=0.38
    )
    _header(
        fig,
        "Are full personas easier to distinguish when winners differ?",
        "Full personas only  ·  The two groups contain different pairs and dilemmas. Both rows use expanded vertical scales.",
    )
    _legend(fig, "Same winner", "Different winners", chance=False)
    for j, (model, title) in enumerate(MODELS.items()):
        group = estimates[estimates.model.eq(model)]
        axes[0, j].set_title(title, fontsize=12, weight="bold", color=INK, pad=10)
        for i, metric in enumerate(["full_credit", "full_both"]):
            ax = axes[i, j]
            _style(ax, [94, 96, 98, 100] if not i else [70, 80, 90, 100])
            ax.set_ylim((92, 100.6) if not i else (68, 102))
            for rule, color, marker in [
                ("full_same", FULL, "o"),
                ("full_different", NAME, "s"),
            ]:
                data = group[group.metric.eq(metric) & group.rule.eq(rule)]
                _series(ax, data, color, marker, 0, labels=False)
    axes[0, 0].set_ylabel(
        "Joint match", weight="bold", color=INK, fontsize=11, labelpad=9
    )
    axes[1, 0].set_ylabel(
        "Both correct separately", weight="bold", color=INK, fontsize=11, labelpad=9
    )
    fig.text(
        0.018,
        0.028,
        "Whiskers show 95% intervals resampling dilemmas. The shaded column marks M3a, the primary phrase control.",
        color=MUTED,
        fontsize=10,
    )
    return fig


def plot_pair_map(details, level):
    """Use one triangle per metric to show all 66 persona pairs per model."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.093, right=0.991, wspace=0.075, top=0.75, bottom=0.21)
    _header(
        fig,
        f"How distinctive is each pair of judges at {level}?",
        "Full personas with the same declared winner  ·  Upper right of diagonal = joint match  ·  Lower left = both correct separately",
    )
    for ax, (model, title) in zip(axes, MODELS.items()):
        part = details[
            details.rule.eq("full_same")
            & details.level.eq(level)
            & details.model.eq(model)
        ]
        names = sorted(set(part.left) | set(part.right))
        values = np.full((len(names), len(names)), np.nan)
        for row in part.itertuples():
            i, j = names.index(row.left), names.index(row.right)
            values[i, j] = 100 * row.joint_rate
            values[j, i] = 100 * row.both_rate
        img = ax.imshow(values, cmap=SCALE, vmin=50, vmax=100, aspect="auto")
        ax.set_yticks(range(len(names)), names)
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right")
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=9)
        ax.set_title(title, pad=10, weight="bold", color=INK)
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(values):
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 78 else INK,
                )
    bar = fig.colorbar(
        img,
        cax=fig.add_axes([0.09, 0.055, 0.22, 0.016]),
        orientation="horizontal",
        ticks=[50, 60, 70, 80, 90, 100],
        format=PercentFormatter(100, decimals=0),
    )
    bar.ax.tick_params(length=0, labelsize=9, colors=MUTED)
    bar.outline.set_visible(False)
    fig.text(
        0.35,
        0.047,
        "Rounded percentages. Compare mirror cells for the same pair. A rounded 100 can include errors.",
        fontsize=10,
        color=MUTED,
    )
    return fig
