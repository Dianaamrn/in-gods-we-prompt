"""Comparable views of classifier evidence and matched semantic distances."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS
from .profile_figures import FULL, GRID, MUTED, NAME, SCALE

EDITS = {
    "original": "All sentences",
    "no_opening": "No opening",
    "no_closing": "No closing",
    "no_intro": "No self-description",
    "body": "Middle only",
    "body_no_intro": "Middle, filtered",
}
MASK_NAMES = {"M3a": "Names and phrases masked", "M4": "Stricter vocabulary mask"}


def heading(fig, title, subtitle):
    fig.text(0.028, 0.954, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.029, 0.89, subtitle, fontsize=10.4, color=MUTED, va="top")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, pad=6, colors=INK, labelsize=9.5)


def legend(fig, entries):
    fig.legend(
        handles=[
            Line2D([], [], marker=m, linestyle="", color=c, label=s, markersize=7)
            for m, c, s in entries
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.018, 0.854),
        ncol=len(entries),
        fontsize=10,
    )


def recognition(table, level="M3a"):
    """Keep the text and pair tasks on distinct rows with a shared percent axis."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0))
    fig.subplots_adjust(
        left=0.18, right=0.96, top=0.744, bottom=0.15, wspace=0.25, hspace=0.38
    )
    heading(
        fig,
        "Which parts of a ruling reveal the persona?",
        f"{level}   /   {MASK_NAMES[level]}    ·    All comparisons hold the dilemma, order and declared winner fixed.",
    )
    legend(
        fig,
        [
            ("o", FULL, "Name + values"),
            ("|", NAME, "Equal-length random deletion from name + values"),
            ("D", MUTED, "Name only"),
        ],
    )
    data = table[table.level.eq(level)]
    for col, (model, label) in enumerate(MODELS.items()):
        data_model = data[data.model.eq(model)]
        full = (
            data_model[data_model.arm.eq("full")].set_index("variant").loc[list(EDITS)]
        )
        name = (
            data_model[data_model.arm.eq("name")].set_index("variant").loc[list(EDITS)]
        )
        for row, (metric, rand, count, unit) in enumerate(
            [
                ("accuracy12", "random12", "texts", "texts per condition"),
                ("pair_accuracy", "random_accuracy", "pairs", "pairs"),
            ]
        ):
            ax = axes[row, col]
            style(ax)
            ax.set(xlim=(0, 119), ylim=(5.6, -0.55), xticks=[0, 25, 50, 75, 100])
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.set_yticks(range(6), list(EDITS.values()) if not col else [""] * 6)
            ax.set_title(
                f"{label}   ·   {int(full[count].iloc[0]):,} {unit}",
                fontsize=10.4,
                weight="bold",
                color=INK,
                loc="left",
                pad=10,
            )
            for j, (f, b, r) in enumerate(
                zip(
                    100 * full[metric],
                    100 * name[metric],
                    100 * full[rand],
                    strict=True,
                )
            ):
                ax.plot([b, f], [j, j], color="#b4c9cf", lw=2, zorder=1)
                ax.scatter(b, j, marker="D", s=27, color=MUTED, zorder=3)
                ax.scatter(f, j, marker="o", s=50, color=FULL, zorder=3)
                if j:
                    ax.plot([r, r], [j - 0.23, j + 0.23], color=NAME, lw=2.2, zorder=4)
                ax.text(
                    118,
                    j,
                    f"{f:.1f}",
                    fontsize=9.3,
                    color=FULL,
                    weight="bold",
                    ha="right",
                    va="center",
                )
    for y, txt in ((0.777, "Identify 1 of 12"), (0.424, "Match 2 texts")):
        fig.text(0.026, y, txt, weight="bold", fontsize=11.5, color=INK)
    fig.text(
        0.028,
        0.069,
        "Filtered middle removes the first and last sentences and any detected self-description. Numbers show accuracy (%) with assigned values.",
        fontsize=9.6,
        color=INK,
    )
    fig.text(
        0.028,
        0.04,
        "Random controls average 30 deletions per text. A text can occur in several pairs. Chance is 8.3% for 12-way identification and 50% for matching.",
        fontsize=9.4,
        color=MUTED,
    )
    return fig


def semantic(table):
    """Report differences in cosine distance with dilemma-cluster intervals."""
    data = table[table["sample"].eq("matched")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6.6))
    fig.subplots_adjust(top=0.74, bottom=0.19, left=0.21, right=0.98, wspace=0.14)
    heading(
        fig,
        "How much farther apart are explanations with assigned values?",
        "Extra cosine distance between two full personas relative to each comparison. Positive values mean more dissimilar wording or content.",
    )
    colors = [FULL, NAME, "#455391"]
    legend(
        fig,
        [
            (
                marker,
                c,
                f"{label}  ·  {int(data.loc[data.model.eq(m), 'n'].iloc[0]):,} pairs",
            )
            for (m, label), c, marker in zip(
                MODELS.items(), colors, ["o", "s", "^"], strict=True
            )
        ],
    )
    for col, (metric, title) in enumerate(
        [
            ("full_minus_name", "Compared with names alone"),
            ("full_minus_repeat", "Compared with repeating the same persona"),
        ]
    ):
        ax = axes[col]
        style(ax)
        ax.axvline(0, color=INK, lw=1.1)
        ax.axhline(1.5, color=GRID, linewidth=1.25)
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=12, color=INK)
        groups = [(l, v) for l in MASK_NAMES for v in ("original", "body_no_intro")]
        ax.set_yticks(
            range(4),
            [f"{l}   /   {EDITS[v]}" for l, v in groups] if not col else [""] * 4,
        )
        limit = max(
            data.full_minus_name_high.max(), data.full_minus_repeat_high.max(), 0.02
        )
        left = min(
            -0.009,
            data.full_minus_name_low.min() - 0.004,
            data.full_minus_repeat_low.min() - 0.004,
        )
        ax.set(xlim=(left, limit * 1.22), ylim=(3.52, -0.52))
        for j, (level, variant) in enumerate(groups):
            group = data[data.level.eq(level) & data.variant.eq(variant)].set_index(
                "model"
            )
            for i, (m, c, marker) in enumerate(
                zip(MODELS, colors, ["o", "s", "^"], strict=True)
            ):
                r = group.loc[m]
                y = j + (i - 1) * 0.243
                ax.plot(
                    [r[metric + "_low"], r[metric + "_high"]], [y, y], lw=2, color=c
                )
                ax.scatter(r[metric], y, marker=marker, color=c, s=35, zorder=4)
                ax.text(
                    r[metric + "_high"] + 0.018 * limit,
                    y,
                    f"{r[metric]:+.3f}",
                    va="center",
                    fontsize=9,
                    color=c,
                )
    fig.text(
        0.029,
        0.096,
        "Bars show 95% intervals from 5,000 resamples of whole dilemmas. All six responses in each comparison declared the same winner.",
        color=INK,
        fontsize=9.6,
    )
    fig.text(
        0.029,
        0.055,
        "M3a removes names and distinctive phrases. M4 also removes listed priority words and stock wording. Filtered middle excludes openings, closings and detected self-descriptions.",
        color=MUTED,
        fontsize=9,
    )
    return fig


def profiles(table, level="M3a"):
    """Display recall for each true profile, in the same order across models."""
    part = table[table.level.eq(level)]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 7.2))
    fig.subplots_adjust(left=0.15, right=0.972, top=0.755, bottom=0.16, wspace=0.17)
    heading(
        fig,
        "Which personas remain recognizable in the middle of a ruling?",
        f"12-way identification by true profile, % correct    ·    {level}    ·    Darker cells indicate higher recall.",
    )
    for i, (model, title) in enumerate(MODELS.items()):
        ax = axes[i]
        wide = part[part.model.eq(model)].pivot(
            index="god", columns=["arm", "variant"], values="accuracy"
        )
        cols = [(a, v) for a in ("full", "name") for v in ("original", "body_no_intro")]
        values = 100 * wide[cols].to_numpy()
        ax.imshow(values, cmap=SCALE, vmin=0, vmax=100, aspect="auto")
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=31, fontsize=12)
        ax.set_xticks(range(4), ["All", "Middle", "All", "Middle"])
        for x, t in ((0.25, "Name + values"), (0.75, "Name only")):
            ax.text(
                x,
                1.025,
                t,
                ha="center",
                color=INK,
                weight="bold",
                fontsize=9.4,
                transform=ax.transAxes,
            )
        ax.set_yticks(range(len(wide)), wide.index if not i else [""] * len(wide))
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.spines[:].set_visible(False)
        ax.axvline(1.5, color="white", lw=3)
        for (r, c), v in np.ndenumerate(values):
            ax.text(
                c,
                r,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if v > 55 else INK,
                fontsize=9.5,
            )
    fig.text(
        0.029,
        0.055,
        "Middle retains only interior sentences after removing detected self-descriptions. Counts vary across profiles because eligibility depends on the winner.",
        color=MUTED,
        fontsize=9.3,
    )
    return fig
