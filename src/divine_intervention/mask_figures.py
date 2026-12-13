"""Stage 3A diagnostics for the amount of language removed by each mask."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS
from .masking import LEVELS


def plot_mask_loss(summary: pd.DataFrame) -> plt.Figure:
    """Break total token loss down into the four additional masking operations."""
    colors = ["#17435e", "#d39537", "#348e8d", "#9f512f"]
    captions = [
        "M2  Identities",
        "M3a  Phrases",
        "M3b  Priority words",
        "M4  Stock language",
    ]
    levels = summary.removed_pct.unstack().loc[list(MODELS), list(LEVELS)]
    added = levels.diff(axis=1).iloc[:, 1:]
    fig, ax = plt.subplots(figsize=(11.4, 4.2))
    fig.subplots_adjust(left=0.085, right=0.974, bottom=0.245, top=0.715)
    fig.text(
        0.017,
        0.908,
        "How much of each explanation do the masks remove?",
        color=INK,
        weight="bold",
        fontsize=17,
    )
    y = np.arange(len(levels))
    for k, color in enumerate(colors):
        widths = added.iloc[:, k]
        bars = ax.barh(
            y,
            widths,
            left=levels.iloc[:, k],
            color=color,
            height=0.57,
            label=captions[k],
        )
        for bar, width in zip(bars, widths):
            if width > 0.8:
                ax.text(
                    bar.get_x() + width / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{width:.2f}",
                    va="center",
                    ha="center",
                    fontsize=10,
                    color="white",
                    weight="bold",
                )
    for pos, (total, phrase) in enumerate(zip(levels.M4, added.M3a)):
        ax.text(
            total + 0.14,
            pos,
            f"{total:.2f}%",
            va="center",
            fontsize=11,
            color=INK,
            weight="bold",
        )
        ax.annotate(
            f"{phrase:.2f}",
            (levels.M2.iloc[pos] + phrase / 2, pos - 0.31),
            xytext=(0, 2),
            textcoords="offset points",
            va="bottom",
            ha="center",
            color="#8c510b",
            fontsize=9,
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=4,
        frameon=False,
        borderaxespad=0,
        fontsize=10,
    )
    ax.set(
        yticks=y,
        yticklabels=MODELS.values(),
        ylim=(len(y) - 0.45, -0.66),
        xlim=(0, levels.M4.max() * 1.14),
        xticks=np.arange(0, levels.M4.max() + 0.1, 2),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.grid(axis="x", color="#e1e9ed")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.text(
        0.017,
        0.048,
        "Share of M1 words removed  ·  24,800 first replies per model  ·  Each segment counts newly removed words only",
        color=INK,
        fontsize=10,
    )
    return fig


def plot_profile_loss(rows: pd.DataFrame) -> plt.Figure:
    """Compare prompts at a common seed, across a fixed scale and order."""
    sample = rows.loc[rows.seed.eq(1) & rows.level.eq("M4") & rows.god.notna()]
    totals = sample.groupby(["family", "god", "model"])[["original", "words"]].sum()
    rates = (100 * (1 - totals.words / totals.original)).unstack()
    groups = [
        ("invented_name_same_values", "Invented name + priorities"),
        ("god_full", "Olympian + priorities"),
        ("god_name_only", "Olympian name alone"),
    ]
    palette = LinearSegmentedColormap.from_list(
        "loss", ["#f0f5f3", "#b2ded3", "#438988", "#103f50"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 6.6), sharey=True)
    fig.subplots_adjust(left=0.118, right=0.98, top=0.785, bottom=0.13, wspace=0.10)
    fig.text(
        0.016,
        0.934,
        "Which profiles lose the most words?",
        fontsize=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.017,
        0.883,
        "Darker cells mean a larger share removed by M4. All panels use the same scale.",
        fontsize=11,
        color=INK,
    )
    for ax, (family, title) in zip(axes, groups):
        values = rates.xs(family, level="family")[list(MODELS)]
        image = ax.imshow(values, aspect="auto", cmap=palette, vmin=0, vmax=20)
        ax.set_xticks(range(len(MODELS)), MODELS.values())
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(values)), values.index)
        ax.set_title(title, pad=13, fontsize=11, color=INK, weight="bold")
        ax.tick_params(length=0, colors=INK, pad=7)
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(values.to_numpy()):
            ax.text(
                j,
                i,
                f"{v:.1f}%",
                va="center",
                ha="center",
                color="white" if v >= 12.5 else "#102f35",
            )
    cb = fig.colorbar(
        image,
        cax=fig.add_axes([0.12, 0.069, 0.25, 0.016]),
        orientation="horizontal",
        ticks=[0, 5, 10, 15, 20],
        format=PercentFormatter(100, decimals=0),
    )
    cb.ax.tick_params(length=0, labelsize=9, colors=INK)
    cb.outline.set_visible(False)
    fig.text(
        0.4,
        0.062,
        "Run 1  ·  400 answers per cell  ·  Both orders, all 200 dilemmas",
        fontsize=10,
        color=INK,
    )
    return fig
