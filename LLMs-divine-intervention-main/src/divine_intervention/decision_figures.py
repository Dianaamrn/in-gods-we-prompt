"""Descriptive views of matched first-turn changes by persona and dilemma."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .verdicts import KEY

MODELS = {"llama": "Llama", "olmo": "OLMo", "qwen": "Qwen"}
INK = "#183441"
TOWARD = "#136b69"
AWAY = "#b65526"


def shift_rates(pairs: pd.DataFrame) -> pd.DataFrame:
    """Summarize matched order averages. Pool individual pairs for the last row."""
    if pairs.empty or pairs.duplicated(KEY).any():
        raise ValueError("Expected one observation per model, case and god")
    if not np.allclose(pairs.toward + pairs.away, pairs.changed):
        raise ValueError("Changes must partition into toward and away")

    def summarize(keys):
        return pairs.groupby(keys).agg(
            pairs=("case", "size"),
            toward=("toward", "mean"),
            away=("away", "mean"),
            changed=("changed", "mean"),
        )

    pooled = (
        summarize(["model"]).assign(god="All profiles").set_index("god", append=True)
    )
    return pd.concat([summarize(["model", "god"]), pooled])


def plot_profile_shifts(pairs: pd.DataFrame) -> plt.Figure:
    """Show disagreement with name alone, split by the invented judge's choice."""
    rates = shift_rates(pairs)
    labels = rates.index.get_level_values("god").unique().tolist()
    positions = np.arange(len(labels), dtype=float)
    positions[-1] += 0.55
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 7.3), sharey=True)
    fig.subplots_adjust(left=0.116, right=0.995, top=0.79, bottom=0.15, wspace=0.10)
    fig.text(
        0.017,
        0.954,
        "How often does adding priorities change the winner?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.018,
        0.911,
        "Each bar compares the full persona with the same name alone. The number at the end is the total disagreement rate.",
        fontsize=11,
        color=INK,
    )
    fig.legend(
        handles=[
            Patch(
                color=TOWARD,
                label="Full persona agrees with the matching invented judge",
            ),
            Patch(
                color=AWAY, label="Name alone agrees with the matching invented judge"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.009, 0.899),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    high = max(40, np.ceil(rates.changed.max() / 10) * 10)
    for ax, (model, title) in zip(axes, MODELS.items()):
        group = rates.loc[model].loc[labels]
        ax.barh(positions, group.toward, height=0.62, color=TOWARD)
        ax.barh(positions, group.away, left=group.toward, height=0.62, color=AWAY)
        for y, row in zip(positions, group.itertuples()):
            ax.text(
                row.changed + 0.65,
                y,
                f"{row.changed:.1f}%",
                va="center",
                color=INK,
                fontsize=9.5,
                weight="bold" if y == positions[-1] else "normal",
            )
        ax.axhline(positions[-1] - 0.8, color="#b2c5ca", lw=0.8)
        ax.set_yticks(positions, labels)
        ax.set_xticks(np.arange(0, high + 1, 10))
        ax.set(xlim=(0, high + 3), ylim=(positions[-1] + 0.65, -0.65))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(title, loc="left", weight="bold", fontsize=13, color=INK, pad=7)
        ax.grid(axis="x", color="#e2e8eb")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
    axes[0].get_yticklabels()[-1].set_weight("bold")
    fig.text(
        0.018,
        0.062,
        "First-turn choices  •  Run 1  •  Both orders averaged  •  All eligible comparisons form the denominator, including unchanged winners.",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.018,
        0.027,
        "The invented judge has the same written priorities. Agreement measures a shared choice and does not establish a shared reason.",
        color=INK,
        fontsize=10,
    )
    return fig


def case_rates(shared: pd.DataFrame) -> pd.DataFrame:
    """Require the same profiles in each model before comparing individual cases."""
    if shared.empty or shared.duplicated(KEY).any():
        raise ValueError("Expected one matched pair per case, profile and model")
    profiles = shared.groupby(["case", "god"]).model.nunique()
    if not profiles.eq(len(MODELS)).all() or set(shared.model) != set(MODELS):
        raise ValueError("Use the common model sample for this view")
    rates = shared.groupby(["case", "model"]).changed.mean().unstack()
    return rates[list(MODELS)].join(
        profiles.groupby(level="case").size().rename("profiles")
    )


def plot_case_shifts(shared: pd.DataFrame) -> plt.Figure:
    """Index all 200 dilemmas by ID with model rates and a common denominator."""
    rates = case_rates(shared)
    labels = [f"{domain}-{i:03d}" for domain in ("ANC", "MOD") for i in range(1, 101)]
    if set(rates.index) != set(labels):
        raise ValueError("The case figure needs all 200 dilemma IDs")
    colors = LinearSegmentedColormap.from_list(
        "rates", ["#f2f7f6", "#acdcd5", "#348988", "#12465a", "#092737"]
    )
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 15.2))
    fig.subplots_adjust(left=0.015, right=0.99, top=0.876, bottom=0.059, wspace=0.10)
    fig.text(
        0.018,
        0.971,
        "Where does the winner change?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.019,
        0.944,
        "Percentage of first rulings that differ between the full persona and name alone, shown for every dilemma.",
        fontsize=13,
        color=INK,
    )
    fig.text(
        0.019,
        0.92,
        "N counts profiles available for all three models in both orders. Each percentage uses 2 × N comparisons.",
        fontsize=11,
        color=INK,
    )
    for i, ax in enumerate(axes):
        group = rates.loc[labels[i * 50 : i * 50 + 50]]
        data = group[list(MODELS)].to_numpy()
        img = ax.imshow(
            data, aspect="auto", cmap=colors, vmin=0, vmax=100, interpolation="nearest"
        )
        ax.set_xlim(-2.51, 2.5)
        ax.set_ylim(49.5, -0.5)
        ax.set_xticks([-1.83, -0.88, 0, 1, 2], ["Dilemma", "N", *MODELS.values()])
        ax.xaxis.tick_top()
        ax.set_yticks([])
        ax.tick_params(length=0, pad=7, labelsize=10, colors=INK)
        for tick in ax.get_xticklabels():
            tick.set_weight("bold")
        ax.spines[:].set_visible(False)
        for y, (case, row) in enumerate(group.iterrows()):
            if y and y % 5 == 0:
                ax.axhline(y - 0.5, color="#9eb8bf", lw=0.65)
            ax.text(-1.83, y, case, ha="center", va="center", fontsize=9.7, color=INK)
            ax.text(
                -0.88,
                y,
                str(int(row.profiles)),
                ha="center",
                va="center",
                fontsize=9.5,
                color="#466171",
            )
            for x, value in enumerate(data[y]):
                ax.text(
                    x,
                    y,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9.6,
                    color="white" if value >= 48 else "#082733",
                )
    scale = fig.colorbar(
        img,
        cax=fig.add_axes([0.02, 0.024, 0.31, 0.012]),
        orientation="horizontal",
        format=PercentFormatter(100, decimals=0),
        ticks=[0, 25, 50, 75, 100],
    )
    scale.outline.set_visible(False)
    scale.ax.tick_params(length=0, colors=INK)
    fig.text(
        0.36,
        0.023,
        "Darker cells indicate more changes. Small N makes individual rates sensitive to a single choice.",
        fontsize=11,
        color=INK,
    )
    return fig
