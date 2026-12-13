"""Display raw matched rates alongside uncertainty in paired differences."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS

TEAL = "#006c68"
RUST = "#a74922"
GRAY = "#435d71"


def _frame(ax, title, labels):
    ax.set_title(title, fontsize=12, color=INK, loc="left", weight="bold", pad=11)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color="#e1e9ed")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=INK, labelsize=10)


def _rates(ax, table, keys, limits, ticks, color):
    for offset, metric, shade, shape in zip(
        [-0.155, 0.155], keys, [GRAY, color], ["s", "o"]
    ):
        values = table.xs(metric, level="metric").loc[list(MODELS), "estimate"]
        y = np.arange(len(values)) + offset
        ax.scatter(values, y, c=shade, marker=shape, s=54, zorder=3)
        for pos, value in zip(y, values):
            ax.annotate(
                f"{value:.2f}%",
                (value, pos),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=shade,
                fontsize=10,
                weight="bold",
            )
    ax.set(xlim=limits, xticks=ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def _differences(ax, table, key, limits, ticks, color):
    entries = table.xs(key, level="metric").loc[list(MODELS)]
    ax.axvline(0, color="#708794", lw=1.2)
    ax.errorbar(
        entries.estimate,
        range(len(entries)),
        fmt="o",
        ms=6,
        color=color,
        xerr=[entries.estimate - entries.low, entries.high - entries.estimate],
        lw=2,
        capsize=4,
    )
    for i, r in enumerate(entries.itertuples()):
        ax.annotate(
            f"{r.estimate:+.2f}",
            (r.high, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=10,
            weight="bold",
        )
    ax.set(xlim=limits, xticks=ticks)


def _header(fig, title, legend, y):
    fig.text(0.017, 0.954, title, va="top", fontsize=17, color=INK, weight="bold")
    handles = [
        Line2D([], [], color=c, marker=m, linestyle="", label=t, markersize=7)
        for c, m, t in legend
    ]
    fig.legend(
        handles=handles,
        ncol=len(legend),
        loc="upper left",
        bbox_to_anchor=(0.009, y),
        frameon=False,
        handletextpad=0.3,
        fontsize=10,
    )
    fig.text(
        0.017,
        0.027,
        "First-turn choices  ·  Same cases in each comparison  ·  Lines show 95% paired bootstrap intervals over dilemmas",
        fontsize=10,
        color=GRAY,
    )


def plot_repeat_benchmark(table: pd.DataFrame) -> plt.Figure:
    """Compare run 1 to run 2 and to the judge with a different name."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig.subplots_adjust(left=0.085, right=0.985, wspace=0.25, top=0.685, bottom=0.17)
    _header(
        fig,
        "How closely does a different name reproduce the same decisions?",
        [
            (GRAY, "s", "Repeat the full persona"),
            (TEAL, "o", "Invented name with the same priorities"),
        ],
        0.865,
    )
    _frame(axes[0], "Agreement with the first full run", list(MODELS.values()))
    _rates(
        axes[0], table, ["repeat", "invented"], (78, 89), [78, 80, 82, 84, 86, 88], TEAL
    )
    _frame(axes[1], "Repeat minus invented (percentage points)", list(MODELS.values()))
    _differences(axes[1], table, "repeat_gap", (-1.65, 3.35), [-1, 0, 1, 2, 3], TEAL)
    return fig


def plot_direction_benchmark(table: pd.DataFrame) -> plt.Figure:
    """Show direct changes toward and away from the matching invented choice."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7))
    fig.subplots_adjust(
        left=0.085, right=0.985, wspace=0.25, hspace=0.57, top=0.766, bottom=0.104
    )
    _header(
        fig,
        "Extra changes go mainly toward the matching judge’s choice",
        [
            (GRAY, "s", "Repeat the full persona"),
            (TEAL, "o", "Add priorities · toward"),
            (RUST, "o", "Add priorities · away"),
        ],
        0.888,
    )
    fig.text(
        0.017,
        0.902,
        "The matching judge has an invented name and the same priorities. Rates include comparisons with no change.",
        fontsize=10.5,
        color=INK,
    )
    for i, (direction, color) in enumerate([("toward", TEAL), ("away", RUST)]):
        _frame(
            axes[i, 0],
            direction.title() + " the matching choice",
            list(MODELS.values()),
        )
        _rates(
            axes[i, 0],
            table,
            ["repeat_" + direction, direction],
            (0, 23),
            [0, 5, 10, 15, 20],
            color,
        )
        _frame(
            axes[i, 1], "Adding priorities minus repeat (points)", list(MODELS.values())
        )
        _differences(
            axes[i, 1],
            table,
            "extra_" + direction,
            (-2, 15),
            [-2, 0, 2, 4, 6, 8, 10, 12, 14],
            color,
        )
    return fig
