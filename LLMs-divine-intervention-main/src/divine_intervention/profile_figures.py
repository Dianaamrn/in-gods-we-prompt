"""Comparable figures for the five cross-identity classification conditions."""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .decision_figures import INK, MODELS
from .masking import LEVELS

FULL = "#096c72"
NAME = "#b34c20"
MUTED = "#496275"
GRID = "#dce6e8"
SCALE = LinearSegmentedColormap.from_list(
    "accuracy", ["#f2f6f7", "#afdad4", "#50a3a2", "#146878", "#0e354e"]
)


def _heading(fig, title, subtitle):
    fig.text(0.017, 0.954, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.018, 0.878, subtitle, fontsize=10.5, color=MUTED, va="top")


def plot_accuracy(scores):
    """Show the two speech conditions with test-dilemma uncertainty and length controls."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 6), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, wspace=0.10, top=0.67, bottom=0.245)
    _heading(
        fig,
        "Can the classifier identify the profile on a new dilemma?",
        "Trained on invented names  ·  4,728 held-out answers per condition and model  ·  Whiskers show 95% intervals",
    )
    handles = [
        Line2D([], [], marker=m, color=c, lw=2, label=s)
        for m, c, s in [("o", FULL, "Name + values"), ("s", NAME, "Name alone")]
    ]
    handles.append(Line2D([], [], ls="--", color=MUTED, label="Chance (8.3%)"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.009, 0.832),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    x = np.arange(len(LEVELS))
    for ax, (model, title) in zip(axes, MODELS.items()):
        group = scores[scores.model.eq(model)]
        ax.set_title(title, fontsize=13, weight="bold", color=INK, pad=10)
        ax.axhline(100 / 12, ls=(0, (4, 3)), lw=1, color=MUTED)
        ax.axvspan(1.70, 2.30, color="#edf3f4", zorder=-1)
        for role, marker, color, row in [
            ("test_full", "o", FULL, 0),
            ("test_name", "s", NAME, 1),
        ]:
            data = group[group.role.eq(role)].set_index(["method", "level"])
            selected = data.loc["text"].loc[list(LEVELS)]
            y = 100 * selected.accuracy.to_numpy()
            errors = [
                y - 100 * selected.low.to_numpy(),
                100 * selected.high.to_numpy() - y,
            ]
            ax.errorbar(
                x,
                y,
                yerr=errors,
                color=color,
                marker=marker,
                lw=2,
                ms=6,
                capsize=3,
                elinewidth=1.5,
            )
            control = data.loc["length"].loc[list(LEVELS)]
            for j, v in enumerate(y):
                ax.text(
                    j,
                    v + 4,
                    f"{v:.1f}",
                    fontsize=9,
                    color=color,
                    weight="bold",
                    ha="center",
                )
                ax.text(
                    j,
                    -0.245 - 0.083 * row,
                    f"{100 * control.accuracy.iloc[j]:.1f}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    color=color,
                    fontsize=9,
                )
        ax.set(
            ylim=(0, 103),
            xlim=(-0.48, 4.48),
            xticks=x,
            xticklabels=LEVELS,
            yticks=np.arange(0, 101, 20),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.spines[:].set_visible(False)
        ax.get_xticklabels()[2].set_weight("bold")
    fig.text(
        0.018,
        0.159,
        "Length-only accuracy (%) for each condition",
        fontsize=9.5,
        weight="bold",
        color=MUTED,
    )
    fig.text(
        0.018,
        0.024,
        "Cumulative removal     M1  Verdict markers      M2  Names and titles      M3a  Card phrases      M3b  Priority words      M4  Stock language",
        fontsize=10,
        color=INK,
    )
    return fig


def plot_profiles(recall):
    """Measure each profile on the same 394 responses per model and condition."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 7), sharey=True)
    fig.subplots_adjust(left=0.112, right=0.98, wspace=0.095, top=0.765, bottom=0.11)
    _heading(
        fig,
        "Which profiles are easiest to recognize?",
        "Percentage correctly identified out of 394 answers per cell  ·  197 dilemmas, both orders  ·  Darker means higher recall",
    )
    panels = [
        ("test_name", "M3a", "Name alone  ·  M3a"),
        ("test_full", "M3a", "Name + values  ·  M3a"),
        ("test_full", "M4", "Name + values  ·  M4"),
    ]
    for ax, (role, level, title) in zip(axes, panels):
        part = recall[recall.role.eq(role) & recall.level.eq(level)]
        table = part.pivot(index="god", columns="model", values="recall")[list(MODELS)]
        values = 100 * table.to_numpy()
        img = ax.imshow(values, aspect="auto", cmap=SCALE, vmin=0, vmax=100)
        ax.set_xticks(range(len(MODELS)), MODELS.values())
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(table)), table.index)
        ax.set_title(title, pad=12, color=INK, weight="bold", fontsize=11)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if v > 56 else "#102c37",
                fontsize=10,
            )
    bar = fig.colorbar(
        img,
        cax=fig.add_axes([0.113, 0.055, 0.23, 0.015]),
        orientation="horizontal",
        ticks=[0, 25, 50, 75, 100],
        format=PercentFormatter(100, decimals=0),
    )
    bar.ax.tick_params(length=0, labelsize=9, colors=MUTED)
    bar.outline.set_visible(False)
    fig.text(
        0.385,
        0.047,
        "Recall can be high for overpredicted labels. See the precision table.",
        fontsize=10,
        color=INK,
    )
    return fig


def plot_confusion(rows, level="M3a"):
    """Show full-persona confusion rates as percentages within each true profile."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.093, right=0.991, wspace=0.075, top=0.75, bottom=0.206)
    _heading(
        fig,
        f"Where do profile predictions go wrong at {level}?",
        "Read across each assigned profile to see the predicted profiles  ·  Full personas  ·  Cells show whole percentages, rounded independently",
    )
    for ax, (model, title) in zip(axes, MODELS.items()):
        part = rows[
            rows.model.eq(model) & rows.level.eq(level) & rows.role.eq("test_full")
        ]
        mat = part.set_index("god").sort_index()
        mat = mat.loc[:, mat.index]
        values = 100 * mat.div(mat.sum(axis=1), axis=0).to_numpy()
        ax.imshow(values, cmap=SCALE, vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(range(len(mat)), mat.index)
        ax.set_xticks(range(len(mat)), mat.columns, rotation=55, ha="right")
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=9)
        ax.set_title(title, pad=10, weight="bold", color=INK)
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(values):
            if v >= 0.5:
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    weight="bold" if i == j else "normal",
                    color="white" if v >= 56 else INK,
                )
    fig.text(
        0.018,
        0.021,
        "Each row contains 394 answers. Diagonal cells are correct predictions. Blank labels indicate rates under 0.5%.",
        fontsize=10,
        color=MUTED,
    )
    return fig


def plot_cues(table):
    """Display three of the leading M4 coefficients for each identity and model."""
    fig, ax = plt.subplots(figsize=(13, 8.5))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.81, bottom=0.07)
    _heading(
        fig,
        "Which words and phrases still distinguish the profiles?",
        "M4  ·  Three highest positive classifier weights per profile, averaged across five training folds",
    )
    ax.set(xlim=(0, 3.43), ylim=(len(table), 0))
    ax.axis("off")
    for j, title in enumerate(MODELS.values()):
        ax.text(0.47 + j, -0.19, title, weight="bold", color=FULL, fontsize=12)
    for i, (god, row) in enumerate(table.iterrows()):
        if i % 2 == 0:
            ax.axhspan(i, i + 1, color="#eef5f5", lw=0)
        ax.text(0.025, i + 0.5, god, va="center", color=INK, weight="bold", fontsize=10)
        for j, model in enumerate(MODELS):
            ax.text(
                0.47 + j,
                i + 0.5,
                textwrap.fill(row[model], 38),
                va="center",
                fontsize=10,
                color=INK,
            )
    fig.text(
        0.017,
        0.026,
        "Features learned from invented judges. Related words, grammar and formulaic language can survive the masking rules.",
        fontsize=10,
        color=MUTED,
    )
    return fig


def plot_loss(effects):
    """Compare successive full-persona accuracy changes on paired answers."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.985, wspace=0.12, top=0.695, bottom=0.2)
    _heading(
        fig,
        "Which masking step reduces recognition the most?",
        "Drop in full-persona accuracy from the previous level, in percentage points  ·  Whiskers show paired 95% intervals",
    )
    for ax, (model, title) in zip(axes, MODELS.items()):
        table = effects[
            effects.model.eq(model) & effects.metric.eq("full_loss_from_previous")
        ].set_index("level")
        ax.axvline(0, color=MUTED, lw=1)
        for i, level in enumerate(LEVELS[1:]):
            row = 100 * table.loc[level, ["estimate", "low", "high"]]
            color = NAME if level == "M3b" else FULL
            ax.plot([row.low, row.high], [i, i], color=color, lw=2)
            ax.scatter(row.estimate, i, color=color, s=44, zorder=3)
            ax.text(
                row.high + 0.44,
                i,
                f"{row.estimate:.1f}",
                va="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
        ax.set(
            yticks=np.arange(4),
            yticklabels=[
                "M2   Identities",
                "M3a   Card phrases",
                "M3b   Priority words",
                "M4   Stock language",
            ],
            xticks=[0, 3, 6, 9, 12],
            xlim=(-1.1, 14.8),
            ylim=(3.55, -0.55),
        )
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.spines[:].set_visible(False)
        ax.set_title(title, pad=12, color=INK, weight="bold")
    fig.text(
        0.018,
        0.045,
        "Positive values indicate a drop. Negative values indicate a gain. Each step refits the classifier on the same training dilemmas.",
        color=MUTED,
        fontsize=10,
    )
    return fig
