"""Figures for the aggregate-only study notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .verdicts import FULL, INVENTED, NAME

MODELS = {"llama": "Llama", "olmo": "OLMo", "qwen": "Qwen"}
INK, MUTED, TEAL, ORANGE, PURPLE = "#152e49", "#475d71", "#00776b", "#b64920", "#62549d"


def _canvas(title: str, subtitle: str, panels: int, height: float = 4.2):
    fig, axes = plt.subplots(1, panels, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(
        left=0.133, right=0.97, top=1 - 1.18 / height, bottom=0.52 / height, wspace=0.31
    )
    fig.text(0.017, 1 - 0.34 / height, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.018, 1 - 0.65 / height, subtitle, fontsize=10.4, color=MUTED)
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dee6eb")
    return fig, axes[0]


def reliability(data: pd.DataFrame):
    """Show comparable rates for complete profile-dilemma cells."""
    fig, axes = _canvas(
        "Is the ruling stable when we repeat the question?",
        "Full personas only   /   Percentages by profile and model   /   Darker cells indicate higher rates on the same scale.",
        3,
        6.65,
    )
    cmap = LinearSegmentedColormap.from_list(
        "ocean", ["#f2f6f7", "#acd9d0", "#00776b", "#12344d"]
    )
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ["seed", "order", "first"],
            [
                "Same winner across seeds",
                "Same winner after swap",
                "First option selected",
            ],
        )
    ):
        vals = data.pivot(index="god", columns="model", values=key)[list(MODELS)]
        ax.grid(False)
        ax.imshow(vals, aspect="auto", cmap=cmap, vmin=40, vmax=95)
        ax.set_xticks(range(3), MODELS.values())
        ax.set_yticks(range(len(vals)), vals.index if i == 0 else [])
        ax.set_title(title, fontsize=11, color=INK, pad=9, weight="bold")
        for (r, c), v in np.ndenumerate(vals.to_numpy()):
            ax.text(
                c,
                r,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if v > 70 else INK,
                fontsize=10,
            )
    return fig


def _comparison(ax, labels, left, right, limits, ticks, chance=None):
    """Keep the two conditions directly labelled with endpoints in percent."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks, [f"{x}%" for x in ticks])
    ax.set_xlim(*limits)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    if chance is not None:
        ax.axvline(chance, color=MUTED, linestyle=":", lw=1.6)
    for y, (a, b) in enumerate(zip(left, right)):
        ax.plot([a, b], [y, y], color="#b2c4cd", lw=3)
        for x, dx, clr, ha in [(a, -8, ORANGE, "right"), (b, 8, TEAL, "left")]:
            ax.scatter(x, y, s=73, color=clr, zorder=3)
            ax.annotate(
                f"{x:.1f}",
                (x, y),
                xytext=(dx, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                color=clr,
                weight="bold",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            )


def model_pairs(data: pd.DataFrame):
    """Agreement when pairing two models on identical or different profiles."""
    table = data.pivot(index="model", columns="metric", values="estimate")
    labels = [" + ".join(MODELS[m] for m in pair.split("-")) for pair in table.index]
    fig, (ax,) = _canvas(
        "Do different models agree on the winner?",
        "Orange   Different profiles      •      Green   Same profile      /      Independent draws across presentation orders and seeds.",
        1,
        3.55,
    )
    fig.subplots_adjust(left=0.19, top=0.72)
    _comparison(ax, labels, table.other, table.same, (60, 79), [60, 65, 70, 75])
    return fig


def _interval(ax, y, row, color, unit):
    ax.plot([row.low, row.high], [y, y], lw=2, color=color)
    ax.scatter(row.estimate, y, s=45, color=color, zorder=3)
    ax.annotate(
        f"{row.estimate:.1f}{unit}",
        (row.high, y),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=9.5,
        color=color,
        weight="bold",
    )


def plain(data: pd.DataFrame):
    """Descriptive differences with the plain baseline and case bootstrap intervals."""
    fig, axes = _canvas(
        "How often does the winner differ from the plain prompt?",
        "Same presentation order   /   All conditions compared on shared cases within each model   /   Lines show 95% bootstrap intervals.",
        3,
        4.0,
    )
    fig.subplots_adjust(left=0.207, wspace=0.15)
    for i, (ax, (model, label)) in enumerate(zip(axes, MODELS.items())):
        block = data[data.model == model].set_index("metric")
        ax.set_title(
            f"{label}   ·   {int(block.cases.iloc[0])} cases",
            fontsize=11,
            color=INK,
            weight="bold",
        )
        for y, (key, color) in enumerate(
            zip([NAME, FULL, INVENTED, "placebo"], [ORANGE, TEAL, PURPLE, MUTED])
        ):
            _interval(ax, y, block.loc[key], color, "%")
        ax.set_xlim(0, 42)
        ax.set_xticks([0, 10, 20, 30], ["0", "10", "20", "30%"])
        ax.set_yticks(
            range(4),
            [
                "Name only",
                "Name + values",
                "Invented + values",
                "Irrelevant preferences",
            ]
            if i == 0
            else [],
        )
        ax.set_ylim(3.55, -0.55)
    return fig


def transfer(data: pd.DataFrame):
    """Distinguish a matched-profile advantage from any change in verdict."""
    fig, axes = _canvas(
        "How much does adding values improve the matching advantage?",
        "Extra agreement in percentage points   /   Lines show 95% dilemma bootstrap intervals   /   The filtered sample is smaller.",
        2,
        3.95,
    )
    fig.subplots_adjust(left=0.11, wspace=0.25)
    for ax, sample, label, color in zip(
        axes,
        ["original", "agreement"],
        ["Primary comparison", "After first-turn Mistral filter"],
        [TEAL, PURPLE],
    ):
        block = data[
            (data.stage == 2)
            & (data["sample"] == sample)
            & (data.metric == "added_gain")
        ].set_index("model")
        for y, model in enumerate(MODELS):
            _interval(ax, y, block.loc[model], color, "")
        ax.set_xlim(-0.4, 15)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_yticks(range(3), MODELS.values())
        ax.set_ylim(2.5, -0.5)
        ax.set_title(label, color=INK, weight="bold", fontsize=11)
    return fig


def recognition(data: pd.DataFrame, *, paired: bool):
    """Separate the twelve-way task from the two-assignment task."""
    if paired:
        title = "Can we match two explanations to two judges who agreed?"
        frame = data.query("rule == 'strict'")
        metric, score, keys = "metric", "estimate", ["name_credit", "full_credit"]
        chance, ticks, limits = 50, [50, 60, 70, 80, 90, 100], (47, 108)
    else:
        title = "Which of the twelve profiles produced this explanation?"
        frame = data.query("method == 'text'")
        metric, score, keys = "role", "accuracy", ["test_name", "test_full"]
        chance, ticks, limits = 100 / 12, [0, 25, 50, 75, 100], (-2, 102)
    fig, axes = _canvas(
        title,
        f"Orange   Name only      •      Green   Name + values      /      Dotted line   Chance ({chance:.1f}%)      /      Held-out dilemmas.",
        2,
        3.85,
    )
    fig.subplots_adjust(left=0.094, wspace=0.28)
    for ax, level, label in zip(
        axes,
        ["M3a", "M4"],
        ["Names and distinctive phrases removed", "Stricter word and formula removal"],
    ):
        table = (
            100
            * frame[frame.level == level]
            .pivot(index="model", columns=metric, values=score)
            .loc[list(MODELS)]
        )
        _comparison(
            ax, MODELS.values(), table[keys[0]], table[keys[1]], limits, ticks, chance
        )
        ax.set_title(label, color=INK, weight="bold", fontsize=11)
    return fig


def distance(data: pd.DataFrame):
    """Compare matched text distances using the strictest edit."""
    frame = data.query(
        "level == 'M4' and variant == 'body_no_intro' and sample == 'matched'"
    ).set_index("model")
    fig, axes = _canvas(
        "Do explanations differ more than repeat generations?",
        "Mean MiniLM cosine distance   /   Higher means less similar   /   Same winner throughout   /   Filtered middle under M4.",
        3,
        3.8,
    )
    fig.subplots_adjust(left=0.175, wspace=0.15)
    for i, (ax, (key, title)) in enumerate(zip(axes, MODELS.items())):
        vals = frame.loc[key, ["repeat", "name", "full"]].to_numpy(dtype=float)
        ax.barh(range(3), vals, color=[MUTED, ORANGE, TEAL], height=0.56)
        for y, value in enumerate(vals):
            ax.text(
                value + 0.009, y, f"{value:.3f}", va="center", color=INK, fontsize=10
            )
        ax.set_yticks(
            range(3),
            ["Same judge again", "Different names", "Different full profiles"]
            if i == 0
            else [],
        )
        ax.set_ylim(2.5, -0.5)
        ax.set_xlim(0, 0.43)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_title(title, color=INK, weight="bold", fontsize=11)
    return fig
