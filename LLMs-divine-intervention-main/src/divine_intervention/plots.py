"""Figures for the descriptive audit, separate from the calculations."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .coverage import missing_rates
from .lengths import HIGH, LOW


def plot_decisions(reliability: pd.DataFrame, effects: pd.DataFrame) -> plt.Figure:
    """Show disagreement rates and profile-specific agreement gaps with intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    models = {"llama": "Llama", "olmo": "OLMo", "qwen": "Qwen"}
    panels = [
        (
            reliability,
            "How often does the winner differ?",
            [("seed_disagree", "Repeat"), ("order_disagree", "Swap order")],
            "Different winners (%)",
        ),
        (
            effects,
            "Does the matching profile agree more?",
            [("name_gain", "Name alone"), ("full_gain", "Name + priorities")],
            "Matching minus other profiles (percentage points)",
        ),
    ]
    for ax, (table, title, metrics, xlabel) in zip(axes, panels):
        ax.axvline(0, color="#88989e", linewidth=1)
        right = 0
        left = 0
        for (metric, label), offset, color, shape in zip(
            metrics, [-0.16, 0.16], ["#994623", "#126964"], ["s", "o"]
        ):
            entries = table.xs(metric, level="metric").loc[list(models)]
            right = max(right, entries.high.max())
            left = min(left, entries.low.min())
            pos = [i + offset for i in range(len(models))]
            ax.errorbar(
                entries.estimate,
                pos,
                xerr=[entries.estimate - entries.low, entries.high - entries.estimate],
                fmt=shape,
                color=color,
                label=label,
                capsize=4,
                lw=2,
                ms=6,
            )
            for y, row in zip(pos, entries.itertuples()):
                ax.annotate(
                    f"{row.estimate:.1f}",
                    (row.high, y),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    fontsize=10,
                    fontweight="bold",
                )
        ax.set(
            xlim=(left - 0.04 * right, 1.20 * right),
            ylim=(2.55, -0.55),
            yticks=list(range(3)),
            yticklabels=models.values(),
        )
        ax.set_title(
            title, fontsize=12, weight="bold", loc="left", pad=33, color="#183441"
        )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncol=2,
            fontsize=9,
            frameon=False,
            borderaxespad=0,
        )
        ax.set_xlabel(xlabel, fontsize=10, labelpad=8)
        ax.grid(axis="x", color="#e2e8eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#263947")
    fig.supxlabel(
        "First-turn SIDE markers  ·  Bars show 95% bootstrap intervals over dilemmas",
        fontsize=10,
        color="#465e69",
    )
    return fig


def plot_phrase_rates(rates: pd.DataFrame) -> plt.Figure:
    """Compare exact phrase matches under three balanced prompt conditions."""
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    models = {"llama": "Llama", "olmo": "OLMo", "qwen": "Qwen"}
    conditions = [
        ("god_full", "God + values", "#226965"),
        ("invented_name_same_values", "Invented name + values", "#426690"),
        ("god_name_only", "God name only", "#984821"),
    ]
    for offset, (key, label, color) in enumerate(conditions, start=-1):
        shares = rates.xs(key, level="family").loc[list(models), "own4_pct"]
        bars = ax.barh(
            [i + offset * 0.25 for i in range(len(models))],
            shares,
            height=0.21,
            label=label,
            color=color,
        )
        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in shares],
            padding=5,
            fontsize=9,
            color="#263947",
        )
    ax.set_yticks(range(len(models)), labels=models.values())
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, rates.own4_pct.max() * 1.17))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8eb")
    ax.tick_params(length=0, pad=5, colors="#263947")
    ax.spines[:].set_visible(False)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3, fontsize=10
    )
    fig.suptitle(
        "How often does a ruling repeat a profile’s wording?",
        fontsize=15,
        color="#183441",
        fontweight="bold",
    )
    ax.set_xlabel(
        "First responses matching at least one distinctive four-word phrase · seed 1",
        labelpad=10,
    )
    return fig


def plot_target_rates(summary: pd.DataFrame) -> plt.Figure:
    """Compare observed shares inside the word target, with one panel per turn."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.35), layout="constrained")
    fig.suptitle(
        f"Responses within the {LOW}–{HIGH} word target",
        fontsize=15,
        color="#183441",
        fontweight="bold",
    )
    labels = {"llama": "Llama", "olmo": "OLMo", "qwen": "Qwen"}
    for turn, ax in enumerate(axes, 1):
        table = summary.xs(turn, level="turn").loc[list(labels)]
        bars = ax.barh(
            list(labels.values()),
            table.within_pct,
            height=0.54,
            color=["#236865", "#236865", "#984821"],
        )
        ax.invert_yaxis()
        ax.set_title(
            "First ruling" if turn == 1 else "After the plea", fontsize=11, loc="left"
        )
        for bar, value in zip(bars, table.within_pct):
            inside = value >= 30
            ax.text(
                value + (-2 if inside else 2),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                ha="right" if inside else "left",
                fontweight="bold",
                color="white" if inside else "#263947",
            )
        ax.set(xticks=[0, 25, 50, 75, 100], xlim=(0, 100))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8eb")
        ax.tick_params(length=0, pad=5, colors="#263947")
        ax.spines[:].set_visible(False)
    fig.supxlabel(
        "Share of available responses per model and turn", fontsize=10, color="#263947"
    )
    return fig


def plot_missing_sides(rows: pd.DataFrame, model: str) -> plt.Figure:
    """Compare missing first markers within a single model's full-persona runs."""
    subset = rows.loc[rows.model.eq(model) & rows.family.eq("god_full")]
    if subset.empty:
        raise ValueError(f"No full-persona responses for {model}")
    rates = missing_rates(subset, ["god"]).sort_values("side_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(8.6, 5.3), layout="constrained")
    colors = [
        "#954624" if v == rates.side_pct.max() else "#226965" for v in rates.side_pct
    ]
    bars = ax.barh(rates.index, rates.side_pct, height=0.64, color=colors)
    ax.invert_yaxis()
    labels = [
        f"{r.side_pct:.2f}%  ({r.no_side:,}/{r.attempts:,})" for r in rates.itertuples()
    ]
    ax.bar_label(bars, labels=labels, padding=6, fontsize=9, color="#263947")
    ax.set_xlim(0, max(1, rates.side_pct.max() * 1.36))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8eb")
    ax.tick_params(length=0, pad=5, colors="#263947")
    ax.spines[:].set_visible(False)
    ax.set_title(
        f"{model.title()} · Missing SIDE markers by full persona",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=15,
        color="#183441",
    )
    ax.set_xlabel("Share of first responses without a parsed verdict", labelpad=10)
    return fig
