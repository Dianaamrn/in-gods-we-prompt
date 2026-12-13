"""Redraw Stage 6 comparisons from aggregate tables, without private inputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from divine_intervention.interpret_figures import profiles, recognition, semantic


def main():
    root = Path(__file__).resolve().parents[1]
    figdir = root / "results/figures"
    figdir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(root / "results/RQ3/sentence_ablation/occlusion.csv")
    recall = pd.read_csv(root / "results/RQ3/sentence_ablation/profiles.csv")
    distance = pd.read_csv(root / "results/RQ3/embedding_distance/distance.csv")
    for level in ("M3a", "M4"):
        recognition(table, level).savefig(figdir / f"interpret-{level}.png", dpi=155)
        profiles(recall, level).savefig(
            figdir / f"interpret-profiles-{level}.png", dpi=155
        )
    semantic(distance).savefig(figdir / "interpret-distance.png", dpi=155)
    plt.close("all")


if __name__ == "__main__":
    main()
