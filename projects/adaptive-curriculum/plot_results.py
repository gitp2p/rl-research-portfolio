"""Render the development curves and held-out outcomes from an experiment JSON."""

from argparse import ArgumentParser
from json import load
from pathlib import Path
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

METHODS = (
    ("uniform", "Uniform", "#184e82"),
    ("ordered", "Ordered", "#d07424"),
    ("competence", "Competence", "#16796f"),
    ("learning_progress", "Learning progress", "#8753a0"),
)


def draw(result, output):
    fig, (dev, transfer) = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
    for index, (key, label, color) in enumerate(METHODS):
        rows = result["runs"][key]
        steps = [point["steps"] / 1_000 for point in rows[0]["dev_curve"]]
        sampled = list(zip(*([point["success"] for point in row["dev_curve"]] for row in rows)))
        centers = [mean(values) for values in sampled]
        spreads = [pstdev(values) for values in sampled]
        dev.plot(steps, centers, "o-", markersize=3, linewidth=2, label=label, color=color)
        dev.fill_between(
            steps, [m - s for m, s in zip(centers, spreads)],
            [m + s for m, s in zip(centers, spreads)], color=color, alpha=0.10,
        )

        for split_index, split in enumerate(("heldout", "barrier_shift")):
            center = split_index + (index - 1.5) * 0.14
            values = [row[split]["success"] for row in rows]
            jitter = [0.07 * (i / max(1, len(values) - 1) - 0.5) for i in range(len(values))]
            transfer.scatter([center + x for x in jitter], values, s=13, color=color, alpha=0.33)
            transfer.scatter(center, mean(values), marker="D", s=49, color=color, zorder=3)
    for split_index, split in enumerate(("heldout", "barrier_shift")):
        heuristic = result["references"]["manhattan"][split]["success"]
        transfer.hlines(
            heuristic, split_index - 0.38, split_index + 0.38,
            color="#42484f", linestyles="dashed", linewidth=1.0,
        )
        transfer.text(split_index, heuristic + 0.024, "Manhattan greedy", ha="center", fontsize=8)

    dev.set_title("Learning curves on development layouts")
    dev.set_xlabel("Training transitions (thousands)")
    dev.set_ylabel("Goal success rate")
    dev.legend(loc="lower right", frameon=False, fontsize=8)
    transfer.set_title("Transfer after the full training budget")
    transfer.set_xticks([0, 1], ["Held-out layouts", "Barrier shift"])
    transfer.set_xlim(-0.52, 1.52)
    for axis in (dev, transfer):
        axis.set_ylim(0.0, 0.88)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    with output.open("xb") as destination:
        fig.savefig(destination, format="png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.run.open(encoding="utf-8") as stream:
        result = load(stream)
    draw(result, args.output)


if __name__ == "__main__":
    main()
