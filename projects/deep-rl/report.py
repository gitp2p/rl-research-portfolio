"""Summarize the saved experiment without rerunning training."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {"nominal": "Fixed physics PPO", "randomized": "Randomized physics PPO"}
COLORS = {"nominal": "#006A87", "randomized": "#B54708"}
CONDITION_LABELS = {
    "nominal": "Default",
    "short_high_g_weak": "Short / high g /\nweak",
    "long_low_g_strong": "Long / low g /\nstrong",
    "short_low_g_strong": "Short / low g /\nstrong",
    "long_high_g_weak": "Long / high g /\nweak",
}


def paired_interval(delta):
    rng = np.random.default_rng(2026)
    draws = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def summarize(data):
    scenarios = list(data["evaluation_physics"])
    runs = {(run["variant"], run["seed"]): run for run in data["runs"]}
    seeds = data["training_seeds"]
    values = {variant: np.array([[np.mean(runs[variant, seed]["evaluation_returns"][scenario])
                                for scenario in scenarios] for seed in seeds]) for variant in LABELS}
    shifted_columns = [i for i, scenario in enumerate(scenarios) if scenario != "nominal"]
    off_nominal = {variant: scores[:, shifted_columns].mean(axis=1) for variant, scores in values.items()}
    delta = off_nominal["randomized"] - off_nominal["nominal"]
    controls = {kind: {case: float(np.mean(scores)) for case, scores in returns.items()}
                for kind, returns in data["control_returns"].items()}
    shifted_control = {kind: float(np.mean([scores[case] for case in scores if case != "nominal"]))
                       for kind, scores in controls.items()}
    summaries = {
        "mean_return_by_condition": {
            **{variant: dict(zip(scenarios, scores.mean(axis=0).tolist(), strict=True))
               for variant, scores in values.items()}, **controls,
        },
        "mean_return_over_shifted_conditions": {
            **{variant: float(scores.mean()) for variant, scores in off_nominal.items()}, **shifted_control,
        },
        "delta_randomized_minus_nominal_shifted": {
            "mean": float(delta.mean()), "seed_bootstrap_95_percent": paired_interval(delta),
            "by_seed": dict(zip(seeds, delta.tolist(), strict=True)),
        },
        "time_cap_rate": {variant: {case: float(np.mean([score == data["episode_limit"]
                                                         for seed in seeds
                                                         for score in runs[variant, seed]["evaluation_returns"][case]]))
                                    for case in scenarios} for variant in LABELS},
        "total_training_seconds": {variant: sum(runs[variant, seed]["train_seconds"] for seed in seeds)
                                   for variant in LABELS},
    }
    return summaries, values, runs


def draw(data, summaries, values, runs, path):
    seeds = data["training_seeds"]
    names = list(data["evaluation_physics"])
    fig, (learning, evaluation) = plt.subplots(2, 1, figsize=(9.4, 7.2), layout="constrained")
    fig.suptitle("CartPole PPO under dynamics shift", fontsize=17, color="#172A38", weight="bold")

    for variant, display in LABELS.items():
        history = [runs[variant, seed]["history"] for seed in seeds]
        counts = [entry["transitions"] / 1_000 for entry in history[0]]
        scores = np.asarray([[entry["train_return_recent_50"] for entry in h] for h in history], dtype=float)
        valid_iterations = np.flatnonzero(np.isfinite(scores).any(axis=0))
        if not len(valid_iterations):
            continue
        start = valid_iterations[0]
        low, middle, high = np.nanpercentile(scores[:, start:], [25, 50, 75], axis=0)
        learning.plot(counts[start:], middle, color=COLORS[variant], label=display, linewidth=2)
        learning.fill_between(counts[start:], low, high, color=COLORS[variant], alpha=0.16)
    learning.set(title=f"Training return · median and interquartile range over {len(seeds)} seeds",
                 xlabel="Training transitions (thousands)", ylabel="Steps per episode", ylim=(0, 525))
    learning.legend(frameon=False, loc="upper left")

    positions = np.arange(len(names))
    for offset, variant in [(-0.15, "nominal"), (0.15, "randomized")]:
        scores = values[variant]
        evaluation.scatter(np.tile(positions + offset, len(seeds)), scores.ravel(), s=20,
                           color=COLORS[variant], alpha=0.35, zorder=3)
        evaluation.scatter(positions + offset, scores.mean(axis=0), s=60, marker="D",
                           color=COLORS[variant], edgecolors="white", linewidths=0.65, zorder=4,
                           label=LABELS[variant])
    controls = summaries["mean_return_by_condition"]
    for name, color, style in [("heuristic", "#44556A", "--"), ("random", "#667885", ":")]:
        evaluation.plot(positions, [controls[name][case] for case in names], color=color,
                        linestyle=style, linewidth=1.3, label=name.title(), zorder=2)
    evaluation.set(title="Final policy on frozen conditions · dots are seed means",
                   ylabel="Mean steps per episode", ylim=(0, 540), xticks=positions,
                   xticklabels=[CONDITION_LABELS.get(name, name) for name in names])
    evaluation.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    for ax in (learning, evaluation):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="-", color="#e4edf3", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.title.set_ha("left")
        ax.title.set_position((0, 1.0))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results.json"))
    parser.add_argument("--summary", type=Path, default=Path("summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("learning-and-transfer.png"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    summaries, values, runs = summarize(data)
    rendered = json.dumps(summaries, indent=2, allow_nan=False) + "\n"
    args.summary.write_text(rendered, encoding="utf-8")
    draw(data, summaries, values, runs, args.figure)
    print(rendered, end="")


if __name__ == "__main__":
    main()
