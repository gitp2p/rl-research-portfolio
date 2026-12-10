"""Summarize the archived battery dispatch benchmark and render its comparison."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONTROLS = ("idle", "arbitrage", "peak_shaving", "oracle")
LEARNED = ("nominal", "randomized")
METHOD_LABELS = {
    "idle": "No dispatch",
    "arbitrage": "Price arbitrage",
    "peak_shaving": "Peak shaving",
    "oracle": "Perfect foresight",
    "nominal": "Nominal Double DQN",
    "randomized": "Randomized Double DQN",
}
REGIME_LABELS = {"nominal": "Nominal", "peak_shift": "Peak shift", "solar_shift": "Solar shift",
                 "tariff_shift": "Tariff shift"}
METRICS = ("total_cost", "energy_cost", "demand_cost", "wear_cost", "peak", "cycles")
BOOTSTRAP_SEED = 200613


def mean_array(evaluation, regimes, episode_seeds):
    if set(evaluation) != set(regimes):
        raise ValueError("Evaluation regimes do not match the protocol")
    columns = []
    for regime in regimes:
        rows = sorted(evaluation[regime], key=lambda row: row["seed"])
        if tuple(row["seed"] for row in rows) != episode_seeds:
            raise ValueError(f"Reset seeds do not match the protocol for {regime}")
        columns.append([[row[metric] for metric in METRICS] for row in rows])
    values = np.array(columns, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The evaluation contains nonfinite metrics")
    return values


def paired_interval(difference):
    if len(difference) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.choice(difference, size=(20_000, len(difference)), replace=True)
    return np.quantile(samples.mean(axis=1), (0.025, 0.975)).tolist()


def aggregate(rows, idle_cost, oracle_cost):
    cost = rows[..., 0]
    idle_mean = float(idle_cost.mean())
    if idle_mean <= 0:
        raise ValueError("A positive no-dispatch cost is required to report savings")
    return {**dict(zip(METRICS, rows.reshape(-1, len(METRICS)).mean(axis=0).tolist(), strict=True)),
            "savings_vs_idle_percent": float(100 * (1 - cost.mean() / idle_mean)),
            "cost_above_oracle": float((cost - oracle_cost).mean()),
            "p95_episode_cost": float(np.quantile(cost, 0.95))}


def effect(difference, seeds):
    return {"mean_cost_change": float(difference.mean()),
            "paired_seed_bootstrap_95": paired_interval(difference),
            "difference_by_training_seed": dict(zip(seeds, difference.tolist(), strict=True))}


def summarize(data):
    protocol = data["config"]
    regimes = tuple(protocol["evaluation_regimes"])
    seeds = sorted(protocol["training_seeds"])
    episode_seeds = tuple(sorted(protocol["evaluation_seeds"]))
    if (not regimes or not seeds or not episode_seeds or len(set(regimes)) != len(regimes)
            or len(set(seeds)) != len(seeds) or len(set(episode_seeds)) != len(episode_seeds)):
        raise ValueError("Regimes and seed lists must be nonempty and unique")
    runs = {(run["method"], run["seed"]): run for run in data["runs"]}
    if set(runs) != {(method, seed) for method in LEARNED for seed in seeds} or len(runs) != len(data["runs"]):
        raise ValueError("Each learned method must have exactly one result for every training seed")
    arrays = {
        method: mean_array(data["controls"][method], regimes, episode_seeds)[None, ...]
        for method in CONTROLS
    }
    for method in LEARNED:
        arrays[method] = np.stack([
            mean_array(runs[method, seed]["evaluation"], regimes, episode_seeds) for seed in seeds
        ])

    idle = arrays["idle"][..., 0]
    oracle = arrays["oracle"][..., 0]
    shifts = [index for index, regime in enumerate(regimes) if regime != "nominal"]
    per_method = {}
    for method, rows in arrays.items():
        cost = rows[..., 0]
        if (cost < oracle - 1e-6).any():
            raise ValueError(f"{method} beats the exact oracle on an archived trace")
        by_regime = {
            regime: aggregate(rows[:, i], idle[:, i], oracle[:, i])
            for i, regime in enumerate(regimes)
        }
        per_method[method] = {
            "by_regime": by_regime,
            "overall": aggregate(rows, idle, oracle),
            "shifted_only": aggregate(rows[:, shifts], idle[:, shifts], oracle[:, shifts]) if shifts else None,
        }

    comparisons = {}
    for method, baseline in (("randomized", "nominal"), ("randomized", "peak_shaving"),
                             ("nominal", "peak_shaving")):
        difference = (arrays[method][..., 0] - arrays[baseline][..., 0]).mean(axis=2)
        comparisons[f"{method}_minus_{baseline}"] = {
            "overall": effect(difference.mean(axis=1), seeds),
            "shifted_only": effect(difference[:, shifts].mean(axis=1), seeds) if shifts else None,
            "by_regime": {regime: effect(difference[:, i], seeds) for i, regime in enumerate(regimes)},
        }
    return {"evaluation_regimes": regimes, "training_seeds": seeds, "evaluation_seeds": episode_seeds,
            "means": per_method, "paired_cost_differences": comparisons,
            "interval_method": "Percentile bootstrap over training seeds, conditional on frozen traces"}


def plot(summary, path):
    methods = ("idle", "arbitrage", "peak_shaving", "nominal", "randomized", "oracle")
    colors = ("#637081", "#A77736", "#518068", "#536AB2", "#A34352", "#24384C")
    regimes = summary["evaluation_regimes"]
    figure = plt.figure(figsize=(11.2, 7.7), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(1.25, 1))
    costs = figure.add_subplot(grid[0, :])
    means = figure.add_subplot(grid[1, 0])
    paired = figure.add_subplot(grid[1, 1])
    figure.suptitle("Battery dispatch under changing load and tariffs", weight="bold", fontsize=17, color="#1C3044")
    positions = np.arange(len(regimes))
    width = 0.135
    for i, (method, color) in enumerate(zip(methods, colors, strict=True)):
        metrics = summary["means"][method]
        costs.bar(positions + (i - (len(methods) - 1) / 2) * width,
                  [metrics["by_regime"][regime]["total_cost"] for regime in regimes],
                  width, color=color, label=METHOD_LABELS[method])
    costs.set(xticks=positions, xticklabels=[REGIME_LABELS.get(x, x) for x in regimes],
              ylabel="Mean cost per episode", title="Held-out cost by workload · lower is better")
    costs.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False)

    savings = [summary["means"][method]["overall"]["savings_vs_idle_percent"] for method in methods]
    means.barh(range(len(methods)), savings, color=colors)
    means.invert_yaxis()
    means.axvline(0, color="#718092", linewidth=0.8)
    means.set(yticks=range(len(methods)), yticklabels=[METHOD_LABELS[m] for m in methods],
              xlabel="Reduction in mean cost (%)", title="Cost savings versus no dispatch")
    for y, value in enumerate(savings):
        means.annotate(f"{value:.1f}%", (value, y), xytext=(3 if value >= 0 else -3, 0),
                       textcoords="offset points", va="center", ha="left" if value >= 0 else "right", fontsize=9)
    means.margins(x=0.16)

    estimates = summary["paired_cost_differences"]["randomized_minus_nominal"]
    rows = [*estimates["by_regime"].values(), estimates["overall"]]
    for y, row in enumerate(rows):
        center = row["mean_cost_change"]
        interval = row["paired_seed_bootstrap_95"]
        if interval is not None:
            paired.hlines(y, *interval, color="#A34352", linewidth=2.3)
        paired.plot(center, y, "o", color="#A34352")
    paired.axvline(0, linestyle="--", color="#718092")
    paired.set(yticks=range(len(rows)), yticklabels=[*[REGIME_LABELS.get(x, x) for x in regimes], "Overall"],
               xlabel="Cost change · randomized minus nominal", title="Randomization effect · 95% paired intervals")
    paired.invert_yaxis()
    for axis, grid_axis in ((costs, "y"), (means, "x"), (paired, "x")):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis=grid_axis, color="#E0E7EF", linewidth=0.8)
        axis.set_axisbelow(True)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/full-run.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("results/battery-results.png"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    summary = summarize(data)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(summary, args.figure)
    print(f"Wrote {args.summary} and {args.figure}")


if __name__ == "__main__":
    main()
