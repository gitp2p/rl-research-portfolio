"""Summarize archived scheduling episodes and render a static research figure."""

import argparse
import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 6_007
MAX_INPUT_BYTES = 64 * 1024 * 1024
WORKLOAD_LABELS = {"nominal": "Nominal", "burst": "Burst", "memory": "Memory-heavy", "mixed": "Mixed shift"}
METHOD_LABELS = {
    "fifo": "FIFO first fit",
    "deadline": "Priority/deadline best fit",
    "shortest": "Shortest job first",
    "random": "Random feasible",
    "bc": "Behavior cloning",
    "dqn": "Offline Double DQN",
    "cql": "Offline CQL",
    "cql_online_replay_free": "CQL warm start, fresh replay",
    "online_scratch": "Online Double DQN from scratch",
    "cql_online": "CQL warm start, mixed replay",
}
METRICS = {
    "return": "total reward per episode",
    "arrivals": "jobs offered per episode",
    "urgent_arrivals": "urgent jobs offered per episode",
    "dispatched": "jobs dispatched per episode",
    "completed": "jobs completed per episode",
    "on_time": "jobs completed by deadline per episode",
    "urgent_on_time": "urgent jobs completed by deadline per episode",
    "late": "jobs completed after deadline per episode",
    "dropped": "jobs dropped on queue overflow per episode",
    "unfinished": "unfinished jobs at horizon per episode",
    "on_time_rate": "fraction of offered jobs completed by deadline",
    "urgent_on_time_rate": "fraction of offered urgent jobs completed by deadline",
    "mean_wait": "mean wait of dispatched jobs in ticks",
    "p95_wait": "within-episode 95th-percentile wait in ticks",
    "cpu_utilization": "fraction of CPU capacity used averaged over ticks",
    "memory_utilization": "fraction of memory capacity used averaged over ticks",
}
COMPARISONS = (
    ("cql", "dqn", "Offline CQL − offline Double DQN"),
    ("cql_online", "cql", "Warm start + mixed replay − offline CQL"),
    ("cql_online", "online_scratch", "Warm start + mixed replay − online from scratch"),
    ("cql_online", "cql_online_replay_free", "Mixed replay − fresh-only replay, same warm start"),
    ("cql_online_replay_free", "online_scratch", "CQL warm start − scratch, both fresh-only replay"),
)
EFFECT_METRICS = ("return", "on_time_rate", "urgent_on_time_rate", "completed")


def episode_seed_bank(evaluation):
    workload_order = sorted(evaluation, key=lambda key: (key not in WORKLOAD_LABELS,
                            list(WORKLOAD_LABELS).index(key) if key in WORKLOAD_LABELS else key))
    bank = {workload: sorted(row["seed"] for row in evaluation[workload]) for workload in workload_order}
    if not bank or any(not seeds or len(seeds) != len(set(seeds)) for seeds in bank.values()):
        raise ValueError("Episodes must provide nonempty, unique reset seeds for every workload")
    return bank


def evaluation_means(evaluation, expected_bank):
    if episode_seed_bank(evaluation) != expected_bank:
        raise ValueError("All policies must evaluate the same workload and reset seed bank")
    results = {}
    for workload in expected_bank:
        rows = evaluation[workload]
        if any(not isfinite(row[metric]) for row in rows for metric in METRICS):
            raise ValueError(f"Nonfinite episode metric in {workload}")
        results[workload] = {metric: fmean(row[metric] for row in rows) for metric in METRICS}
    return results


def mean_by_workload(policies, workloads):
    return {workload: {metric: fmean(policy[workload][metric] for policy in policies)
                       for metric in METRICS} for workload in workloads}


def macro_average(workload_means, metrics=METRICS):
    return {metric: fmean(means[metric] for means in workload_means.values()) for metric in metrics}


def paired_effects(grouped, workloads):
    results = {}
    for treatment, control, label in COMPARISONS:
        if treatment not in grouped or control not in grouped:
            continue
        if grouped[treatment].keys() != grouped[control].keys():
            raise ValueError(f"Comparison {treatment} vs {control} requires matching training seeds")
        seeds = sorted(grouped[treatment])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        sample_indices = rng.integers(len(seeds), size=(BOOTSTRAP_SAMPLES, len(seeds))) if len(seeds) > 1 else None
        by_workload = {
            workload: {metric: [grouped[treatment][seed][workload][metric] - grouped[control][seed][workload][metric]
                                for seed in seeds] for metric in EFFECT_METRICS} for workload in workloads
        }
        overall = {metric: np.mean([by_workload[workload][metric] for workload in workloads], axis=0)
                   for metric in EFFECT_METRICS}
        estimates = {}
        for metric, values in overall.items():
            interval = None
            if sample_indices is not None:
                interval = np.percentile(values[sample_indices].mean(axis=1), [2.5, 97.5]).tolist()
            estimates[metric] = {
                "mean_difference": float(values.mean()),
                "paired_seed_bootstrap_95": interval,
                "difference_by_training_seed": dict(zip(seeds, values.tolist(), strict=True)),
                "difference_by_workload": {workload: fmean(by_workload[workload][metric]) for workload in workloads},
            }
        results[f"{treatment}_minus_{control}"] = {
            "label": label, "training_seeds": seeds, "metrics": estimates,
        }
    return results


def summarize(archive):
    controls, runs = archive["controls"], archive["runs"]
    if not controls and not runs:
        raise ValueError("The archive has no evaluations")
    reference = next(iter(controls.values())) if controls else runs[0]["evaluation"]
    seed_bank = episode_seed_bank(reference)
    grouped = {}
    for run in runs:
        method, seed = run["method"], run["seed"]
        assignments = grouped.setdefault(method, {})
        if seed in assignments:
            raise ValueError(f"Duplicate run for {method} at training seed {seed}")
        assignments[seed] = evaluation_means(run["evaluation"], seed_bank)
    means = {name: {"by_workload": evaluation_means(evaluation, seed_bank), "training_seeds": []}
             for name, evaluation in controls.items()}
    for method, assignments in grouped.items():
        if method in means:
            raise ValueError(f"Learned and control policies share the name {method!r}")
        means[method] = {"by_workload": mean_by_workload(list(assignments.values()), seed_bank),
                         "training_seeds": sorted(assignments)}
    for entry in means.values():
        entry["overall"] = macro_average(entry["by_workload"])
    return {
        "aggregation": "Equal-weight means over reset seeds within workload, training seeds, and workload regimes.",
        "interval_method": "Percentile bootstrap of matched training-seed differences conditional on frozen traces.",
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "evaluation_reset_seeds": seed_bank,
        "metric_units": METRICS,
        "means": means,
        "paired_effects": paired_effects(grouped, seed_bank),
    }


def metric_heatmap(ax, title, summary, methods, workloads, metric, color, formatter, vmax, show_methods):
    values = np.array([[summary["means"][method]["by_workload"][workload][metric] for workload in workloads]
                       + [summary["means"][method]["overall"][metric]] for method in methods])
    image = ax.imshow(values, cmap=color, vmin=0, vmax=vmax, aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        rgb = image.cmap(image.norm(value))[:3]
        text_color = "white" if sum(weight * channel for weight, channel in zip((0.21, 0.72, 0.07), rgb, strict=True)) < 0.46 else "#112639"
        ax.text(col, row, formatter(value), ha="center", va="center", color=text_color,
                weight="bold" if col == len(workloads) else "normal", fontsize=9)
    columns = [WORKLOAD_LABELS.get(workload, workload) for workload in workloads] + ["Mean"]
    ax.set_xticks(range(len(columns)), columns, rotation=15, ha="right")
    ax.set_yticks(range(len(methods)), [METHOD_LABELS.get(method, method) if show_methods else "" for method in methods])
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
    ax.axvline(len(workloads) - 0.5, color="white", linewidth=2)
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_effects(ax, comparisons):
    labels = []
    has_intervals = False
    for row, effect in enumerate(comparisons.values()):
        outcome = effect["metrics"]["return"]
        mean = outcome["mean_difference"]
        bounds = outcome["paired_seed_bootstrap_95"]
        labels.append(effect["label"])
        if bounds is not None:
            has_intervals = True
            ax.hlines(row, *bounds, linewidth=2, color="#147D92")
        ax.scatter(mean, row, color="#0C5269", s=45, zorder=3)
    ax.axvline(0, linestyle="--", color="#68798C", linewidth=1)
    xlabel = "Paired mean difference in total reward per episode"
    if has_intervals:
        xlabel += " (95% paired seed bootstrap intervals)"
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel=xlabel)
    ax.tick_params(axis="y", labelsize=9, length=0)
    ax.invert_yaxis()
    ax.set_title("Paired policy comparisons across frozen workloads", loc="left", fontsize=12, weight="bold", pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#DAE5ED", linewidth=0.8)
    ax.set_axisbelow(True)


def draw(summary, output):
    methods = sorted(summary["means"], key=lambda method: (
        method not in METHOD_LABELS, list(METHOD_LABELS).index(method) if method in METHOD_LABELS else method))
    workloads = list(summary["evaluation_reset_seeds"])
    comparisons = summary["paired_effects"]
    fig = plt.figure(figsize=(13.8, 9 if comparisons else 6), layout="constrained", facecolor="white")
    fig.suptitle("Cluster scheduling under workload shift", weight="bold", color="#172C42", fontsize=18)
    grid = fig.add_gridspec(nrows=2 if comparisons else 1, ncols=2,
                           height_ratios=(2.1, 1) if comparisons else (1,))
    on_time, throughput = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    metric_heatmap(on_time, "Share of offered jobs completed by deadline", summary, methods, workloads,
                   "on_time_rate", "Blues", lambda value: f"{value:.1%}", 1, show_methods=True)
    upper = max(1, max(per_workload["completed"] for method in methods
                     for per_workload in summary["means"][method]["by_workload"].values()))
    metric_heatmap(throughput, "Jobs completed per episode", summary, methods, workloads,
                   "completed", "GnBu", lambda value: f"{value:.1f}", upper, show_methods=False)
    if comparisons:
        plot_effects(fig.add_subplot(grid[1, :]), comparisons)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def invalid_json_constant(value):
    raise ValueError(f"JSON archive contains nonfinite value {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/full-run.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("results/scheduling-results.png"))
    args = parser.parse_args()
    if len({args.input.resolve(), args.summary.resolve(), args.figure.resolve()}) != 3:
        parser.error("Input, summary, and figure must use distinct paths")
    if args.figure.suffix.lower() != ".png":
        parser.error("The figure output must use a .png extension")
    with args.input.open("rb") as source:
        payload = source.read(MAX_INPUT_BYTES + 1)
    if len(payload) > MAX_INPUT_BYTES:
        parser.error(f"Input archive exceeds {MAX_INPUT_BYTES // (1024 * 1024)} MiB")
    archive = json.loads(payload, parse_constant=invalid_json_constant)
    if not isinstance(archive, Mapping):
        parser.error("Expected a JSON object with controls and training runs")
    summary = summarize(archive)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(summary, args.figure)
    print(f"Wrote {args.summary} and {args.figure}")


if __name__ == "__main__":
    main()
