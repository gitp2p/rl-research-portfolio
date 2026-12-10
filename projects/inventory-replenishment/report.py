"""Validate archived replenishment runs and draw the cost and service report."""

from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


CONTROLS = ("base_stock_cost", "base_stock_service", "lead_time_cost", "lead_time_service")
LEARNED = ("ppo", "service_ppo")
METHODS = CONTROLS + LEARNED
LABELS = ("Uniform targets, cost tuned", "Uniform targets, service tuned", "Lead-aware, cost tuned",
          "Lead-aware, service tuned", "PPO", "Service-targeted PPO")
COLORS = ("#274C77", "#6B8BA4", "#644374", "#9C759A", "#AC6325", "#087E83")
REGIME_LABELS = {"nominal": "Nominal", "promotion": "Promotion", "delay": "Supplier delay", "combined": "Combined"}
METRICS = ("cost_per_day", "fill_rate", "worst_store_fill", "stockout_store_days", "lost_units",
           "mean_network_stock", "ending_inventory_units", "supplier_rationing_days")


def summarize_episodes(rows):
    result = {name: fmean(row[name] for row in rows) for name in METRICS}
    result["volume_weighted_fill_rate"] = 1 - sum(row["lost_units"] for row in rows) / sum(row["demand_units"] for row in rows)
    result["cost_components_per_day"] = {
        key: fmean(row["cost_components_per_day"][key] for row in rows)
        for key in ("holding", "lost_sales", "purchase", "order")
    }
    return result


def paired_delta(values):
    interval = None
    if len(values) > 1:
        rng = np.random.default_rng(512)
        samples = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
        interval = np.percentile(samples, [2.5, 97.5]).tolist()
    return {"mean": fmean(values), "seed_bootstrap_95": interval, "training_seed_differences": values}


def summarize(raw):
    protocol = raw["protocol"]
    regimes = protocol["regimes"]
    reset_ids = protocol["heldout_seeds"]
    seed_ids = protocol["seed_ids"]
    grouped = {name: [raw["controls"][name]["evaluations"]] for name in CONTROLS}
    for name in LEARNED:
        fitted = [item for item in raw["runs"] if item["method"] == name]
        assert [item["training_seed"] for item in fitted] == seed_ids, "Training seed mismatch"
        grouped[name] = [item["evaluations"] for item in fitted]
    for evaluations in grouped.values():
        for suite in evaluations:
            assert list(suite) == regimes, "Missing evaluation regime"
            for regime in regimes:
                rows = suite[regime]
                reference = grouped[METHODS[0]][0][regime]
                assert [row["trace_seed"] for row in rows] == reset_ids, "Unmatched trace seed bank"
                for row, baseline in zip(rows, reference, strict=True):
                    assert row["demand_units"] == baseline["demand_units"], "Demand changed across policies"
                    assert 0 <= row["lost_units"] <= row["demand_units"]
                    assert isclose(row["fill_rate"], 1 - row["lost_units"] / row["demand_units"], abs_tol=1e-9)
                    assert isclose(row["cost_per_day"], sum(row["cost_components_per_day"].values()), abs_tol=1e-9)

    means = {}
    for name, evaluations in grouped.items():
        by_regime = {regime: summarize_episodes([row for suite in evaluations for row in suite[regime]]) for regime in regimes}
        all_rows = [row for suite in evaluations for regime in regimes for row in suite[regime]]
        means[name] = {"per_regime": by_regime, "all_regimes": summarize_episodes(all_rows)}
    paired = {}
    for area, selected in [("all_regimes", regimes), *[(name, [name]) for name in regimes]]:
        values = {}
        for key in ("cost_per_day", "fill_rate", "worst_store_fill"):
            values[key] = paired_delta([
                fmean(row[key] for regime in selected for row in service[regime])
                - fmean(row[key] for regime in selected for row in unconstrained[regime])
                for service, unconstrained in zip(grouped["service_ppo"], grouped["ppo"], strict=True)
            ])
        paired[area] = values
    repeat_control = (raw["controls"]["lead_time_cost"]["coverage"]
                      == raw["controls"]["lead_time_service"]["coverage"])
    return {"target_fill_rate": protocol["fill_target"], "training_seeds": seed_ids,
            "identical_lead_aware_controls": repeat_control,
            "evaluation_episodes": sum(len(rows) for fit in grouped.values() for suite in fit for rows in suite.values()),
            "means": means, "service_ppo_minus_ppo": paired}


def draw(summary, figure):
    regimes = tuple(summary["means"][METHODS[0]]["per_regime"])
    x = np.arange(len(regimes))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2), layout="constrained")
    fig.suptitle("Inventory replenishment under demand and supplier shifts", fontsize=18, weight="bold", color="#1c3044")
    descriptions = (("Operating cost / day", "cost_per_day"), ("Unit fill rate", "fill_rate"),
                    ("Worst-store fill per trace", "worst_store_fill"))
    for ax, (title, key) in zip(axes, descriptions, strict=True):
        for method, color, label in zip(METHODS, COLORS, LABELS, strict=True):
            if summary["identical_lead_aware_controls"]:
                if method == "lead_time_service":
                    continue
                if method == "lead_time_cost":
                    label = "Lead-aware (both calibrations)"
            by_regime = summary["means"][method]["per_regime"]
            style = "o-" if method in LEARNED else "s--"
            ax.plot(x, [by_regime[regime][key] for regime in regimes], style,
                    linewidth=2.6 if method in LEARNED else 1.5, color=color, label=label, markersize=4)
        ax.set_title(title, loc="left", fontsize=13, weight="bold")
        ax.set_xticks(x, [REGIME_LABELS[regime] for regime in regimes], rotation=18, ha="right")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ec")
        ax.spines[["top", "right"]].set_visible(False)
        if key.endswith("fill") or key == "fill_rate":
            ax.set_ylim(0.45, 1.0)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if key == "fill_rate":
            ax.axhline(summary["target_fill_rate"], color="#667687", linestyle=":", linewidth=1.4, label="Training target")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(figure, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    summary = summarize(raw)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(summary, args.figure)
    print(f"Checked {summary['evaluation_episodes']:,} paired trace evaluations")


if __name__ == "__main__":
    main()
