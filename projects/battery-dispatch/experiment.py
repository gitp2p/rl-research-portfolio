"""Run paired masked Double DQN training and fixed battery-dispatch benchmarks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from math import isclose, isfinite
import multiprocessing
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from environment import DispatchEnv, heuristic, oracle
from learning import Training, greedy, train


HORIZON = 48
TRAINING_REGIMES = {
    "nominal": ("train",),
    "randomized": ("train", "train_peak", "train_solar", "train_tariff"),
}
EVALUATION_REGIMES = ("nominal", "peak_shift", "solar_shift", "tariff_shift")
CONTROLS = ("idle", "arbitrage", "peak_shaving", "oracle")
PEAK_TARGETS = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5)
PROFILES = {
    "pilot": (replace(Training(), updates=64), (7,), tuple(range(60_000, 60_003))),
    "full": (Training(), (11, 22, 33, 44, 55, 66), tuple(range(83_000, 83_024))),
}


def evaluate(policy, evaluation_seeds, regimes=EVALUATION_REGIMES, *, peak_target=11.5):
    """Match every policy on the same exogenous trace within each regime."""
    results = {}
    for regime in regimes:
        env = DispatchEnv(regime, horizon=HORIZON)
        episodes = []
        for seed in evaluation_seeds:
            observation, legal = env.reset(seed=seed)
            if policy == "oracle":
                optimum = oracle(env)
                actions = optimum["actions"]
                if len(actions) != HORIZON:
                    raise RuntimeError("Oracle did not return one feasible action per interval")
            episode_return = 0.0
            for interval in range(HORIZON):
                if policy == "oracle":
                    action = int(actions[interval])
                elif isinstance(policy, str):
                    action = int(heuristic(env, policy, peak_target_kw=peak_target))
                else:
                    action = int(greedy(policy, observation[None, :], legal[None, :])[0])
                if not 0 <= action < len(legal) or not legal[action]:
                    raise RuntimeError(f"Infeasible action {action} on {regime} trace {seed} interval {interval}")
                observation, legal, reward, done = env.step(action)
                episode_return += float(reward)
                if done != (interval == HORIZON - 1):
                    raise RuntimeError("Evaluation ended at an unexpected interval")

            metrics = {key: value if isinstance(value, bool) else float(value)
                       for key, value in env.metrics().items()}
            if not all(isfinite(value) for value in metrics.values()):
                raise RuntimeError("A battery dispatch metric is nonfinite")
            if not metrics["terminal_soc_ok"]:
                raise RuntimeError("Battery did not return to its initial state of charge")
            if not isclose(episode_return, -metrics["total_cost"], rel_tol=1e-9, abs_tol=1e-8):
                raise RuntimeError("Cumulative reward did not reconcile to the bill")
            if policy == "oracle" and not isclose(
                metrics["total_cost"], optimum["total_cost"], rel_tol=1e-9, abs_tol=1e-8
            ):
                raise RuntimeError("Oracle schedule did not reproduce the dynamic program's optimal bill")
            episodes.append({**metrics, "seed": seed, "intervals": HORIZON, "return": episode_return})
        results[regime] = episodes
    return results


def calibrate_peak_shaving(seeds):
    """Use a separate validation bank from the four training-only domains."""
    regimes = TRAINING_REGIMES["randomized"]
    candidates = []
    for target in PEAK_TARGETS:
        outcomes = evaluate("peak_shaving", seeds, regimes, peak_target=target)
        candidates.append({"target_kw": target, "mean_cost": mean(
            episode["total_cost"] for rows in outcomes.values() for episode in rows
        )})
    best = min(candidates, key=lambda row: (row["mean_cost"], row["target_kw"]))
    return {"regimes": regimes, "seeds": seeds, "candidates": candidates,
            "selected_target_kw": best["target_kw"]}


def fit_pair(seed, training, evaluation_seeds):
    runs = []
    for method, regimes in TRAINING_REGIMES.items():
        started = perf_counter()
        model, history = train(seed, HORIZON, regimes, training)
        fit_seconds = round(perf_counter() - started, 3)
        evaluation = evaluate(model, evaluation_seeds)
        bills = ", ".join(f"{regime} {mean(row['total_cost'] for row in rows):.2f}"
                          for regime, rows in evaluation.items())
        print(f"Seed {seed}, {method}: {fit_seconds:.1f}s ({bills})", flush=True)
        runs.append({"method": method, "seed": seed, "fit_seconds": fit_seconds,
                     "history": history, "evaluation": evaluation})
    return runs


def audit_oracle(runs, controls):
    optima = controls["oracle"]
    bills = [run["evaluation"] for run in runs]
    bills.extend(results for kind, results in controls.items() if kind != "oracle")
    for policy in bills:
        for regime in EVALUATION_REGIMES:
            for result, optimum in zip(policy[regime], optima[regime], strict=True):
                if result["seed"] != optimum["seed"]:
                    raise RuntimeError("Evaluation traces are not paired")
                if result["total_cost"] < optimum["total_cost"] - 1e-7:
                    raise RuntimeError("A causal policy is below the exact cost bound")


def run(profile, workers):
    configure_started = perf_counter()
    training, training_seeds, evaluation_seeds = PROFILES[profile]
    calibration_seeds = tuple(range(61_000, 61_003) if profile == "pilot" else range(71_000, 71_012))
    calibration = calibrate_peak_shaving(calibration_seeds)
    peak_target = calibration["selected_target_kw"]
    print(f"Calibrated peak target at {peak_target:.1f} kW on training-domain validation traces", flush=True)
    controls = {}
    for name in CONTROLS:
        controls[name] = evaluate(name, evaluation_seeds, peak_target=peak_target)
        print(f"Evaluated {name} on {len(evaluation_seeds) * len(EVALUATION_REGIMES)} traces", flush=True)

    if workers == 1:
        runs = [row for seed in training_seeds for row in fit_pair(seed, training, evaluation_seeds)]
    else:
        runs = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(fit_pair, seed, training, evaluation_seeds) for seed in training_seeds]
            for job in as_completed(jobs):
                runs.extend(job.result())

    runs.sort(key=lambda row: (row["seed"], row["method"]))
    audit_oracle(runs, controls)
    return {
        "schema_version": 1,
        "config": {
            "profile": profile, "horizon": HORIZON, "training_seeds": training_seeds,
            "evaluation_seeds": evaluation_seeds, "training_regimes": TRAINING_REGIMES,
            "evaluation_regimes": EVALUATION_REGIMES, "workers": workers,
            "peak_shaving_calibration": calibration,
            "wall_seconds": round(perf_counter() - configure_started, 3), **training.as_dict(),
        },
        "system": {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "os": platform.system(),
                   "architecture": platform.machine(), "device": "cpu"},
        "controls": controls,
        "runs": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="full")
    parser.add_argument("--workers", choices=range(1, 5), type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output filename in an existing directory.")
    result = run(args.profile, args.workers)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
