"""Compare logged-data learners and matched online controls in a synthetic cluster."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import multiprocessing
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from dataset import collect
from evaluation import evaluate
from learning import fit_offline, fit_online, make_policy


REGIMES = ("nominal", "burst", "memory", "mixed")
CONTROLS = ("fifo", "deadline", "shortest", "random")
METHODS = ("bc", "dqn", "cql", "cql_online", "cql_online_replay_free", "online_scratch")


@dataclass(frozen=True)
class Protocol:
    horizon: int
    log_episodes: int
    log_seed_start: int
    logger_seed: int
    evaluation_episodes: int
    evaluation_seed_start: int
    training_seeds: tuple[int, ...]
    offline_updates: int
    online_transitions: int
    cql_alpha: float = 0.5
    offline_replay_fraction: float = 0.5


PROTOCOLS = {
    "pilot": Protocol(128, 24, 20_000, 70, 3, 60_000, (7,), 128, 512),
    "full": Protocol(128, 256, 40_000, 170, 24, 80_000, (11, 22, 33, 44, 55, 66), 1600, 8192),
}


def evaluate_run(policy, config):
    start = config.evaluation_seed_start
    seeds = range(start, start + config.evaluation_episodes)
    return evaluate(policy, config.horizon, seeds, REGIMES)


def fit_pair(seed, config, data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs = []
    run_start = perf_counter()

    def record(method, model, history, started):
        fit_seconds = round(perf_counter() - started, 3)
        runs.append({"method": method, "seed": seed, "fit_seconds": fit_seconds,
                     "history": history, "evaluation": evaluate_run(make_policy(model), config)})

    for method, learner in (("bc", "bc"), ("dqn", "ddqn"), ("cql", "cql")):
        started = perf_counter()
        model, history = fit_offline(
            data, learner, seed, config.offline_updates, cql_alpha=config.cql_alpha
        )
        record(method, model, history, started)
        if method == "cql":
            conservative_checkpoint = model

    # Each warm-start arm clones the same offline CQL checkpoint.
    online_arms = (
        ("cql_online", conservative_checkpoint, data, config.offline_replay_fraction),
        ("cql_online_replay_free", conservative_checkpoint, None, 0.0),
        ("online_scratch", None, None, 0.0),
    )
    for method, checkpoint, log, replay_fraction in online_arms:
        started = perf_counter()
        model, history = fit_online(
            checkpoint, log, seed, config.online_transitions, regime="train",
            horizon=config.horizon, offline_fraction=replay_fraction,
        )
        record(method, model, history, started)

    print(f"Seed {seed}: {len(runs)} arms in {perf_counter() - run_start:.1f}s", flush=True)
    return runs


def run(config, profile, workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    data, audit = collect(config.log_episodes, config.horizon, config.log_seed_start, config.logger_seed)
    print(f"Collected {audit['transitions']:,} logged transitions ({audit['sha256'][:12]})", flush=True)
    controls = {name: evaluate_run(name, config) for name in CONTROLS}
    if workers == 1:
        runs = [item for seed in config.training_seeds for item in fit_pair(seed, config, data)]
    else:
        runs = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(fit_pair, seed, config, data) for seed in config.training_seeds]
            for job in as_completed(jobs):
                runs.extend(job.result())
    runs.sort(key=lambda arm: (arm["seed"], METHODS.index(arm["method"])))
    return {
        "schema_version": 1,
        "config": {**asdict(config), "profile": profile, "regimes": REGIMES, "methods": METHODS,
                   "workers": workers, "wall_seconds": round(perf_counter() - started, 3)},
        "system": {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "os": platform.system(), "architecture": platform.machine(),
                   "device": "cpu"},
        "dataset": audit,
        "controls": controls,
        "runs": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROTOCOLS, default="full")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("use a new output filename in an existing directory")
    result = run(PROTOCOLS[args.profile], args.profile, args.workers)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
