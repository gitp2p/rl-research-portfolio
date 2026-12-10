"""Evaluate learned schedulers and fixed heuristics on frozen job traces."""

from collections.abc import Callable, Iterable, Mapping
from math import isfinite
from numbers import Integral
from operator import index

import numpy as np
from numpy.typing import NDArray

from environment import ClusterEnv, heuristic

WORKLOADS = ("nominal", "burst", "memory", "mixed")
HeuristicOrPolicy = str | Callable[[NDArray[np.float32], NDArray[np.bool_]], int]


def evaluate(
    policy: HeuristicOrPolicy,
    horizon: int,
    seeds: Iterable[int] | Mapping[str, Iterable[int]],
    regimes: Iterable[str] = WORKLOADS,
) -> dict[str, list[dict[str, int | float]]]:
    """Run one fixed-horizon episode per reset seed, with no policy updates.

    An iterable of seeds reuses the same seed IDs in all regimes. A mapping
    allows distinct reset seed banks by regime. All comparisons must reuse
    the selected banks exactly so each method faces the same offered jobs.
    """
    if horizon <= 0:
        raise ValueError("Evaluation horizon must be positive")
    regime_order = tuple(regimes)
    if not regime_order or len(regime_order) != len(set(regime_order)):
        raise ValueError("Evaluation regimes must be nonempty and unique")
    if isinstance(seeds, Mapping):
        seed_banks = {regime: tuple(index(seed) for seed in seeds[regime]) for regime in regime_order}
    else:
        bank = tuple(index(seed) for seed in seeds)
        seed_banks = {regime: bank for regime in regime_order}

    results = {}
    for regime, bank in seed_banks.items():
        if not bank or len(bank) != len(set(bank)):
            raise ValueError(f"Reset seeds for {regime} must be nonempty and unique")
        env = ClusterEnv(regime, horizon=horizon)
        episodes = []
        for seed in bank:
            observation, mask = env.reset(seed)
            total_reward = 0.0
            for tick in range(1, horizon + 1):
                action = heuristic(env, policy) if isinstance(policy, str) else policy(observation, mask)
                action = index(action)
                if not 0 <= action < len(mask) or not mask[action]:
                    raise ValueError(f"Policy chose infeasible action {action} in {regime}, seed {seed}, tick {tick}")
                observation, mask, reward, done = env.step(action)
                total_reward += float(reward)
                if done:
                    break
            if not done or tick != horizon:
                raise RuntimeError(f"Expected {horizon} ticks in {regime}, seed {seed}, got {tick}")
            metrics = env.metrics()
            if not isfinite(total_reward) or any(not isfinite(value) for value in metrics.values()):
                raise ValueError(f"Nonfinite evaluation metric in {regime}, seed {seed}")
            episodes.append({
                **{key: int(value) if isinstance(value, Integral) else float(value) for key, value in metrics.items()},
                "seed": seed,
                "steps": tick,
                "return": total_reward,
            })
        results[regime] = episodes
    return results
