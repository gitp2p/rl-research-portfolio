"""Collect and fingerprint a fixed log of synthetic scheduling decisions."""

from collections import Counter
from hashlib import sha256

import numpy as np

from environment import ACTION_COUNT, ClusterEnv, heuristic


LOGGER_NAMES = ("fifo", "deadline", "shortest")
LOGGER_PROBABILITIES = (0.70, 0.20, 0.10)
EXPLORATION_RATE = 0.06


def collect(episodes, horizon, seed_start, logger_seed):
    env = ClusterEnv("train", horizon)
    rng = np.random.default_rng(logger_seed)
    first_obs, _ = env.reset(seed_start)
    rows = episodes * horizon
    data = {
        "obs": np.empty((rows, first_obs.size), dtype=np.float32),
        "mask": np.empty((rows, ACTION_COUNT), dtype=np.bool_),
        "action": np.empty(rows, dtype=np.int64),
        "reward": np.empty(rows, dtype=np.float32),
        "next_obs": np.empty((rows, first_obs.size), dtype=np.float32),
        "next_mask": np.empty((rows, ACTION_COUNT), dtype=np.bool_),
        "done": np.empty(rows, dtype=np.bool_),
    }
    logger_counts = Counter()
    exploratory_steps = 0
    nonheuristic_steps = 0
    row = 0
    for episode in range(episodes):
        obs, mask = env.reset(seed_start + episode)
        logger = str(rng.choice(LOGGER_NAMES, p=LOGGER_PROBABILITIES))
        logger_counts[logger] += 1
        for tick in range(horizon):
            reference = heuristic(env, logger)
            action = reference
            if rng.random() < EXPLORATION_RATE:
                action = int(rng.choice(np.flatnonzero(mask)))
                exploratory_steps += 1
            nonheuristic_steps += action != reference
            if not mask[action]:
                raise RuntimeError("Logger chose an infeasible placement")
            # Copy observations before stepping, even if an environment reuses buffers.
            data["obs"][row] = obs
            data["mask"][row] = mask
            next_obs, next_mask, reward, done = env.step(action)
            if done != (tick == horizon - 1):
                raise RuntimeError("Unexpected episode boundary while collecting a fixed-horizon log")
            data["action"][row] = action
            data["reward"][row] = reward
            data["next_obs"][row] = next_obs
            data["next_mask"][row] = next_mask
            data["done"][row] = done
            obs, mask = next_obs, next_mask
            row += 1

    digest = sha256()
    for name, array in data.items():
        digest.update(f"{name}:{array.dtype.str}:{array.shape}\n".encode())
        digest.update(array.tobytes(order="C"))
    feasible = data["mask"].sum(axis=0)
    chosen = np.bincount(data["action"], minlength=ACTION_COUNT)
    audit = {
        "sha256": digest.hexdigest(),
        "transitions": rows,
        "episodes": episodes,
        "episode_seed_start": seed_start,
        "episode_seed_stop_exclusive": seed_start + episodes,
        "logger_seed": logger_seed,
        "logger_episode_counts": dict(sorted(logger_counts.items())),
        "logging_exploration_probability": EXPLORATION_RATE,
        "exploratory_draws": exploratory_steps,
        "actions_different_from_logger": nonheuristic_steps,
        "observation_features": int(first_obs.size),
        "action_coverage": [
            {"action": index, "legal_rows": int(legal), "chosen_rows": int(count),
             "chosen_when_legal": float(count / legal) if legal else None}
            for index, (legal, count) in enumerate(zip(feasible, chosen, strict=True))
        ],
    }
    for array in data.values():
        array.setflags(write=False)
    return data, audit
