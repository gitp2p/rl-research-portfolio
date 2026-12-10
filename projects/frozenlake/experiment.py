"""Compare tabular Q-learning with a fixed shortest-path policy on slippery FrozenLake."""

import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path
import random
from statistics import fmean

import gymnasium as gym
import numpy as np


TRAIN_SEEDS = range(10)
CHECKPOINTS = (0, 500, 2_000, 5_000, 9_000, 12_000)
FINAL_EPISODES = 500
CHECKPOINT_EPISODES = 200
GAMMA = 0.99
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def frozen_lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)


def shortest_path_policy(tiles):
    """Plan once on the map using intended moves and safe cells."""
    rows, columns = tiles.shape
    cells = {tuple(cell) for cell in np.argwhere(tiles != b"H")}
    goal = tuple(np.argwhere(tiles == b"G")[0])
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        row, column = cell = queue.popleft()
        for dr, dc in DIRECTIONS:
            neighbor = (row + dr, column + dc)
            if neighbor in cells and neighbor not in distance:
                distance[neighbor] = distance[cell] + 1
                queue.append(neighbor)

    policy = [0] * (rows * columns)
    for row, column in distance:
        if (row, column) == goal:
            continue
        for action, (dr, dc) in enumerate(DIRECTIONS):
            if distance.get((row + dr, column + dc)) == distance[(row, column)] - 1:
                policy[row * columns + column] = action
                break
    return policy


def exact_goal_rate(transitions, horizon, fixed_policy=None):
    """Backward induction for a fixed policy or a model-based optimum."""
    values = [0.0] * len(transitions)
    for _ in range(horizon):
        next_values = []
        for state, actions in transitions.items():
            choices = actions.values() if fixed_policy is None else [actions[fixed_policy[state]]]
            value = max(
                sum(prob * (reward if done else values[next_state]) for prob, next_state, reward, done in outcomes)
                for outcomes in choices
            )
            next_values.append(value)
        values = next_values
    return values[0]


def rollout(env, actions, episode_seeds):
    outcomes = {"goal": 0, "hole": 0, "timeout": 0}
    steps = 0
    for seed in episode_seeds:
        state, _ = env.reset(seed=seed)
        while True:
            state, reward, terminated, truncated, _ = env.step(actions[state])
            steps += 1
            if terminated or truncated:
                outcome = "goal" if reward == 1 else "hole" if terminated else "timeout"
                outcomes[outcome] += 1
                break
    return {**outcomes, "goal_rate": outcomes["goal"] / len(episode_seeds), "mean_steps": steps / len(episode_seeds)}


def greedy(values):
    return [row.index(max(row)) for row in values]


def train(training_env, evaluation_env, seed):
    explore = random.Random(100 + seed)
    state_count = training_env.observation_space.n
    action_count = training_env.action_space.n
    values = [[0.0] * action_count for _ in range(state_count)]
    visits = [[0] * action_count for _ in range(state_count)]
    checkpoint_seeds = range(100_000 + seed * 1_000, 100_000 + seed * 1_000 + CHECKPOINT_EPISODES)
    checkpoint_rollout = partial(rollout, evaluation_env, episode_seeds=checkpoint_seeds)
    curve = [{"episode": 0, "goal_rate": checkpoint_rollout(greedy(values))["goal_rate"]}]
    for episode in range(1, CHECKPOINTS[-1] + 1):
        state, _ = training_env.reset(seed=1_000 + seed if episode == 1 else None)
        epsilon = max(0.05, 0.85 - 0.8 * (episode - 1) / 9_000)
        while True:
            if explore.random() < epsilon:
                action = explore.randrange(action_count)
            else:
                best = max(values[state])
                action = explore.choice([action for action, value in enumerate(values[state]) if value == best])
            next_state, reward, terminated, truncated, _ = training_env.step(action)
            visits[state][action] += 1
            rate = 0.3 / (1 + visits[state][action] / 160) ** 0.55
            target = reward if terminated else reward + GAMMA * max(values[next_state])
            values[state][action] += rate * (target - values[state][action])
            state = next_state
            if terminated or truncated:
                break
        if episode in CHECKPOINTS:
            curve.append({"episode": episode, "goal_rate": checkpoint_rollout(greedy(values))["goal_rate"]})
    return greedy(values), curve


def paired_bootstrap(deltas):
    rng = random.Random(8_236)
    estimates = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10_000))
    return [estimates[250], estimates[9749]]


def run():
    training_env, evaluation_env = frozen_lake(), frozen_lake()
    try:
        baseline = shortest_path_policy(evaluation_env.unwrapped.desc)
        transitions = evaluation_env.unwrapped.P
        horizon = evaluation_env.spec.max_episode_steps
        rows = []
        for seed in TRAIN_SEEDS:
            policy, curve = train(training_env, evaluation_env, seed)
            start = 1_000_000 + seed * FINAL_EPISODES
            final_seeds = range(start, start + FINAL_EPISODES)
            rows.append({
                "training_seed": seed,
                "shortest_path": rollout(evaluation_env, baseline, final_seeds),
                "q_learning": rollout(evaluation_env, policy, final_seeds),
                "exact_q_learning_goal_rate": exact_goal_rate(transitions, horizon, policy),
                "checkpoint_curve": curve,
                "learned_actions": policy,
            })
        rates = {
            name: fmean(row[name]["goal_rate"] for row in rows)
            for name in ("shortest_path", "q_learning")
        }
        deltas = [row["q_learning"]["goal_rate"] - row["shortest_path"]["goal_rate"] for row in rows]
        return {
            "environment": "Gymnasium FrozenLake-v1, slippery 4x4",
            "gymnasium_version": gym.__version__,
            "numpy_version": np.__version__,
            "training_runs": len(rows),
            "training_episodes_per_run": CHECKPOINTS[-1],
            "final_evaluation_episodes_per_run_per_policy": FINAL_EPISODES,
            "mean_goal_rates": rates,
            "mean_paired_gain": fmean(deltas),
            "paired_seed_bootstrap_95_percent_ci": paired_bootstrap(deltas),
            "seeds_beating_baseline": sum(delta > 0 for delta in deltas),
            "exact_shortest_path_goal_rate": exact_goal_rate(transitions, horizon, baseline),
            "exact_q_learning_mean_goal_rate": fmean(row["exact_q_learning_goal_rate"] for row in rows),
            "exact_finite_horizon_optimal_goal_rate": exact_goal_rate(transitions, horizon),
            "fixed_baseline_actions": baseline,
            "per_seed": rows,
        }
    finally:
        training_env.close()
        evaluation_env.close()


def plot(result, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    rows = result["per_seed"]
    episodes = [item["episode"] for item in rows[0]["checkpoint_curve"]]
    curves = [[item["goal_rate"] for item in row["checkpoint_curve"]] for row in rows]
    for curve in curves:
        ax.plot(episodes, curve, color="#83ADD2", alpha=0.35, linewidth=1)
    ax.plot(episodes, [fmean(values) for values in zip(*curves)], "o-", color="#143B62", label="Q-learning mean (10 seeds)")
    ax.axhline(result["exact_shortest_path_goal_rate"], linestyle="--", color="#A7591B", label="Fixed shortest-path policy")
    ax.axhline(result["exact_finite_horizon_optimal_goal_rate"], linestyle=":", color="#287050", label="Model-based optimum")
    ax.set(title="Learning to reach the goal on slippery FrozenLake", xlabel="Training episodes per seed", ylabel="Checkpoint goal rate", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.7)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), frameon=False)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional learning curve PNG")
    args = parser.parse_args()
    result = run()
    if args.plot:
        plot(result, args.plot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
