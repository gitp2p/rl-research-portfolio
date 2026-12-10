"""Compare automatic curriculum teachers under a fixed SARSA transition budget."""

from argparse import ArgumentParser
from collections import deque
from datetime import datetime, timezone
from json import dump
from pathlib import Path
from platform import python_version
from random import Random
from statistics import mean, pstdev
from time import perf_counter

from maze import (
    BARRIER_SHIFT,
    DIFFICULTY,
    HORIZON,
    build_bank,
    coordinates,
    fingerprint,
)

METHODS = ("uniform", "ordered", "competence", "learning_progress")
BANK_SPECS = {
    "train": (7110, 64, "random"),
    "dev": (7111, 16, "random"),
    "heldout": (7112, 64, "random"),
    "barrier_shift": (7113, 64, BARRIER_SHIFT),
}
DEFAULT_STEPS = 48_000
DEFAULT_SEEDS = 10
GAMMA = 0.97
ALPHA = 0.09
STEP_COST = -0.01
GOAL_REWARD = 1.0
CHECKPOINTS = 6
TEACHER_WINDOW = 12
TEACHER_FLOOR = 0.25
FRONTIER_TARGET = 0.55
BOOTSTRAPS = 5_000
EVAL_SEED = 852_003


class Teacher:
    def __init__(self, method, rng):
        self.method = method
        self.rng = rng
        self.history = [deque(maxlen=2 * TEACHER_WINDOW) for _ in DIFFICULTY]

    def select(self, steps, budget):
        bins = len(self.history)
        if self.method == "uniform":
            return self.rng.randrange(bins)
        if self.method == "ordered":
            if self.rng.random() < TEACHER_FLOOR:
                return self.rng.randrange(bins)
            return min(bins - 1, bins * steps // budget)
        if self.rng.random() < TEACHER_FLOOR:
            return self.rng.randrange(bins)

        scores = []
        for observations in self.history:
            history = list(observations)
            recent = history[-TEACHER_WINDOW:]
            earlier = history[:-TEACHER_WINDOW]
            # A small prior permits sampling a bin before its first observed result.
            recent_mean = (sum(recent) + 2.0 * FRONTIER_TARGET) / (len(recent) + 2.0)
            competence = max(0.0, 1.0 - abs(recent_mean - FRONTIER_TARGET) / FRONTIER_TARGET)
            progress = max(0.0, mean(recent) - mean(earlier)) if earlier else 0.0
            score = competence
            if self.method == "learning_progress":
                score = competence + 1.5 * progress
            scores.append(max(0.025, score) ** 2)
        return self.rng.choices(range(bins), scores, k=1)[0]

    def observe(self, bin_index, success):
        self.history[bin_index].append(int(success))


def action_value(action, weights):
    return sum(weights[tile] for tile in action.tiles)


def random_argmax(scores, rng):
    best = max(scores)
    return rng.choice([index for index, score in enumerate(scores) if score == best])


def select_action(actions, weights, epsilon, rng):
    if epsilon and rng.random() < epsilon:
        return rng.choice(actions)
    values = [action_value(action, weights) for action in actions]
    return actions[random_argmax(values, rng)]


def episode_score(task, weights, policy, rng):
    cell = task.start
    goal_x, goal_y = coordinates(task.goal)
    if policy == "oracle":
        return task.optimal_steps
    for step in range(1, HORIZON + 1):
        options = task.actions[cell]
        if policy == "random":
            action = rng.choice(options)
        elif policy == "manhattan":
            scores = []
            for option in options:
                x, y = coordinates(option.destination)
                scores.append(-abs(x - goal_x) - abs(y - goal_y))
            action = options[random_argmax(scores, rng)]
        else:
            action = select_action(options, weights, 0.0, rng)
        cell = action.destination
        if cell == task.goal:
            return step
    return None


def evaluate(bank, weights=None, policy="learned"):
    summaries = []
    # Identical per-task random streams across policies for evaluation tie breaks.
    for difficulty, bucket in enumerate(bank):
        successes = 0
        spl = 0.0
        for index, task in enumerate(bucket):
            rng = Random(EVAL_SEED + 1_000 * difficulty + index)
            steps = episode_score(task, weights, policy, rng)
            if steps is not None:
                successes += 1
                spl += task.optimal_steps / max(steps, task.optimal_steps)
        summaries.append(
            {"success": successes / len(bucket), "spl": spl / len(bucket)}
        )
    return {
        "success": mean(row["success"] for row in summaries),
        "spl": mean(row["spl"] for row in summaries),
        "by_bin": summaries,
    }


def exploration(steps, budget):
    return 0.30 - 0.22 * steps / budget


def train(method, seed, budget, banks, feature_count):
    teacher = Teacher(method, Random(seed * 10 + 1))
    task_rng = Random(seed * 10 + 2)
    learner_rng = Random(seed * 10 + 3)
    weights = [0.0] * feature_count
    checkpoints = [budget * i // CHECKPOINTS for i in range(1, CHECKPOINTS + 1)]
    dev_curve = [{"steps": 0, **evaluate(banks["dev"], weights)}]
    start_counts = [0] * len(DIFFICULTY)
    transition_counts = [0] * len(DIFFICULTY)
    steps = 0
    while steps < budget:
        bin_index = teacher.select(steps, budget)
        task = task_rng.choice(banks["train"][bin_index])
        start_counts[bin_index] += 1
        cell = task.start
        action = select_action(task.actions[cell], weights, exploration(steps, budget), learner_rng)
        for elapsed in range(1, HORIZON + 1):
            cell = action.destination
            steps += 1
            transition_counts[bin_index] += 1
            success = cell == task.goal
            target = GOAL_REWARD if success else STEP_COST
            next_action = None
            if not success:
                next_action = select_action(
                    task.actions[cell], weights, exploration(steps, budget), learner_rng
                )
                # A timeout truncates the rollout. Only arrival at the goal terminates the MDP.
                target += GAMMA * action_value(next_action, weights)
            update = ALPHA * (target - action_value(action, weights)) / len(action.tiles)
            for tile in action.tiles:
                weights[tile] += update
            if steps in checkpoints:
                dev_curve.append({"steps": steps, **evaluate(banks["dev"], weights)})
            if success or elapsed == HORIZON:
                teacher.observe(bin_index, success)
                break
            if steps == budget:
                break
            action = next_action

    auc = sum(
        (left["success"] + right["success"]) / 2 * (right["steps"] - left["steps"]) / budget
        for left, right in zip(dev_curve, dev_curve[1:])
    )
    return {
        "seed": seed,
        "starts_by_bin": start_counts,
        "transitions_by_bin": transition_counts,
        "dev_curve": dev_curve,
        "dev_success_auc": auc,
        "heldout": evaluate(banks["heldout"], weights),
        "barrier_shift": evaluate(banks["barrier_shift"], weights),
    }


def paired_interval(differences):
    rng = Random(62_873)
    count = len(differences)
    distribution = sorted(
        mean(rng.choices(differences, k=count)) for _ in range(BOOTSTRAPS)
    )
    return [distribution[int(0.025 * BOOTSTRAPS)], distribution[int(0.975 * BOOTSTRAPS)]]


def summarize(runs):
    results = {}
    for method, entries in runs.items():
        metrics = {
            "dev_success_auc": [row["dev_success_auc"] for row in entries],
            **{
                f"{split}_{metric}": [row[split][metric] for row in entries]
                for split in ("heldout", "barrier_shift")
                for metric in ("success", "spl")
            },
        }
        results[method] = {
            label: {"mean": mean(values), "seed_sd": pstdev(values)}
            for label, values in metrics.items()
        }
    comparisons = {}
    for method, comparator in (
        ("ordered", "uniform"),
        ("competence", "uniform"),
        ("learning_progress", "uniform"),
        ("learning_progress", "competence"),
    ):
        comparator_key = f"{method}_minus_{comparator}"
        comparisons[comparator_key] = {}
        for split in ("heldout", "barrier_shift"):
            differences = [
                first[split]["success"] - second[split]["success"]
                for first, second in zip(runs[method], runs[comparator])
            ]
            comparisons[comparator_key][split] = {
                "mean_success_difference": mean(differences),
                "paired_bootstrap_95": paired_interval(differences),
            }
    return results, comparisons


def run(steps, seed_count):
    started = perf_counter()
    tile_ids, seen_layouts, banks = {}, set(), {}
    for name, (seed, tasks_per_bin, geometry) in BANK_SPECS.items():
        banks[name] = build_bank(
            seed, tasks_per_bin, tile_ids, seen_layouts, geometry, extend_tiles=name == "train"
        )
    runs = {method: [] for method in METHODS}
    for seed in range(seed_count):
        for method in METHODS:
            runs[method].append(train(method, seed, steps, banks, len(tile_ids)))
        print(f"Finished seed {seed + 1}/{seed_count}", flush=True)
    results, comparisons = summarize(runs)
    references = {
        policy: {
            split: evaluate(banks[split], policy=policy)
            for split in ("heldout", "barrier_shift")
        }
        for policy in ("random", "manhattan", "oracle")
    }
    return {
        "schema_version": 1,
        "utc_run_date": datetime.now(timezone.utc).date().isoformat(),
        "python": python_version(),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "steps_per_run": steps,
        "training_tile_count": len(tile_ids),
        "seeds": list(range(seed_count)),
        "horizon": HORIZON,
        "distance_bands": DIFFICULTY,
        "banks": {
            name: {
                "seed": BANK_SPECS[name][0],
                "tasks": sum(map(len, bank)),
                "sha256": fingerprint(bank),
            }
            for name, bank in banks.items()
        },
        "references": references,
        "summary": results,
        "comparisons": comparisons,
        "runs": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=Path("run.json"))
    args = parser.parse_args()
    if args.steps < CHECKPOINTS or args.seeds < 2:
        parser.error(f"use at least {CHECKPOINTS} steps and 2 seeds")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    result = run(args.steps, args.seeds)
    # Exclusive creation also protects an existing result if two runs finish together.
    with args.output.open("x", encoding="utf-8") as output:
        dump(result, output, indent=2)
        output.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
