"""Train matched PPO agents and evaluate on frozen retail replenishment traces."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
import json
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from environment import BASE_LEAD, COVERAGE, DAYS, FILL_TARGET, Inventory, OBSERVATIONS, REGIMES, STORES


@dataclass(frozen=True)
class Protocol:
    seed_ids: tuple[int, ...]
    updates: int
    rollout_traces: int
    calibration_seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    policy_clip: float = 0.18


FULL = Protocol((31, 37, 41, 43, 47), 84, 32, tuple(range(70_000, 70_048)), tuple(range(90_000, 90_064)))
PILOT = Protocol((7,), 3, 8, tuple(range(60_000, 60_008)), tuple(range(80_000, 80_008)), 2, 128)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(OBSERVATIONS, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh())
        self.actor = nn.Linear(96, STORES * len(COVERAGE))
        self.critic = nn.Linear(96, 2)
        for module in self.encoder:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor.weight, 0.02)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, 1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observation):
        state = self.encoder(observation)
        logits = self.actor(state).reshape(-1, STORES, len(COVERAGE))
        return logits, self.critic(state)


@torch.no_grad()
def rollout(model, simulator, protocol):
    obs = torch.from_numpy(simulator.observe())
    observations, actions, log_probs, values, rewards = [], [], [], [], []
    total_cost = 0.0
    unmet_units = 0.0
    for _ in range(DAYS):
        logits, value = model(obs)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        next_obs, cost, service_residual = simulator.step(COVERAGE[action.numpy()])
        observations.append(obs)
        actions.append(action)
        log_probs.append(distribution.log_prob(action).sum(dim=1))
        values.append(value)
        rewards.append(torch.from_numpy(np.stack((-cost / 30, -service_residual / 10), axis=1).astype(np.float32)))
        obs = torch.from_numpy(next_obs)
        total_cost += float(cost.mean())
        unmet_units += float(service_residual.mean())

    value_tensor = torch.stack(values)
    reward_tensor = torch.stack(rewards)
    advantages = torch.empty_like(value_tensor)
    next_value = torch.zeros_like(value_tensor[0])
    trace = torch.zeros_like(next_value)
    for step in reversed(range(DAYS)):
        trace = reward_tensor[step] + protocol.gamma * next_value - value_tensor[step] + protocol.gamma * protocol.gae_lambda * trace
        advantages[step] = trace
        next_value = value_tensor[step]
    batch = (torch.cat(observations), torch.cat(actions), torch.cat(log_probs),
             advantages.flatten(0, 1), (advantages + value_tensor).flatten(0, 1))
    return batch, total_cost / DAYS, unmet_units / DAYS


def update_policy(model, optimizer, batch, multiplier, protocol):
    observations, actions, old_log_probs, advantages, returns = batch
    # Keep both advantages on their physical reward scales before applying the dual weight.
    combined_adv = advantages[:, 0] + multiplier * advantages[:, 1]
    combined_adv = (combined_adv - combined_adv.mean()) / (combined_adv.std(unbiased=False) + 1e-8)
    for _ in range(protocol.epochs):
        for i in torch.randperm(len(observations)).split(protocol.batch_size):
            logits, values = model(observations[i])
            distribution = Categorical(logits=logits)
            ratios = (distribution.log_prob(actions[i]).sum(dim=1) - old_log_probs[i]).exp()
            bounded = ratios.clamp(1 - protocol.policy_clip, 1 + protocol.policy_clip)
            objective = torch.minimum(ratios * combined_adv[i], bounded * combined_adv[i]).mean()
            critic_loss = (values - returns[i]).square().mean()
            loss = -objective + 0.5 * critic_loss - 0.01 * distribution.entropy().sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def train(seed, constrained, protocol):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    multiplier = 0.0
    history = []
    for update in range(protocol.updates):
        seed_start = 1_000_000 + seed * 100_000 + update * protocol.rollout_traces
        env = Inventory(range(seed_start, seed_start + protocol.rollout_traces), "nominal")
        batch, cost, residual = rollout(model, env, protocol)
        update_policy(model, optimizer, batch, multiplier, protocol)
        if constrained:
            multiplier = float(np.clip(multiplier + 0.35 * residual / 10, 0, 6))
        history.append({"update": update + 1, "cost_per_day": cost,
                        "service_residual_units_per_day": residual, "multiplier": multiplier})
    return model.eval(), history


@torch.inference_mode()
def evaluate(policy, seeds, regime):
    env = Inventory(seeds, regime)
    for _ in range(DAYS):
        if isinstance(policy, ActorCritic):
            logits, _ = policy(torch.from_numpy(env.observe()))
            coverage = COVERAGE[logits.argmax(dim=-1).numpy()]
        else:
            coverage = np.broadcast_to(np.asarray(policy, dtype=np.float32), (env.size, STORES))
        env.step(coverage)
    return env.metrics()


def calibrate(protocol):
    grids = {
        "base_stock": [float(value) for value in np.arange(1.5, 6.51, 0.25)],
        "lead_time": [(BASE_LEAD + value).tolist() for value in np.arange(0.25, 4.26, 0.25)],
    }
    calibration = {}
    policies = {}
    for family, grid in grids.items():
        candidates = []
        for coverage in grid:
            rows = evaluate(coverage, protocol.calibration_seeds, "nominal")
            candidates.append({"coverage": coverage,
                               "cost_per_day": float(np.mean([row["cost_per_day"] for row in rows])),
                               "fill_rate": float(np.mean([row["fill_rate"] for row in rows]))})
        calibration[family] = candidates
        cost = min(candidates, key=lambda row: row["cost_per_day"])
        eligible = [row for row in candidates if row["fill_rate"] >= FILL_TARGET]
        service = min(eligible, key=lambda row: row["cost_per_day"]) if eligible else max(candidates, key=lambda row: row["fill_rate"])
        policies[f"{family}_cost"] = cost["coverage"]
        policies[f"{family}_service"] = service["coverage"]
    return calibration, policies


def run_pair(seed, protocol):
    started = perf_counter()
    results = []
    for method in ("ppo", "service_ppo"):
        model, history = train(seed, method == "service_ppo", protocol)
        results.append({"method": method, "training_seed": seed, "history": history,
                        "evaluations": {regime: evaluate(model, protocol.heldout_seeds, regime) for regime in REGIMES}})
    print(f"Finished paired training seed {seed} in {perf_counter() - started:.1f}s", flush=True)
    return results


def run(protocol, workers, profile):
    torch.set_num_threads(1)
    started = perf_counter()
    calibration, policies = calibrate(protocol)
    controls = {method: {"coverage": coverage, "evaluations": {
        regime: evaluate(coverage, protocol.heldout_seeds, regime) for regime in REGIMES}}
        for method, coverage in policies.items()}
    print(f"Frozen tuned controls: {policies}", flush=True)
    if workers == 1:
        runs = [item for seed in protocol.seed_ids for item in run_pair(seed, protocol)]
    else:
        runs = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(run_pair, seed, protocol) for seed in protocol.seed_ids]
            for job in as_completed(jobs):
                runs.extend(job.result())
    return {
        "schema_version": 1,
        "protocol": {**asdict(protocol), "profile": profile, "days": DAYS, "regimes": REGIMES,
                     "fill_target": FILL_TARGET, "runtime_sec": round(perf_counter() - started, 2)},
        "system": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                   "platform": platform.system(), "machine": platform.machine(), "device": "cpu"},
        "calibration": calibration, "controls": controls,
        "runs": sorted(runs, key=lambda item: (item["training_seed"], item["method"])),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("full", "pilot"), default="full")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose an unused output filename in an existing directory")
    results = run(FULL if args.profile == "full" else PILOT, args.workers, args.profile)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
