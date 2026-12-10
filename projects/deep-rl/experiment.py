"""Train PPO with and without dynamics randomization and audit transfer."""

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Physics:
    length: float = 0.5  # Gymnasium uses the pole's half-length.
    gravity: float = 9.8
    force: float = 10.0


TRAIN_BOUNDS = ((0.25, 0.75), (7.0, 13.0), (7.0, 13.0))
EVAL_PHYSICS = {
    "nominal": Physics(),
    "short_high_g_weak": Physics(0.20, 13.5, 6.5),
    "long_low_g_strong": Physics(0.85, 6.0, 14.5),
    "short_low_g_strong": Physics(0.22, 5.5, 14.0),
    "long_high_g_weak": Physics(0.85, 14.5, 6.5),
}
TRAIN_SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
EVAL_SEED_START = 95_000
EPISODE_LIMIT = 500


@dataclass(frozen=True)
class Training:
    environments: int = 8
    rollout_steps: int = 128
    updates: int = 512
    epochs: int = 4
    minibatch: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    policy_clip: float = 0.2
    entropy_weight: float = 0.01
    value_weight: float = 0.5
    max_grad_norm: float = 0.5


class CartPole:
    def __init__(self, physics=None, randomization_seed=None):
        self.env = gym.make("CartPole-v1", max_episode_steps=EPISODE_LIMIT)
        self.physics = physics or Physics()
        self.rng = None if randomization_seed is None else np.random.default_rng(randomization_seed)

    def reset(self, seed=None):
        physics = self.physics
        if self.rng is not None:
            physics = Physics(*(self.rng.uniform(lo, hi) for lo, hi in TRAIN_BOUNDS))
        base = self.env.unwrapped
        base.length = physics.length
        base.polemass_length = base.masspole * physics.length
        base.gravity = physics.gravity
        base.force_mag = physics.force
        observation, _ = self.env.reset(seed=seed)
        return observation

    def step(self, action):
        return self.env.step(int(action))

    def close(self):
        self.env.close()


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 2)
        self.critic = nn.Linear(64, 1)
        for layer, gain in [(self.features[0], 2**0.5), (self.features[2], 2**0.5),
                            (self.actor, 0.01), (self.critic, 1.0)]:
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)

    def forward(self, observations):
        features = self.features(observations)
        return self.actor(features), self.critic(features).squeeze(-1)


def generalized_advantage(rewards, values, next_values, terminated, finished, gamma, gae_lambda):
    """Bootstrap at time limits; stop the trace at episode boundaries."""
    deltas = rewards + gamma * next_values * (~terminated) - values
    advantages = torch.empty_like(deltas)
    tail = torch.zeros_like(deltas[0])
    for step in reversed(range(len(deltas))):
        tail = deltas[step] + gamma * gae_lambda * (~finished[step]) * tail
        advantages[step] = tail
    return advantages


class Collector:
    def __init__(self, config, seed, randomize):
        self.envs = [CartPole(randomization_seed=100_000 + seed * 100 + i if randomize else None)
                     for i in range(config.environments)]
        self.observations = np.stack([env.reset(seed=seed * 100 + i) for i, env in enumerate(self.envs)])
        self.episode_lengths = np.zeros(config.environments, dtype=int)
        self.recent_returns = deque(maxlen=50)

    @torch.no_grad()
    def rollout(self, model, config):
        observations, actions, log_probs, values = [], [], [], []
        rewards, terminated, finished, final_observations = [], [], [], []
        for _ in range(config.rollout_steps):
            current = torch.from_numpy(self.observations)
            logits, prediction = model(current)
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            transitions = [env.step(move) for env, move in zip(self.envs, action.tolist(), strict=True)]
            next_obs, reward, terminal, timeout, _ = zip(*transitions, strict=True)
            ended = np.logical_or(terminal, timeout)
            observations.append(current)
            actions.append(action)
            log_probs.append(distribution.log_prob(action))
            values.append(prediction)
            rewards.append(reward)
            terminated.append(terminal)
            finished.append(ended)
            final_observations.append(np.stack(next_obs))

            self.episode_lengths += 1
            for i in np.flatnonzero(ended):
                self.recent_returns.append(int(self.episode_lengths[i]))
                self.episode_lengths[i] = 0
            self.observations = np.stack([env.reset() if done else obs
                                          for env, done, obs in zip(self.envs, ended, next_obs, strict=True)])

        values = torch.stack(values)
        _, next_values = model(torch.from_numpy(np.stack(final_observations)))
        advantages = generalized_advantage(torch.tensor(rewards, dtype=torch.float32), values, next_values,
                                           torch.tensor(terminated), torch.from_numpy(np.stack(finished)),
                                           config.gamma, config.gae_lambda)
        return (torch.cat(observations), torch.cat(actions), torch.cat(log_probs),
                advantages.flatten(), (advantages + values).flatten())

    def close(self):
        for env in self.envs:
            env.close()


def update_policy(model, optimizer, batch, config):
    observations, actions, old_log_probs, advantage, targets = batch
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    metrics = []
    for _ in range(config.epochs):
        for ids in torch.randperm(len(observations)).split(config.minibatch):
            logits, values = model(observations[ids])
            distribution = torch.distributions.Categorical(logits=logits)
            log_ratio = distribution.log_prob(actions[ids]) - old_log_probs[ids]
            ratio = log_ratio.exp()
            clipped_ratio = ratio.clamp(1 - config.policy_clip, 1 + config.policy_clip)
            policy_loss = -torch.minimum(ratio * advantage[ids], clipped_ratio * advantage[ids]).mean()
            value_loss = (values - targets[ids]).square().mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + config.value_weight * value_loss - config.entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                clipped = ((ratio - 1).abs() > config.policy_clip).float().mean()
                metrics.append((value_loss.item(), entropy.item(), kl.item(), clipped.item()))
    return dict(zip(("value_mse", "entropy", "approx_kl", "clip_fraction"), np.mean(metrics, axis=0), strict=True))


def train(seed, randomize, config):
    torch.manual_seed(seed)
    model = ActorCritic()
    sampler = Collector(config, seed, randomize)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
    history = []
    started = perf_counter()
    try:
        for iteration in range(config.updates):
            optimizer.param_groups[0]["lr"] = config.learning_rate * (1 - iteration / config.updates)
            batch = sampler.rollout(model, config)
            metrics = update_policy(model, optimizer, batch, config)
            history.append({
                "transitions": (iteration + 1) * config.environments * config.rollout_steps,
                "train_return_recent_50": float(np.mean(sampler.recent_returns)) if sampler.recent_returns else None,
                **metrics,
            })
    finally:
        sampler.close()
    return model.eval(), history, round(perf_counter() - started, 2)


@torch.inference_mode()
def evaluate(physics, episode_seeds, policy):
    envs = [CartPole(physics) for _ in episode_seeds]
    try:
        current = np.stack([env.reset(seed=seed) for env, seed in zip(envs, episode_seeds, strict=True)])
        active = np.arange(len(envs))
        returns = np.zeros(len(envs), dtype=int)
        rngs = [np.random.default_rng(seed + 100_000) for seed in episode_seeds]
        while len(active):
            if isinstance(policy, ActorCritic):
                logits, _ = policy(torch.from_numpy(current))
                actions = logits.argmax(dim=-1).tolist()
            elif policy == "heuristic":
                # Fixed hand-authored linear controller calibrated to no evaluation condition.
                actions = (current @ np.array([0.025, 0.045, 1.0, 0.20]) >= 0).astype(int)
            elif policy == "random":
                actions = [rngs[i].integers(2) for i in active]
            else:
                raise ValueError(f"unknown policy {policy!r}")
            active_next, observations_next = [], []
            for i, action in zip(active, actions, strict=True):
                obs, _, terminal, timeout, _ = envs[i].step(action)
                returns[i] += 1
                if not (terminal or timeout):
                    active_next.append(i)
                    observations_next.append(obs)
            active = active_next
            if active:
                current = np.stack(observations_next)
        return returns.tolist()
    finally:
        for env in envs:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    parser.add_argument("--updates", type=int, default=Training.updates)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if (not 1 <= args.updates <= 4096 or not 1 <= args.eval_episodes <= 256
            or len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 800 for seed in args.seeds)):
        parser.error("Use 1–4096 updates, 1–256 evaluation episodes, and unique seeds in [0, 799].")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = Training(updates=args.updates)
    eval_seeds = list(range(EVAL_SEED_START, EVAL_SEED_START + args.eval_episodes))
    results = {
        "system": {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
                   "numpy": np.__version__, "os": platform.system(), "architecture": platform.machine(), "device": "cpu"},
        "training_config": asdict(config),
        "training_seeds": list(args.seeds),
        "training_randomization": dict(zip(asdict(Physics()), TRAIN_BOUNDS, strict=True)),
        "evaluation_seeds": eval_seeds,
        "evaluation_physics": {name: asdict(p) for name, p in EVAL_PHYSICS.items()},
        "episode_limit": EPISODE_LIMIT,
        "control_returns": {policy: {name: evaluate(physics, eval_seeds, policy)
                                     for name, physics in EVAL_PHYSICS.items()}
                            for policy in ("random", "heuristic")},
        "runs": [],
    }
    for seed in args.seeds:
        for variant in ("nominal", "randomized"):
            model, history, seconds = train(seed, variant == "randomized", config)
            returns = {name: evaluate(physics, eval_seeds, model) for name, physics in EVAL_PHYSICS.items()}
            results["runs"].append({"seed": seed, "variant": variant, "train_seconds": seconds,
                                    "history": history, "evaluation_returns": returns})
            summary = ", ".join(f"{name}={np.mean(scores):.1f}" for name, scores in returns.items())
            print(f"seed={seed} {variant} ({seconds:.1f}s) {summary}", flush=True)
    # Exclusive creation keeps a repeat run from overwriting evidence from another run.
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
