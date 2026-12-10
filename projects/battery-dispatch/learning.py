"""Masked Double DQN for finite-horizon battery dispatch on synthetic traces."""

from collections import deque
from dataclasses import asdict, dataclass
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment import ACTION_COUNT, DispatchEnv


@dataclass(frozen=True)
class Training:
    environments: int = 8
    steps_per_update: int = 4
    updates: int = 2048
    batch_size: int = 128
    replay_capacity: int = 32768
    warmup_transitions: int = 1024
    hidden_width: int = 128
    learning_rate: float = 3e-4
    reward_scale: float = 0.1
    gamma: float = 1.0
    target_sync_updates: int = 128
    max_grad_norm: float = 10.0
    min_epsilon: float = 0.05
    exploration_fraction: float = 0.65

    @property
    def transitions(self):
        return self.environments * self.steps_per_update * self.updates

    def as_dict(self):
        return {**asdict(self), "transitions_per_run": self.transitions}


def make_model(observation_count, hidden_width):
    return nn.Sequential(
        nn.Linear(observation_count, hidden_width), nn.ReLU(),
        nn.Linear(hidden_width, hidden_width), nn.ReLU(),
        nn.Linear(hidden_width, ACTION_COUNT),
    )


def masked(scores, legal):
    return scores.masked_fill(~legal, -torch.inf)


@torch.inference_mode()
def greedy(model, observations, masks):
    scores = model(torch.as_tensor(observations, dtype=torch.float32))
    return masked(scores, torch.as_tensor(masks, dtype=torch.bool)).argmax(dim=-1).numpy()


class Replay:
    """Fixed capacity ring with a single vectorized write per simulator tick."""

    def __init__(self, capacity, observation_count):
        self.capacity = capacity
        self.cursor = 0
        self.size = 0
        self.observations = np.empty((capacity, observation_count), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.next_masks = np.empty((capacity, ACTION_COUNT), dtype=np.bool_)
        self.done = np.empty(capacity, dtype=np.bool_)

    def add(self, observations, actions, rewards, next_observations, next_masks, done):
        count = len(actions)
        rows = (self.cursor + np.arange(count)) % self.capacity
        self.observations[rows] = observations
        self.actions[rows] = actions
        self.rewards[rows] = rewards
        self.next_observations[rows] = next_observations
        self.next_masks[rows] = next_masks
        self.done[rows] = done
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, count, rng):
        rows = rng.integers(self.size, size=count)
        columns = (self.observations, self.actions, self.rewards, self.next_observations,
                   self.next_masks, self.done)
        return tuple(torch.from_numpy(column[rows]) for column in columns)


class Collector:
    """Independent environments with action-free workload reset seed schedules."""

    def __init__(self, seed, horizon, regimes, config):
        self.seed = seed
        self.horizon = horizon
        self.regimes = tuple(regimes)
        self.episodes = np.zeros(config.environments, dtype=int)
        self.episode_returns = np.zeros(config.environments, dtype=float)
        self.recent_returns = deque(maxlen=64)
        self.regime_counts = {regime: 0 for regime in self.regimes}
        self.envs = [None] * config.environments
        snapshots = [self.reset(slot) for slot in range(config.environments)]
        observations, masks = zip(*snapshots, strict=True)
        self.observations = np.stack(observations)
        self.masks = np.stack(masks)

    def reset(self, slot):
        episode = int(self.episodes[slot])
        reset_seed = int(np.random.SeedSequence([self.seed, 239, slot, episode]).generate_state(
            1, dtype=np.uint64
        )[0])
        setting_seed = np.random.SeedSequence([self.seed, 487, slot, episode])
        setting_rng = np.random.default_rng(setting_seed)
        regime = self.regimes[int(setting_rng.integers(len(self.regimes)))]
        self.regime_counts[regime] += 1
        self.envs[slot] = DispatchEnv(regime, horizon=self.horizon)
        self.episodes[slot] += 1
        return self.envs[slot].reset(reset_seed)

    def step(self, model, replay, epsilon, rng):
        actions = greedy(model, self.observations, self.masks)
        for row in np.flatnonzero(rng.random(len(actions)) < epsilon):
            actions[row] = rng.choice(np.flatnonzero(self.masks[row]))
        transitions = [env.step(int(action)) for env, action in zip(self.envs, actions, strict=True)]
        next_obs, next_mask, rewards, done = zip(*transitions, strict=True)
        next_obs = np.stack(next_obs)
        next_mask = np.stack(next_mask)
        replay.add(self.observations, actions, rewards, next_obs, next_mask, done)
        self.episode_returns += rewards
        for row in np.flatnonzero(done):
            self.recent_returns.append(float(self.episode_returns[row]))
            self.episode_returns[row] = 0.0
            next_obs[row], next_mask[row] = self.reset(row)
        self.observations = next_obs
        self.masks = next_mask


def update(model, target, optimizer, batch, config):
    obs, actions, rewards, next_obs, next_mask, done = batch
    with torch.no_grad():
        # Terminal rows do not bootstrap even if their masks contain no actions.
        next_actions = masked(model(next_obs), next_mask).argmax(dim=1)
        next_values = target(next_obs).gather(1, next_actions[:, None]).squeeze(1)
        targets = config.reward_scale * rewards + config.gamma * torch.where(done, 0.0, next_values)
    predictions = model(obs).gather(1, actions[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(predictions, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    return float(loss.detach())


def train(seed, horizon, regimes, config):
    """Fit a causal policy. Evaluation traces never enter the replay buffer."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    sampling_rng = np.random.default_rng(np.random.SeedSequence([seed, 721]))
    exploration_rng = np.random.default_rng(np.random.SeedSequence([seed, 911]))
    collector = Collector(seed, horizon, regimes, config)
    observation_count = collector.observations.shape[1]
    replay = Replay(config.replay_capacity, observation_count)
    model = make_model(observation_count, config.hidden_width)
    target = make_model(observation_count, config.hidden_width).eval()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    losses = []
    transitions = 0
    updates = 0
    interval = max(1, config.updates // 12)
    for iteration in range(1, config.updates + 1):
        for _ in range(config.steps_per_update):
            fraction = min(1.0, transitions / (config.exploration_fraction * config.transitions))
            epsilon = 1.0 - fraction * (1.0 - config.min_epsilon)
            collector.step(model, replay, epsilon, exploration_rng)
            transitions += config.environments
        if replay.size >= max(config.batch_size, config.warmup_transitions):
            losses.append(update(model, target, optimizer, replay.sample(config.batch_size, sampling_rng), config))
            updates += 1
            if updates % config.target_sync_updates == 0:
                target.load_state_dict(model.state_dict())
        if iteration % interval == 0 or iteration == config.updates:
            history.append({
                "transitions": transitions, "updates": updates, "epsilon": epsilon,
                "mean_training_return": mean(collector.recent_returns) if collector.recent_returns else None,
                "td_loss": mean(losses) if losses else None,
                "reset_counts_by_domain": dict(collector.regime_counts),
            })
            losses.clear()
    return model.eval(), history
