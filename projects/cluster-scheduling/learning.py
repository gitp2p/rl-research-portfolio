"""Masked BC, offline Double DQN / CQL, and online Double DQN on CPU.

All methods share the two-layer network and the environment's feasible actions.
Training checkpoints describe sampled updates, never final evaluation episodes.
"""

from copy import deepcopy
from statistics import fmean
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment import ACTION_COUNT, ClusterEnv

BATCH_SIZE = 128
HIDDEN_WIDTH = 128
LEARNING_RATE = 3e-4
GAMMA = 0.99
TARGET_SYNC = 100
MAX_GRAD_NORM = 10.0
ONLINE_WARMUP = 128
ONLINE_UPDATE_EVERY = 4
ONLINE_CAPACITY = 16_384


class Batch(NamedTuple):
    obs: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_obs: torch.Tensor
    next_mask: torch.Tensor
    done: torch.Tensor

    def take(self, indices):
        return Batch(*(field[indices] for field in self))


def archived_batch(dataset):
    """Validate the transition contract before training from the immutable log."""
    dtypes = (
        torch.float32, torch.bool, torch.int64, torch.float32,
        torch.float32, torch.bool, torch.bool,
    )
    # The log may be read-only. Copy it once to avoid creating writable tensor views.
    rows = Batch(*(torch.tensor(dataset[key], dtype=dtype)
                   for key, dtype in zip(Batch._fields, dtypes, strict=True)))
    if rows.obs.ndim != 2 or rows.obs.shape[0] < 1 or rows.obs.shape[1] < 1:
        raise ValueError("The archived observations must be a nonempty matrix.")
    size = len(rows.obs)
    if (rows.next_obs.shape != rows.obs.shape or rows.mask.shape != (size, ACTION_COUNT)
            or rows.next_mask.shape != rows.mask.shape
            or any(field.shape != (size,) for field in (rows.action, rows.reward, rows.done))):
        raise ValueError("Archived arrays do not have matching transition dimensions.")
    if ((rows.action < 0) | (rows.action >= ACTION_COUNT)).any():
        raise ValueError("The archive contains an out-of-range action.")
    if not rows.mask.gather(1, rows.action[:, None]).all():
        raise ValueError("The archive contains an infeasible action.")
    if ((~rows.done) & (~rows.next_mask.any(dim=1))).any():
        raise ValueError("A nonterminal next state has no feasible action.")
    if not all(torch.isfinite(field).all() for field in (rows.obs, rows.next_obs, rows.reward)):
        raise ValueError("The archive contains nonfinite data.")
    return rows


class OnlineReplay:
    """A fixed-size circular buffer populated only by training interactions."""

    def __init__(self, observation_count, capacity):
        self.capacity = capacity
        self.cursor = 0
        self.size = 0
        self.rows = Batch(
            torch.empty((capacity, observation_count), dtype=torch.float32),
            torch.empty((capacity, ACTION_COUNT), dtype=torch.bool),
            torch.empty(capacity, dtype=torch.int64),
            torch.empty(capacity, dtype=torch.float32),
            torch.empty((capacity, observation_count), dtype=torch.float32),
            torch.empty((capacity, ACTION_COUNT), dtype=torch.bool),
            torch.empty(capacity, dtype=torch.bool),
        )

    def add(self, obs, mask, action, reward, next_obs, next_mask, done):
        i = self.cursor
        self.rows.obs[i].copy_(torch.from_numpy(obs))
        self.rows.mask[i].copy_(torch.from_numpy(mask))
        self.rows.action[i] = action
        self.rows.reward[i] = reward
        self.rows.next_obs[i].copy_(torch.from_numpy(next_obs))
        self.rows.next_mask[i].copy_(torch.from_numpy(next_mask))
        self.rows.done[i] = done
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, generator):
        return self.rows.take(generator.integers(self.size, size=count))


def make_model(observation_count):
    model = nn.Sequential(
        nn.Linear(observation_count, HIDDEN_WIDTH), nn.ReLU(),
        nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH), nn.ReLU(),
        nn.Linear(HIDDEN_WIDTH, ACTION_COUNT),
    )
    nn.init.uniform_(model[-1].weight, -0.001, 0.001)
    nn.init.zeros_(model[-1].bias)
    return model


def mask_scores(scores, mask):
    return scores.masked_fill(~mask, -torch.inf)


def make_policy(model):
    """Return a deterministic greedy scheduler over feasible actions only."""
    model.eval()

    @torch.inference_mode()
    def policy(obs, mask):
        scores = model(torch.as_tensor(obs, dtype=torch.float32))
        return int(mask_scores(scores, torch.as_tensor(mask, dtype=torch.bool)).argmax())

    return policy


def update_model(model, loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()


def cloning_step(model, batch, optimizer):
    logits = mask_scores(model(batch.obs), batch.mask)
    loss = F.cross_entropy(logits, batch.action)
    accuracy = (logits.argmax(dim=1) == batch.action).float().mean()
    update_model(model, loss, optimizer)
    return {"loss": float(loss.detach()), "masked_accuracy": float(accuracy)}


def q_step(model, target, batch, optimizer, cql_alpha=0.0):
    with torch.no_grad():
        # A fully masked terminal row can select wait, since it cannot bootstrap.
        next_actions = mask_scores(model(batch.next_obs), batch.next_mask).argmax(dim=1)
        next_q = target(batch.next_obs).gather(1, next_actions[:, None]).squeeze(1)
        target_q = batch.reward + GAMMA * torch.where(batch.done, 0.0, next_q)
    all_q = model(batch.obs)
    behavior_q = all_q.gather(1, batch.action[:, None]).squeeze(1)
    td_loss = F.smooth_l1_loss(behavior_q, target_q)
    # The discrete CQL penalty includes every legal action and the logged action.
    # Removing illegal actions avoids penalizing Q values the scheduler cannot use.
    gap = (torch.logsumexp(mask_scores(all_q, batch.mask), dim=1) - behavior_q).mean()
    loss = td_loss + cql_alpha * gap
    update_model(model, loss, optimizer)
    return {
        "loss": float(loss.detach()), "td_loss": float(td_loss.detach()),
        "conservative_gap": float(gap.detach()), "behavior_q_mean": float(behavior_q.detach().mean()),
        "target_q_mean": float(target_q.mean()),
    }


def mean_diagnostics(records):
    return {key: fmean(row[key] for row in records) for key in records[0]} if records else {}


def fit_offline(dataset, method, seed, updates, *, cql_alpha=0.5):
    """Fit one method on a fixed dataset and return its model and update history."""
    if method not in {"bc", "ddqn", "cql"} or updates < 1:
        raise ValueError("Select bc, ddqn, or cql and a positive update budget.")
    if not np.isfinite(cql_alpha) or cql_alpha < 0.0:
        raise ValueError("The CQL coefficient must be finite and nonnegative.")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    sampler = np.random.default_rng(np.random.SeedSequence([seed, 9103]))
    rows = archived_batch(dataset)
    model = make_model(rows.obs.shape[1])
    target = deepcopy(model).eval() if method != "bc" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history, window = [], []
    interval = max(1, updates // 10)
    for update in range(1, updates + 1):
        batch = rows.take(sampler.integers(len(rows.obs), size=BATCH_SIZE))
        if target is None:
            window.append(cloning_step(model, batch, optimizer))
        else:
            coefficient = cql_alpha if method == "cql" else 0.0
            window.append(q_step(model, target, batch, optimizer, coefficient))
            if update % TARGET_SYNC == 0:
                target.load_state_dict(model.state_dict())
        if update % interval == 0 or update == updates:
            history.append({"updates": update, **mean_diagnostics(window)})
            window.clear()
    return model.eval(), history


def online_seed(seed, episode):
    return int(np.random.SeedSequence([seed, 8119, episode]).generate_state(1, dtype=np.uint64)[0])


def fit_online(model, dataset, seed, transitions, *, regime="train", horizon=128, offline_fraction=0.5):
    """Adapt a critic or train from scratch with an equal simulator budget.

    A warm start copies weights, with a fresh optimizer and target network. The
    optional archive share blends fixed and new rows within each optimizer step.
    The archive never receives new transitions. Online updates use Double DQN
    without the CQL penalty; they can be compared with a fresh Double DQN arm.
    """
    if transitions < 1 or not 0.0 <= offline_fraction <= 1.0:
        raise ValueError("Use a positive budget and an archive fraction between zero and one.")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    sampler = np.random.default_rng(np.random.SeedSequence([seed, 9104]))
    explorer = np.random.default_rng(np.random.SeedSequence([seed, 9105]))
    environment = ClusterEnv(regime, horizon=horizon)
    episode = 0
    obs, mask = environment.reset(seed=online_seed(seed, episode))
    observation_count = len(obs)
    archive = archived_batch(dataset) if dataset is not None and offline_fraction else None
    if archive is not None and archive.obs.shape[1] != observation_count:
        raise ValueError("Archived observations must match the training simulator.")
    archive_count = round(BATCH_SIZE * offline_fraction) if archive is not None else 0
    model = make_model(observation_count) if model is None else deepcopy(model).train()
    target = deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    replay = OnlineReplay(observation_count, min(ONLINE_CAPACITY, transitions))
    policy = make_policy(model)
    model.train()
    history, window, rewards = [], [], []
    interval = max(1, transitions // 10)
    updates = 0
    for transition in range(1, transitions + 1):
        epsilon = max(0.05, 1.0 - 0.95 * (transition - 1) / (0.6 * transitions))
        action = int(explorer.choice(np.flatnonzero(mask))) if explorer.random() < epsilon else policy(obs, mask)
        next_obs, next_mask, reward, done = environment.step(action)
        replay.add(obs, mask, action, reward, next_obs, next_mask, done)
        rewards.append(float(reward))
        obs, mask = next_obs, next_mask
        if done and transition < transitions:
            episode += 1
            obs, mask = environment.reset(seed=online_seed(seed, episode))
        if transition >= ONLINE_WARMUP and transition % ONLINE_UPDATE_EVERY == 0:
            batch = replay.sample(BATCH_SIZE - archive_count, sampler)
            if archive_count:
                previous = archive.take(sampler.integers(len(archive.obs), size=archive_count))
                batch = Batch(*(torch.cat((online, logged))
                                for online, logged in zip(batch, previous, strict=True)))
            window.append(q_step(model, target, batch, optimizer))
            updates += 1
            if updates % TARGET_SYNC == 0:
                target.load_state_dict(model.state_dict())
        if transition % interval == 0 or transition == transitions:
            history.append({"transitions": transition, "updates": updates, "epsilon": epsilon,
                            "mean_interaction_reward": fmean(rewards), **mean_diagnostics(window)})
            window.clear()
            rewards.clear()
    return model.eval(), history
