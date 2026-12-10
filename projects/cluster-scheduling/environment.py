"""Finite horizon, synthetic CPU/RAM job scheduling with nonpreemptive execution.

The observation contains 10 features per node, 7 per visible job, and 5 global
features. Nodes expose free CPU/RAM, capacity, and CPU/RAM due for release in
1, 2–3, or 4+ ticks. Jobs expose presence, requests, exact duration, priority,
waiting time, and time until deadline. Global features expose queue size, time
left in the rollout, and the hidden queue tail's urgency and demand composition.
All features use fixed scale factors. The observation omits future arrivals and
the workload regime, and hides individual jobs beyond the first three.
"""

from dataclasses import dataclass
from operator import index

import numpy as np


CAPACITY = ((8, 12), (6, 20), (12, 12), (8, 24))
NODES = len(CAPACITY)
TOTAL_CPU = sum(cpu for cpu, _ in CAPACITY)
TOTAL_MEMORY = sum(memory for _, memory in CAPACITY)
VISIBLE = 3
QUEUE_LIMIT = 12
ACTION_COUNT = 1 + VISIBLE * NODES
OBS_DIM = 10 * NODES + 7 * VISIBLE + 5
REGIMES = ("train", "nominal", "burst", "memory", "mixed")


@dataclass(frozen=True, slots=True)
class Job:
    cpu: int
    memory: int
    duration: int
    priority: int
    arrival: int
    deadline: int


@dataclass(frozen=True, slots=True)
class Workload:
    arrival_rate: float
    memory_fraction: float
    compute_fraction: float
    urgent_fraction: float
    busy_rate: float | None = None


WORKLOADS = {
    "train": Workload(0.85, 0.20, 0.22, 0.20),
    "nominal": Workload(0.85, 0.20, 0.22, 0.20),
    "burst": Workload(0.40, 0.20, 0.22, 0.20, busy_rate=2.25),
    "memory": Workload(0.85, 0.68, 0.15, 0.20),
    "mixed": Workload(0.48, 0.53, 0.30, 0.33, busy_rate=2.50),
}


def make_trace(regime: str, horizon: int, rng: np.random.Generator) -> tuple[tuple[Job, ...], ...]:
    """Sample the entire exogenous workload before scheduling begins."""
    workload = WORKLOADS[regime]
    busy = False
    trace = []
    for tick in range(horizon):
        if workload.busy_rate is not None and rng.random() < (0.24 if busy else 0.16):
            busy = not busy
        rate = workload.busy_rate if busy else workload.arrival_rate
        arrivals = []
        for _ in range(int(rng.poisson(rate))):
            kind = rng.random()
            if kind < workload.memory_fraction:
                cpu = int(rng.integers(2, 6))
                memory = int(rng.integers(10, 19))
                duration = int(rng.integers(4, 11))
            elif kind < workload.memory_fraction + workload.compute_fraction:
                cpu = int(rng.integers(6, 11))
                memory = int(rng.integers(3, 10))
                duration = int(rng.integers(3, 9))
            else:
                cpu = int(rng.integers(1, 5))
                memory = int(rng.integers(2, 9))
                duration = int(rng.integers(2, 8))
            urgent = rng.random() < workload.urgent_fraction
            slack = int(rng.integers(2, 7) if urgent else rng.integers(4, 15))
            arrivals.append(Job(cpu, memory, duration, 2 if urgent else 1, tick, tick + duration + slack))
        trace.append(tuple(arrivals))
    return tuple(trace)


class ClusterEnv:
    """One feasible dispatch or wait per decision tick, with a bounded FIFO queue."""

    def __init__(self, regime: str, horizon: int = 128):
        if regime not in WORKLOADS:
            raise ValueError(f"unknown workload regime: {regime!r}")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.regime = regime
        self.horizon = index(horizon)
        self.done = True

    def reset(self, seed: int, *, trace: tuple[tuple[Job, ...], ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
        arrivals_seed, choice_seed = np.random.SeedSequence(seed).spawn(2)
        if trace is not None and len(trace) != self.horizon:
            raise ValueError("The recorded trace must span the episode horizon")
        self.trace = trace if trace is not None else make_trace(
            self.regime, self.horizon, np.random.default_rng(arrivals_seed)
        )
        self._choice_rng = np.random.default_rng(choice_seed)
        self.tick = 0
        self.done = False
        self.queue: list[Job] = []
        self.running: list[list[tuple[int, Job]]] = [[] for _ in CAPACITY]
        self.free = [list(capacity) for capacity in CAPACITY]
        self.waits: list[int] = []
        self.arrivals = self.urgent_arrivals = 0
        self.completed = self.on_time = self.urgent_on_time = self.dropped = 0
        self.cpu_ticks = self.memory_ticks = 0
        # Include any tick-zero overflow in the first transition's reward.
        self.initial_cost = self._admit_arrivals()
        self.episode_return = 0.0
        return self._observe()

    def _admit_arrivals(self) -> float:
        penalty = 0.0
        for job in self.trace[self.tick]:
            self.arrivals += 1
            self.urgent_arrivals += job.priority == 2
            if len(self.queue) == QUEUE_LIMIT:
                self.dropped += 1
                penalty += 0.55 * job.priority
            else:
                self.queue.append(job)
        return penalty

    def legal_mask(self) -> np.ndarray:
        legal = np.zeros(ACTION_COUNT, dtype=bool)
        legal[0] = True
        if not self.done:
            for position, job in enumerate(self.queue[:VISIBLE]):
                for node, (cpu, memory) in enumerate(self.free):
                    legal[1 + position * NODES + node] = job.cpu <= cpu and job.memory <= memory
        return legal

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        obs = []
        for node, (cpu_cap, memory_cap) in enumerate(CAPACITY):
            cpu, memory = self.free[node]
            release = [0.0] * 6
            for finish, job in self.running[node]:
                ticks = finish - self.tick
                bucket = 0 if ticks == 1 else 2 if ticks <= 3 else 4
                release[bucket] += job.cpu / cpu_cap
                release[bucket + 1] += job.memory / memory_cap
            obs.extend((cpu / cpu_cap, memory / memory_cap, cpu_cap / 12, memory_cap / 24, *release))
        visible = self.queue[:VISIBLE]
        for job in visible:
            obs.extend((1.0, job.cpu / 12, job.memory / 24, job.duration / 10,
                        job.priority / 2, min(self.tick - job.arrival, 24) / 24,
                        max(-24, job.deadline - self.tick) / 24))
        obs.extend([0.0] * (7 * (VISIBLE - len(visible))))
        tail = self.queue[VISIBLE:]
        tail_size = max(1, len(tail))
        obs.extend((len(self.queue) / QUEUE_LIMIT, 1 - self.tick / self.horizon,
                    sum(job.priority == 2 for job in tail) / tail_size,
                    sum(job.cpu for job in tail) / (12 * tail_size),
                    sum(job.memory for job in tail) / (24 * tail_size)))
        return np.asarray(obs, dtype=np.float32), self.legal_mask()

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, float, bool]:
        if self.done:
            raise RuntimeError("reset before stepping a finished episode")
        action = index(action)
        if not 0 <= action < ACTION_COUNT:
            raise ValueError(f"action {action} is out of range")
        if action:
            position, node = divmod(action - 1, NODES)
            cpu, memory = self.free[node]
            if position >= len(self.queue) or self.queue[position].cpu > cpu or self.queue[position].memory > memory:
                raise ValueError(f"action {action} is infeasible")
            job = self.queue.pop(position)
            self.waits.append(self.tick - job.arrival)
            self.running[node].append((self.tick + job.duration, job))
            self.free[node][0] -= job.cpu
            self.free[node][1] -= job.memory

        reward = -0.012 * sum(job.priority for job in self.queue) - self.initial_cost
        self.initial_cost = 0.0
        self.cpu_ticks += TOTAL_CPU - sum(cpu for cpu, _ in self.free)
        self.memory_ticks += TOTAL_MEMORY - sum(memory for _, memory in self.free)
        self.tick += 1
        for node, running in enumerate(self.running):
            for finish, job in running:
                if finish == self.tick:
                    self.free[node][0] += job.cpu
                    self.free[node][1] += job.memory
                    self.completed += 1
                    on_time = finish <= job.deadline
                    self.on_time += on_time
                    self.urgent_on_time += on_time and job.priority == 2
                    reward += job.priority * (1.0 if on_time else 0.25)
            self.running[node] = [(finish, job) for finish, job in running if finish > self.tick]

        self.done = self.tick == self.horizon
        if self.done:
            outstanding_weight = sum(job.priority for job in self.queue)
            outstanding_weight += sum(job.priority for running in self.running for _, job in running)
            reward -= 0.35 * outstanding_weight
        else:
            reward -= self._admit_arrivals()
        self.episode_return += reward
        observation, mask = self._observe()
        return observation, mask, reward, self.done

    def metrics(self) -> dict[str, float | int]:
        """Return scalars for the rollout; rates count every offered job."""
        unfinished = len(self.queue) + sum(map(len, self.running))
        ticks = max(1, self.tick)
        return {
            "arrivals": self.arrivals,
            "urgent_arrivals": self.urgent_arrivals,
            "dispatched": len(self.waits),
            "completed": self.completed,
            "on_time": self.on_time,
            "urgent_on_time": self.urgent_on_time,
            "late": self.completed - self.on_time,
            "dropped": self.dropped,
            "unfinished": unfinished,
            "on_time_rate": self.on_time / max(1, self.arrivals),
            "urgent_on_time_rate": self.urgent_on_time / max(1, self.urgent_arrivals),
            "mean_wait": sum(self.waits) / max(1, len(self.waits)),
            "p95_wait": float(np.percentile(self.waits, 95)) if self.waits else 0.0,
            "cpu_utilization": self.cpu_ticks / (ticks * TOTAL_CPU),
            "memory_utilization": self.memory_ticks / (ticks * TOTAL_MEMORY),
            "return": self.episode_return,
        }

    def check_invariants(self) -> None:
        """Check the resource and outcome ledgers during a diagnostic rollout."""
        if len(self.queue) > QUEUE_LIMIT:
            raise RuntimeError("queue exceeds its configured limit")
        for capacity, free, running in zip(CAPACITY, self.free, self.running, strict=True):
            used_cpu = sum(job.cpu for _, job in running)
            used_memory = sum(job.memory for _, job in running)
            if (used_cpu + free[0], used_memory + free[1]) != capacity or min(free) < 0:
                raise RuntimeError("resource accounting is inconsistent")
        running_count = sum(map(len, self.running))
        if len(self.waits) != self.completed + running_count:
            raise RuntimeError("dispatched jobs are missing from the outcome ledger")
        if self.arrivals != len(self.waits) + self.dropped + len(self.queue):
            raise RuntimeError("offered jobs are missing from the outcome ledger")


def heuristic(env: ClusterEnv, name: str, rng: np.random.Generator | None = None) -> int:
    """Return a legal dispatch decision using only current simulator state."""
    if name not in ("fifo", "deadline", "shortest", "random"):
        raise ValueError(f"unknown policy: {name!r}")
    legal = np.flatnonzero(env.legal_mask())
    if name == "random":
        return int((env._choice_rng if rng is None else rng).choice(legal))
    if len(legal) == 1:
        return 0
    if name == "fifo":
        return int(legal[1])

    def rank(action: int) -> tuple[float, ...]:
        position, node = divmod(action - 1, NODES)
        job = env.queue[position]
        cpu, memory = env.free[node]
        cpu_cap, memory_cap = CAPACITY[node]
        slack = job.deadline - env.tick - job.duration
        residual = (cpu - job.cpu) / cpu_cap + (memory - job.memory) / memory_cap
        if name == "shortest":
            return (job.duration, -job.priority, residual, position, node)
        return (slack < 0, -job.priority, slack if slack >= 0 else job.duration,
                residual, position, node)

    return int(min(legal[1:], key=rank))
