"""Deadline-based placement recommendations and bounded, read-only CQL inference."""

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from math import isfinite
from pathlib import Path
import re
from struct import Struct


BENCHMARK_CAPACITY = ((8, 12), (6, 20), (12, 12), (8, 24))
FEATURE_SCHEMA = "cluster-scheduling-v1"
MAX_WORKERS = 32
MAX_QUEUE = 64
MAX_RUNNING_PER_WORKER = 64
MAX_VALUE = 1_000_000
LOOKAHEAD = 3
PRIMARY_POLICY = "deadline-best-fit-v1"
MODEL_SHAPE = (66, 128, 128, 13)
MAX_MODEL_BYTES = 2 * 1024 * 1024
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
FLOAT32 = Struct("!f")
LOGGER = logging.getLogger(__name__)


class SnapshotError(ValueError):
    """Safe, field-level validation details for an invalid snapshot."""


@dataclass(frozen=True, slots=True)
class RunningJob:
    id: str
    cpu: int
    memory: int
    remaining: int


@dataclass(frozen=True, slots=True)
class Worker:
    id: str
    cpu: int
    memory: int
    free_cpu: int
    free_memory: int
    running: tuple[RunningJob, ...]


@dataclass(frozen=True, slots=True)
class Job:
    id: str
    cpu: int
    memory: int
    duration: int
    priority: int
    arrival: int
    deadline: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    tick: int
    horizon: int
    workers: tuple[Worker, ...]
    queue: tuple[Job, ...]


def fields(value, name, required):
    if not isinstance(value, dict) or value.keys() != required:
        raise SnapshotError(f"{name} must contain exactly: {', '.join(sorted(required))}")


def integer(value, name, minimum=1, maximum=MAX_VALUE):
    if type(value) is not int or not minimum <= value <= maximum:
        raise SnapshotError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def records(value, name, minimum, maximum):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise SnapshotError(f"{name} must be an array of {minimum} to {maximum} entries")
    return value


def unique_id(value, name, seen):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise SnapshotError(f"{name} must be a 1 to 64 character identifier")
    if value in seen:
        raise SnapshotError(f"{name} must be unique")
    seen.add(value)
    return value


def parse_snapshot(value):
    """Validate before computing capacity or entering the scoring path."""
    fields(value, "snapshot", {"schema_version", "tick", "horizon", "workers", "queue"})
    integer(value["schema_version"], "schema_version", 1, 1)
    horizon = integer(value["horizon"], "horizon")
    tick = integer(value["tick"], "tick", 0, horizon - 1)
    workers, queue = [], []
    worker_ids, job_ids = set(), set()
    for raw in records(value["workers"], "workers", 1, MAX_WORKERS):
        fields(raw, "worker", {"id", "cpu", "memory", "running"})
        worker_id = unique_id(raw["id"], "worker.id", worker_ids)
        cpu = integer(raw["cpu"], "worker.cpu")
        memory = integer(raw["memory"], "worker.memory")
        running = []
        for entry in records(raw["running"], "worker.running", 0, MAX_RUNNING_PER_WORKER):
            fields(entry, "running job", {"id", "cpu", "memory", "remaining"})
            running.append(RunningJob(
                unique_id(entry["id"], "job.id", job_ids), integer(entry["cpu"], "running job.cpu"),
                integer(entry["memory"], "running job.memory"), integer(entry["remaining"], "running job.remaining"),
            ))
        free_cpu = cpu - sum(job.cpu for job in running)
        free_memory = memory - sum(job.memory for job in running)
        if min(free_cpu, free_memory) < 0:
            raise SnapshotError("running jobs exceed worker capacity")
        workers.append(Worker(worker_id, cpu, memory, free_cpu, free_memory, tuple(running)))

    for raw in records(value["queue"], "queue", 0, MAX_QUEUE):
        fields(raw, "queued job", {"id", "cpu", "memory", "duration", "priority", "arrival", "deadline"})
        arrival = integer(raw["arrival"], "queued job.arrival", 0, tick)
        queue.append(Job(
            unique_id(raw["id"], "job.id", job_ids), integer(raw["cpu"], "queued job.cpu"),
            integer(raw["memory"], "queued job.memory"), integer(raw["duration"], "queued job.duration"),
            integer(raw["priority"], "queued job.priority", 1, 2), arrival,
            integer(raw["deadline"], "queued job.deadline", arrival),
        ))
    return Snapshot(tick, horizon, tuple(workers), tuple(queue))


def feasible(job, worker):
    return job.cpu <= worker.free_cpu and job.memory <= worker.free_memory


def action_payload(snapshot, index):
    if index == 0:
        return {"type": "wait"}
    row, column = divmod(index - 1, len(snapshot.workers))
    return {"type": "dispatch", "job_id": snapshot.queue[row].id, "worker_id": snapshot.workers[column].id}


def primary_action(snapshot):
    """Same ranking and stable tie order as the benchmark's deadline policy."""
    workers = snapshot.workers
    best = None
    action = 0
    for row, job in enumerate(snapshot.queue[:LOOKAHEAD]):
        slack = job.deadline - snapshot.tick - job.duration
        for column, worker in enumerate(workers):
            if not feasible(job, worker):
                continue
            residual = ((worker.free_cpu - job.cpu) / worker.cpu
                        + (worker.free_memory - job.memory) / worker.memory)
            rank = (slack < 0, -job.priority, slack if slack >= 0 else job.duration, residual, row, column)
            if best is None or rank < best:
                best = rank
                action = 1 + row * len(workers) + column
    return action


def compatible(snapshot):
    if (snapshot.horizon != 128 or len(snapshot.queue) > 12
            or tuple((worker.cpu, worker.memory) for worker in snapshot.workers) != BENCHMARK_CAPACITY):
        return False
    return (all(2 <= job.memory <= 18 and job.cpu <= 10 and 2 <= job.duration <= 10
                and job.duration <= job.deadline - job.arrival <= 24 for job in snapshot.queue)
            and all(2 <= job.memory <= 18 and job.cpu <= 10 and job.remaining <= 10
                    for worker in snapshot.workers for job in worker.running))


def shadow_state(snapshot):
    """Reproduce the simulator's 66 float32 features and 13 feasible actions."""
    features = []
    for worker in snapshot.workers:
        release = [0.0] * 6
        for job in worker.running:
            bucket = 0 if job.remaining == 1 else 2 if job.remaining <= 3 else 4
            release[bucket] += job.cpu / worker.cpu
            release[bucket + 1] += job.memory / worker.memory
        features.extend((worker.free_cpu / worker.cpu, worker.free_memory / worker.memory,
                         worker.cpu / 12, worker.memory / 24, *release))
    visible = snapshot.queue[:LOOKAHEAD]
    for job in visible:
        features.extend((1.0, job.cpu / 12, job.memory / 24, job.duration / 10, job.priority / 2,
                         min(snapshot.tick - job.arrival, 24) / 24, max(-24, job.deadline - snapshot.tick) / 24))
    features.extend([0.0] * (7 * (LOOKAHEAD - len(visible))))
    tail = snapshot.queue[LOOKAHEAD:]
    size = max(1, len(tail))
    features.extend((len(snapshot.queue) / 12, 1 - snapshot.tick / snapshot.horizon,
                     sum(job.priority == 2 for job in tail) / size,
                     sum(job.cpu for job in tail) / (12 * size),
                     sum(job.memory for job in tail) / (24 * size)))
    mask = [True] + [feasible(job, worker) for job in visible for worker in snapshot.workers]
    mask.extend([False] * ((LOOKAHEAD - len(visible)) * len(snapshot.workers)))
    return tuple(FLOAT32.unpack(FLOAT32.pack(value))[0] for value in features), mask


def strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def vector(value, width):
    if not isinstance(value, list) or len(value) != width:
        raise ValueError("model vector shape mismatch")
    if any(type(item) not in (int, float) or not isfinite(item) or abs(item) > 1_000 for item in value):
        raise ValueError("invalid model coefficient")
    return tuple(map(float, value))


@dataclass(frozen=True, slots=True)
class ShadowModel:
    version: str
    layers: tuple

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError("model must be a regular file")
        with path.open("rb") as file:
            raw = file.read(MAX_MODEL_BYTES + 1)
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError("model exceeds size limit")
        data = json.loads(raw, object_pairs_hook=strict_pairs)
        fields(data, "model", {"format_version", "feature_schema", "training", "layers"})
        integer(data["format_version"], "format_version", 1, 1)
        if data["feature_schema"] != FEATURE_SCHEMA:
            raise ValueError("model feature schema mismatch")
        training = data["training"]
        fields(training, "training", {"method", "seed", "updates", "cql_alpha", "log_sha256", "transitions"})
        if (training["method"] != "cql" or type(training["cql_alpha"]) not in (int, float)
                or not 0 < training["cql_alpha"] <= 100 or not isinstance(training["log_sha256"], str)
                or not SHA256_HEX.fullmatch(training["log_sha256"])):
            raise ValueError("invalid training metadata")
        integer(training["seed"], "training.seed", 0)
        integer(training["updates"], "training.updates")
        integer(training["transitions"], "training.transitions")
        layers = []
        shapes = zip(MODEL_SHAPE[:-1], MODEL_SHAPE[1:], strict=True)
        for layer, (inputs, outputs) in zip(records(data["layers"], "layers", 3, 3), shapes, strict=True):
            fields(layer, "layer", {"weight", "bias"})
            weights = records(layer["weight"], "weight", outputs, outputs)
            layers.append((tuple(vector(row, inputs) for row in weights), vector(layer["bias"], outputs)))
        return cls(f"sha256:{sha256(raw).hexdigest()}", tuple(layers))

    def scores(self, inputs):
        for i, (weight, bias) in enumerate(self.layers):
            outputs = tuple(b + sum(w * x for w, x in zip(row, inputs, strict=True))
                            for row, b in zip(weight, bias, strict=True))
            inputs = tuple(max(0.0, value) for value in outputs) if i < len(self.layers) - 1 else outputs
        return inputs


class PolicyEngine:
    """A bad or absent shadow model cannot change a live recommendation."""

    def __init__(self, model_path):
        self.model = None
        self.shadow_status = "disabled"
        if model_path is not None:
            try:
                self.model = ShadowModel.load(model_path)
                self.shadow_status = "ready"
            except (OSError, ValueError, RecursionError, OverflowError):
                LOGGER.warning("Shadow artifact unavailable; deadline policy remains active")
                self.shadow_status = "unavailable"

    def decide(self, snapshot):
        state = parse_snapshot(snapshot)
        action = action_payload(state, primary_action(state))
        shadow = {"status": self.shadow_status}
        if self.model is not None and not compatible(state):
            shadow = {"status": "incompatible"}
        elif self.model is not None:
            observation, mask = shadow_state(state)
            scores = self.model.scores(observation)
            pick = max((i for i, legal in enumerate(mask) if legal), key=scores.__getitem__)
            candidate = action_payload(state, pick)
            shadow = {"status": "scored", "model_version": self.model.version,
                      "action": candidate, "matches_primary": candidate == action}
        return {"policy": PRIMARY_POLICY, "action": action, "shadow": shadow}
