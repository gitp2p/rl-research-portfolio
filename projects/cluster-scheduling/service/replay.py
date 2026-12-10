"""Run the primary and shadow policies on independent copies of a fixed workload."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from environment import CAPACITY, NODES, REGIMES, ClusterEnv, Job
from service.policy import PolicyEngine


HORIZON = 128
MAX_TRACE_BYTES = 256 * 1024
MAX_ARRIVALS_PER_TICK = 32
DEFAULT_MODEL = Path(__file__).resolve().with_name("model.json")
JOB_FIELDS = {"cpu", "memory", "duration", "priority", "arrival", "deadline"}


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Trace JSON contains a repeated object key")
        value[key] = item
    return value


def decode_trace(value):
    """Validate the v1 replay schema before constructing simulator state."""
    if (not isinstance(value, dict) or value.keys() != {"schema_version", "arrivals"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("Expected a version 1 trace with an arrivals array")
    arrivals = value["arrivals"]
    if not isinstance(arrivals, list) or len(arrivals) != HORIZON:
        raise ValueError(f"A trace must contain exactly {HORIZON} arrival buckets")
    trace = []
    for tick, bucket in enumerate(arrivals):
        if not isinstance(bucket, list) or len(bucket) > MAX_ARRIVALS_PER_TICK:
            raise ValueError(f"Tick {tick} must be a list of at most {MAX_ARRIVALS_PER_TICK} jobs")
        jobs = []
        for entry in bucket:
            if (not isinstance(entry, dict) or entry.keys() != JOB_FIELDS
                    or any(type(field) is not int for field in entry.values())):
                raise ValueError(f"Tick {tick} requires integer cpu, memory, duration, priority, arrival and deadline")
            job = Job(**entry)
            if not (1 <= job.cpu <= 10 and 2 <= job.memory <= 18 and 2 <= job.duration <= 10
                    and job.priority in (1, 2) and job.arrival == tick
                    and 2 <= job.deadline - tick - job.duration <= 14):
                raise ValueError(f"Job at tick {tick} falls outside the benchmark trace limits")
            jobs.append(job)
        trace.append(tuple(jobs))
    return tuple(trace)


def encode_trace(trace):
    return {"schema_version": 1, "arrivals": [[asdict(job) for job in bucket] for bucket in trace]}


def read_trace(path):
    with path.open("rb") as stream:
        payload = stream.read(MAX_TRACE_BYTES + 1)
    if len(payload) > MAX_TRACE_BYTES:
        raise ValueError("Trace file exceeds the 256 KiB limit")
    return decode_trace(json.loads(payload.decode("utf-8"), object_pairs_hook=unique_object))


def write_json(path, value):
    body = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(body)
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(body)


WORKER_IDS = tuple(f"worker-{index + 1}" for index in range(NODES))


def snapshot(env, job_ids):
    """Translate the current simulator state to the same payload the HTTP API uses."""
    return {
        "schema_version": 1,
        "tick": env.tick,
        "horizon": env.horizon,
        "workers": [
            {"id": name, "cpu": cpu, "memory": memory, "running": [
                {"id": job_ids[id(job)], "cpu": job.cpu, "memory": job.memory, "remaining": finish - env.tick}
                for finish, job in running
            ]}
            for name, (cpu, memory), running in zip(WORKER_IDS, CAPACITY, env.running, strict=True)
        ],
        "queue": [{"id": job_ids[id(job)], **asdict(job)} for job in env.queue],
    }


def action_number(action, state):
    if action.get("type") == "wait":
        return 0
    if action.get("type") != "dispatch":
        raise ValueError("Policy returned an unknown action type")
    positions = {job["id"]: index for index, job in enumerate(state["queue"])}
    if action.get("job_id") not in positions or action.get("worker_id") not in WORKER_IDS:
        raise ValueError("Policy returned an action outside the current snapshot")
    return 1 + positions[action["job_id"]] * NODES + WORKER_IDS.index(action["worker_id"])


def replay(trace, engine, *, use_shadow):
    env = ClusterEnv("nominal", len(trace))
    env.reset(0, trace=trace)
    identifiers = {id(job): f"job-{tick:03}-{index:02}"
                   for tick, jobs in enumerate(trace) for index, job in enumerate(jobs)}
    agreements = 0
    model_version = None
    for _ in range(len(trace)):
        state = snapshot(env, identifiers)
        decision = engine.decide(state)
        shadow = decision["shadow"]
        if shadow["status"] != "scored":
            raise ValueError(f"Replay requires a compatible shadow model ({shadow['status']})")
        model_version = shadow["model_version"]
        agreements += decision["action"] == shadow["action"]
        action = action_number(shadow["action"] if use_shadow else decision["action"], state)
        if action >= len(env.legal_mask()) or not env.legal_mask()[action]:
            raise ValueError("Policy returned an infeasible simulator action")
        env.step(action)
        env.check_invariants()
    return env.metrics(), agreements, model_version


def compare(trace, engine):
    primary, agreements, model_version = replay(trace, engine, use_shadow=False)
    candidate, _, candidate_version = replay(trace, engine, use_shadow=True)
    if model_version != candidate_version or primary["arrivals"] != candidate["arrivals"]:
        raise RuntimeError("The two replay arms must share a model version and offered workload")
    stable_trace = json.dumps(encode_trace(trace), separators=(",", ":"), sort_keys=True)
    return {
        "schema_version": 1,
        "trace_sha256": sha256(stable_trace.encode("utf-8")).hexdigest(),
        "ticks": len(trace),
        "model_version": model_version,
        "agreement_on_primary_trajectory": {"matching_actions": agreements, "evaluated_ticks": len(trace)},
        "primary": primary,
        "candidate": candidate,
        "candidate_minus_primary": {name: candidate[name] - value for name, value in primary.items()},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write a synthetic workload trace")
    generate.add_argument("--regime", choices=REGIMES, default="nominal")
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--output", type=Path)
    run = commands.add_parser("compare", help="Compare two closed-loop policies on a trace")
    run.add_argument("--trace", type=Path, required=True)
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            if not 0 <= args.seed < 2**32:
                raise ValueError("Seed must be an unsigned 32-bit integer")
            env = ClusterEnv(args.regime, HORIZON)
            env.reset(args.seed)
            value = encode_trace(env.trace)
            decode_trace(value)
        else:
            value = compare(read_trace(args.trace), PolicyEngine(args.model))
        write_json(args.output, value)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"Replay error: {error}\n")


if __name__ == "__main__":
    main()
