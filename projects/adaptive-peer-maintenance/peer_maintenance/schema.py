"""Strict, versioned contracts for the optional maintenance controller."""

from dataclasses import dataclass
import re


MAX_COUNTER = 65_535
MAX_EPOCH = 2**53 - 1
NODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
DECISION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


class InvalidInput(ValueError):
    """The request does not satisfy the public version 1 contract."""


def validate_node_id(value: str) -> str:
    if not isinstance(value, str) or not NODE_ID.fullmatch(value):
        raise InvalidInput("Invalid node identifier")
    return value


def _fields(payload, names: tuple[str, ...]) -> None:
    if not isinstance(payload, dict) or payload.keys() != set(names):
        raise InvalidInput("Unexpected or missing fields")


def _integer(value, name: str, lower: int = 0, upper: int = MAX_COUNTER) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise InvalidInput(f"{name} must be an integer from {lower} through {upper}")
    return value


def _version(value) -> None:
    if type(value) is not int or value != 1:
        raise InvalidInput("Unsupported schema version")


@dataclass(frozen=True, slots=True)
class State:
    neighbors: int
    lost: int
    pending: int
    headroom: int


def parse_state(payload) -> State:
    names = ("neighbors", "lost", "pending", "headroom")
    _fields(payload, names)
    return State(*(_integer(payload[name], name) for name in names))


@dataclass(frozen=True, slots=True)
class LeaseRequest:
    epoch: int
    state: State


def parse_lease(payload) -> LeaseRequest:
    _fields(payload, ("schema_version", "epoch", "state"))
    _version(payload["schema_version"])
    return LeaseRequest(_integer(payload["epoch"], "epoch", 1, MAX_EPOCH), parse_state(payload["state"]))


@dataclass(frozen=True, slots=True)
class Feedback:
    decision_id: str
    applied_budget: int
    successful_repairs: int
    control_messages: int
    next_state: State


def parse_feedback(payload) -> Feedback:
    _fields(payload, ("schema_version", "decision_id", "applied_budget", "successful_repairs",
                      "control_messages", "next_state"))
    _version(payload["schema_version"])
    decision_id = payload["decision_id"]
    if not isinstance(decision_id, str) or not DECISION_ID.fullmatch(decision_id):
        raise InvalidInput("Invalid decision identifier")
    applied = _integer(payload["applied_budget"], "applied_budget", 0, 4)
    successful = _integer(payload["successful_repairs"], "successful_repairs", 0, applied)
    control = _integer(payload["control_messages"], "control_messages")
    return Feedback(decision_id, applied, successful, control, parse_state(payload["next_state"]))
