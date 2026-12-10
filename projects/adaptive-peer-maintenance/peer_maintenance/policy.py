"""Budget policy with a deterministic fallback and conservative TD estimates."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from math import sqrt

from .schema import Feedback, State


BUDGETS = (0, 1, 2, 4)
MODES = ("baseline", "adaptive")
MIN_SAMPLES = 12
LEARNING_RATE = 0.10
DISCOUNT = 0.80
VALUE_LIMIT = 5.0
SAMPLE_LIMIT = 1_000_000


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float = 0.0
    count: int = 0


def state_key(state: State) -> int:
    """Encode telemetry into a bounded key space of 192 states per node."""
    neighbors = bisect_left((2, 8, 32), state.neighbors)
    lost = bisect_left((0, 2), state.lost)
    pending = bisect_left((0, 1, 3), state.pending)
    headroom = bisect_left((0, 1, 3), state.headroom)
    return ((neighbors * 3 + lost) * 4 + pending) * 4 + headroom


def feasible_budgets(state: State, max_budget: int) -> tuple[int, ...]:
    cap = min(state.pending, state.headroom, max_budget)
    return tuple(action for action in BUDGETS if action <= cap)


def choose_budget(state: State, max_budget: int, mode: str,
                  estimates: Mapping[int, Estimate]) -> tuple[int, str]:
    legal = feasible_budgets(state, max_budget)
    if state.neighbors <= 2 or state.lost >= 3:
        return legal[-1], "guardrail"

    threshold = 2 if 0 < state.lost and state.lost * 8 >= state.neighbors else 1
    baseline = max(action for action in legal if action <= threshold)
    if mode != "adaptive" or baseline == 0:
        return baseline, "baseline"

    reference = estimates.get(baseline, Estimate())
    if reference.count < MIN_SAMPLES:
        return baseline, "baseline"

    # Confidence-like padding is an abstention heuristic, not a statistical interval.
    reference_upper = reference.value + 0.25 / sqrt(reference.count) + 0.05
    alternatives = (
        (candidate.value - 0.25 / sqrt(candidate.count), action)
        for action in legal if action < baseline
        if (candidate := estimates.get(action, Estimate())).count >= MIN_SAMPLES
    )
    score, action = max(alternatives, default=(float("-inf"), baseline), key=lambda item: (item[0], -item[1]))
    if score > reference_upper:
        return action, "adaptive"
    return baseline, "baseline"


def update_estimate(current: Estimate, before_neighbors: int, observed: Feedback,
                    next_estimates: Mapping[int, Estimate], max_budget: int) -> Estimate:
    after = observed.next_state
    neighbor_change = max(-1.0, min(1.0, (after.neighbors - before_neighbors) / max(1, before_neighbors)))
    repair_share = observed.successful_repairs / BUDGETS[-1]
    message_cost = min(observed.control_messages, 128) / 128
    loss_share = min(after.lost, 16) / 16
    reward = 0.40 * repair_share + 0.25 * neighbor_change - 0.20 * message_cost - 0.15 * loss_share
    supported = (
        next_estimates[action].value for action in feasible_budgets(after, max_budget)
        if action in next_estimates and next_estimates[action].count >= MIN_SAMPLES
    )
    target = reward + DISCOUNT * max(supported, default=0.0)
    value = current.value + LEARNING_RATE * (target - current.value)
    return Estimate(max(-VALUE_LIMIT, min(VALUE_LIMIT, value)), min(SAMPLE_LIMIT, current.count + 1))
