"""Synthetic behind-the-meter dispatch with an exact, same-physics bill oracle."""

from dataclasses import dataclass
from math import cos, isclose, pi, sin
from operator import index

import numpy as np


REGIMES = ("nominal", "peak_shift", "solar_shift", "tariff_shift")
TRAIN_REGIMES = ("train", "train_peak", "train_solar", "train_tariff")
SOC_UNIT_KWH = 2.0
MAX_SOC = 8
INITIAL_SOC = 4
ACTION_DELTAS = (-2, -1, 0, 1, 2)
ACTION_COUNT = len(ACTION_DELTAS)
WAIT_ACTION = ACTION_DELTAS.index(0)
OBS_DIM = 13
WEAR_RATE = 0.026  # currency units per kWh of internal throughput

# With 90% charge and discharge efficiency, one 2 kWh SoC unit charges
# from 20/9 kWh or delivers 9/5 kWh. Integer 1/45 kW import ticks preserve
# every possible peak exactly in the dynamic program.
GRID_SCALE = 45
GRID_OFFSETS = tuple(delta * (100 if delta >= 0 else 81) for delta in ACTION_DELTAS)


@dataclass(frozen=True, slots=True)
class Workload:
    peak_hour: float = 18.0
    peak_height: float = 5.3
    solar_capacity: float = 6.0
    solar_center: float = 12.5
    cloud_probability: float = 0.08
    high_start: int = 16
    high_end: int = 22
    high_price: float = 0.34
    low_price: float = 0.11
    demand_rate: float = 2.8


_NOMINAL = Workload()
WORKLOADS = {
    "nominal": _NOMINAL,
    "train": _NOMINAL,
    "train_peak": Workload(peak_hour=16.0, peak_height=6.6),
    "train_solar": Workload(solar_capacity=5.5, solar_center=13.5, cloud_probability=0.15),
    "train_tariff": Workload(high_start=14, high_end=20, high_price=0.37, demand_rate=3.4),
    "peak_shift": Workload(peak_hour=13.0, peak_height=10.5),
    "solar_shift": Workload(solar_capacity=9.4, solar_center=15.0, cloud_probability=0.34),
    "tariff_shift": Workload(high_start=10, high_end=17, high_price=0.46, low_price=0.075, demand_rate=5.0),
}


@dataclass(frozen=True, slots=True)
class Trace:
    demand: np.ndarray
    solar: np.ndarray
    price: np.ndarray
    demand_rate: float


def make_trace(regime: str, horizon: int, seed: int) -> Trace:
    """Generate the full exogenous trace before a policy acts."""
    scenario = WORKLOADS[regime]
    rng = np.random.default_rng(seed)
    hour = np.arange(horizon) % 24
    days = (horizon + 23) // 24
    day_index = np.arange(horizon) // 24
    daily_scale = rng.uniform(0.82, 1.20, size=days)[day_index]
    daily_timing = rng.normal(0.0, 1.15, size=days)[day_index]
    load = 6.3 + 3.4 * np.exp(-0.5 * ((hour - 12.0) / 4.6) ** 2)
    load += daily_scale * scenario.peak_height * np.exp(
        -0.5 * ((hour - scenario.peak_hour - daily_timing) / 2.3) ** 2
    )
    load += rng.normal(0.0, 0.65, size=horizon)
    # Small unannounced surges make a clock-only dispatch brittle.
    surge = (rng.random(horizon) < 0.06) & (hour >= 8) & (hour <= 21)
    load += surge * rng.uniform(2.0, 4.3, size=horizon)
    demand = np.maximum(1, np.rint(load)).astype(np.int64)

    daylight = np.clip(np.cos(pi * (hour - scenario.solar_center) / 12), 0.0, 1.0)
    clouds = np.where(rng.random(horizon) < scenario.cloud_probability, 0.30, 1.0)
    solar_day_scale = rng.uniform(0.75, 1.17, size=days)[day_index]
    solar = np.rint(scenario.solar_capacity * daylight * clouds * solar_day_scale).astype(np.int64)
    price = np.where(
        (hour >= scenario.high_start) & (hour < scenario.high_end), scenario.high_price,
        np.where((hour < 7) | (hour >= 23), scenario.low_price, 0.19),
    ).astype(np.float64)
    for series in (demand, solar, price):
        series.flags.writeable = False
    return Trace(demand, solar, price, scenario.demand_rate)


def _valid_actions(soc: int, remaining_after_action: int) -> tuple[bool, ...]:
    return tuple(
        0 <= soc + delta <= MAX_SOC and abs(INITIAL_SOC - soc - delta) <= 2 * remaining_after_action
        for delta in ACTION_DELTAS
    )


def _grid_units(net_load: int, action: int) -> int:
    return max(0, net_load * GRID_SCALE + GRID_OFFSETS[action])


class DispatchEnv:
    """One-hour battery decisions with a fixed start and end state of charge."""

    def __init__(self, regime: str, horizon: int = 48):
        if regime not in WORKLOADS:
            raise ValueError(f"Unknown dispatch regime: {regime!r}")
        self.regime = regime
        self.horizon = index(horizon)
        if not 1 <= self.horizon <= 336:
            raise ValueError("Dispatch horizon must be between 1 and 336 hours")
        self.done = True

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        self.seed = index(seed)
        self.trace = make_trace(self.regime, self.horizon, self.seed)
        self.t = 0
        self.soc = INITIAL_SOC
        self.peak_units = 0
        self.natural_peak = 0
        self.energy_cost = self.demand_cost = self.wear_cost = 0.0
        self.import_kwh = self.curtailed_kwh = self.throughput_kwh = 0.0
        self.done = False
        self.net_load = self.trace.demand - self.trace.solar
        self.net_load.flags.writeable = False
        return self._observation(), self.action_mask()

    def action_mask(self) -> np.ndarray:
        if self.done:
            return np.array([False, False, True, False, False], dtype=np.bool_)
        return np.array(_valid_actions(self.soc, self.horizon - self.t - 1), dtype=np.bool_)

    def _observation(self) -> np.ndarray:
        if self.done:
            return np.zeros(OBS_DIM, dtype=np.float32)
        t = self.t
        hour_angle = 2 * pi * (t % 24) / 24
        previous_net = int(self.net_load[t - 1]) if t else 0
        recent_net = float(np.mean(self.net_load[max(0, t - 6):t])) if t else 0.0
        return np.array((
            self.soc / MAX_SOC, self.peak_units / (32 * GRID_SCALE), self.trace.demand[t] / 32,
            self.trace.solar[t] / 32, self.net_load[t] / 32, sin(hour_angle), cos(hour_angle),
            self.trace.price[t] / 0.5, self.trace.demand_rate / 8, (self.horizon - t) / self.horizon,
            previous_net / 32, recent_net / 32, self.natural_peak / 32,
        ), dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, float, bool]:
        if self.done:
            raise RuntimeError("Reset the dispatch environment before stepping")
        action = index(action)
        if not 0 <= action < ACTION_COUNT or not _valid_actions(self.soc, self.horizon - self.t - 1)[action]:
            raise ValueError(f"Infeasible dispatch action {action} at hour {self.t}")

        delta = ACTION_DELTAS[action]
        net_load = int(self.net_load[self.t])
        draw_units = _grid_units(net_load, action)
        draw = draw_units / GRID_SCALE
        new_peak = max(draw_units, self.peak_units)
        energy = draw * float(self.trace.price[self.t])
        demand = (new_peak - self.peak_units) / GRID_SCALE * self.trace.demand_rate
        throughput = abs(delta) * SOC_UNIT_KWH
        wear = throughput * WEAR_RATE

        self.soc += delta
        self.peak_units = new_peak
        self.natural_peak = max(self.natural_peak, net_load)
        self.energy_cost += energy
        self.demand_cost += demand
        self.wear_cost += wear
        self.import_kwh += draw
        self.curtailed_kwh += max(0, -net_load * GRID_SCALE - GRID_OFFSETS[action]) / GRID_SCALE
        self.throughput_kwh += throughput
        self.t += 1
        self.done = self.t == self.horizon
        return self._observation(), self.action_mask(), -(energy + demand + wear), self.done

    def metrics(self) -> dict[str, float | bool]:
        total = self.energy_cost + self.demand_cost + self.wear_cost
        return {
            "total_cost": total, "energy_cost": self.energy_cost, "demand_cost": self.demand_cost,
            "wear_cost": self.wear_cost, "peak": self.peak_units / GRID_SCALE,
            "no_battery_peak": float(self.natural_peak), "import_kwh": self.import_kwh,
            "curtailed_kwh": self.curtailed_kwh, "throughput_kwh": self.throughput_kwh,
            "cycles": self.throughput_kwh / (2 * MAX_SOC * SOC_UNIT_KWH),
            "soc_end_kwh": self.soc * SOC_UNIT_KWH, "terminal_soc_ok": self.done and self.soc == INITIAL_SOC,
        }


def heuristic(env: DispatchEnv, name: str, *, peak_target_kw: float = 11.5) -> int:
    """Causal controls use current readings, the realized peak, and fixed thresholds."""
    if name not in {"idle", "arbitrage", "peak_shaving"}:
        raise ValueError(f"Unknown dispatch control: {name!r}")
    actions = np.flatnonzero(env.action_mask()).tolist()
    if len(actions) == 1:
        return int(actions[0])
    # If hard terminal restoration forces a signed action, move only as much as needed.
    if WAIT_ACTION not in actions or name == "idle":
        return min(actions, key=lambda action: abs(ACTION_DELTAS[action]))

    current_net = int(env.net_load[env.t])
    price = float(env.trace.price[env.t])
    charges = [action for action in actions if ACTION_DELTAS[action] > 0]
    discharges = [action for action in actions if ACTION_DELTAS[action] < 0]
    grid = {action: _grid_units(current_net, action) for action in actions}
    # Discount excess discharge that would be curtailed. The rule is causal.
    best_discharge = min([WAIT_ACTION, *discharges], key=lambda action: (grid[action], abs(ACTION_DELTAS[action])))
    if name == "arbitrage":
        if price <= 0.13 and charges:
            return max(charges)
        return best_discharge if price >= 0.29 else WAIT_ACTION

    target = max(int(round(peak_target_kw * GRID_SCALE)), env.peak_units)
    if grid[WAIT_ACTION] > target:
        meeting_target = [action for action in discharges if grid[action] <= target]
        return max(meeting_target) if meeting_target else best_discharge
    if price <= 0.19:
        feasible_charges = [action for action in charges if grid[action] <= target]
        if feasible_charges:
            return max(feasible_charges)
    return WAIT_ACTION


def oracle(env: DispatchEnv) -> dict:
    """Minimize the bill using full trace foresight and the same action constraints.

    State is (hour, battery SoC, realized import peak). Every possible peak
    belongs to the finite set of import draws for this trace and action set.
    The terminal value assesses the peak charge once. Its contribution in
    the simulator instead accrues as exact increments.
    """
    if env.done or env.t != 0:
        raise ValueError("Reset the environment before solving its full trace")
    draws = np.maximum(0, env.net_load[:, None] * GRID_SCALE + np.array(GRID_OFFSETS))
    peaks = np.unique(np.concatenate((np.array([0]), draws.ravel())))
    draw_indices = np.searchsorted(peaks, draws)
    peak_indices = np.arange(len(peaks))
    shape = (MAX_SOC + 1, len(peaks))
    values = np.full(shape, np.inf)
    values[INITIAL_SOC, :] = env.trace.demand_rate * peaks / GRID_SCALE
    actions = np.empty((env.horizon, *shape), dtype=np.uint8)
    socs = np.arange(MAX_SOC + 1)
    for t in range(env.horizon - 1, -1, -1):
        costs = np.full((ACTION_COUNT, *shape), np.inf)
        for action, delta in enumerate(ACTION_DELTAS):
            landing = socs + delta
            legal = ((landing >= 0) & (landing <= MAX_SOC)
                     & (abs(landing - INITIAL_SOC) <= 2 * (env.horizon - t - 1)))
            updated_peak = np.maximum(peak_indices, draw_indices[t, action])
            mark = draws[t, action] / GRID_SCALE * env.trace.price[t]
            mark += abs(delta) * SOC_UNIT_KWH * WEAR_RATE
            costs[action, legal] = mark + values[landing[legal, None], updated_peak[None, :]]
        actions[t] = np.argmin(costs, axis=0)
        values = np.min(costs, axis=0)

    replay = DispatchEnv(env.regime, env.horizon)
    replay.reset(env.seed)
    schedule = []
    for t in range(env.horizon):
        peak_index = int(np.searchsorted(peaks, replay.peak_units))
        action = int(actions[t, replay.soc, peak_index])
        replay.step(action)
        schedule.append(action)
    bill = replay.metrics()
    if not bill["terminal_soc_ok"] or not isclose(bill["total_cost"], values[INITIAL_SOC, 0], abs_tol=1e-9):
        raise RuntimeError("Dynamic program cost does not reconcile with simulator replay")
    return {**bill, "actions": schedule}
