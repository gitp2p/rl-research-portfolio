"""Batched periodic replenishment for four stores sharing a supplier."""

from dataclasses import dataclass

import numpy as np


STORES = 4
DAYS = 56
MAX_LEAD = 6
BASE_DEMAND = np.array([14.0, 11.0, 8.0, 6.0])
BASE_LEAD = np.array([1, 2, 3, 2], dtype=np.int32)
WEEKLY = np.array([0.88, 0.93, 0.96, 1.02, 1.10, 1.20, 0.91])
COVERAGE = np.array([1.5, 2.5, 3.5, 4.5, 5.5], dtype=np.float32)
HOLDING_COST = 0.24
LOST_COST = 2.6
PURCHASE_COST = 0.35
ORDER_COST = 0.85
FILL_TARGET = 0.92
OBSERVATIONS = STORES * (MAX_LEAD + 4) + 3
REGIMES = ("nominal", "promotion", "delay", "combined")


@dataclass(frozen=True)
class Trace:
    demand: np.ndarray
    promotion: np.ndarray
    capacity: np.ndarray
    lead: np.ndarray


def make_trace(seed, regime):
    """Draw exogenous paths up front so actions cannot change future shocks."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown workload: {regime}")
    rng = np.random.default_rng(seed)
    promotion = np.ones((DAYS, STORES), dtype=np.float32)
    strong = regime in ("promotion", "combined")
    for _ in range(6 if strong else 3):
        start = int(rng.integers(4, DAYS - 6))
        end = start + int(rng.integers(2, 6))
        store = int(rng.integers(STORES))
        multiplier = float(rng.uniform(1.6, 2.3) if strong else rng.uniform(1.15, 1.40))
        promotion[start:end, store] = multiplier
        if strong:
            adjacent = (store + 1) % STORES
            promotion[start:end, adjacent] = np.maximum(promotion[start:end, adjacent], 1 + (multiplier - 1) * 0.5)

    shock = rng.gamma(16 if not strong else 8, 1 / (16 if not strong else 8), size=DAYS)
    rate = BASE_DEMAND * WEEKLY[np.arange(DAYS) % 7, None] * promotion * shock[:, None]
    demand = rng.poisson(rate).astype(np.int32)
    supply_rng = np.random.default_rng(np.random.SeedSequence([seed, 157]))
    shortage = np.zeros(DAYS, dtype=np.bool_)
    disrupted = regime in ("delay", "combined")
    for day in range(DAYS):
        previous = shortage[day - 1] if day else False
        probability = (0.7 if previous else 0.14) if disrupted else (0.4 if previous else 0.025)
        shortage[day] = supply_rng.random() < probability
    capacity = np.where(shortage, supply_rng.integers(22, 34, DAYS), supply_rng.integers(52, 68, DAYS))
    random_delay = supply_rng.binomial(1, 0.24, size=(DAYS, STORES))
    extra_delay = shortage[:, None] * supply_rng.integers(1, 3, size=(DAYS, STORES))
    lead = np.minimum(MAX_LEAD, BASE_LEAD + random_delay + extra_delay)
    return Trace(demand, promotion, capacity.astype(np.int32), lead.astype(np.int32))


def ration(requested, capacity):
    """Share capacity proportionally and reconcile integer units by remainders."""
    totals = requested.sum(axis=1)
    allowed = np.minimum(capacity, totals)
    quotas = requested * (allowed / np.maximum(totals, 1))[:, None]
    allocated = np.floor(quotas).astype(np.int32)
    remainder = allowed - allocated.sum(axis=1)
    rank = np.argsort(-(quotas - allocated), axis=1, kind="stable")
    rows = np.arange(requested.shape[0])[:, None]
    allocated[rows, rank] += np.arange(STORES) < remainder[:, None]
    return allocated


class Inventory:
    """Synchronous demand traces, loss accounting, and exact in-transit ledger."""

    def __init__(self, seeds, regime):
        self.seeds = tuple(seeds)
        self.size = len(self.seeds)
        if not self.size:
            raise ValueError("At least one independent trace is required")
        traces = [make_trace(seed, regime) for seed in self.seeds]
        self.trace = Trace(*(np.stack([getattr(trace, name) for trace in traces], axis=1)
                             for name in ("demand", "promotion", "capacity", "lead")))
        self.day = 0
        self.start_stock = np.ceil(BASE_DEMAND * 1.7).astype(np.int32)
        self.stock = np.broadcast_to(self.start_stock, (self.size, STORES)).copy()
        self.pipeline = np.zeros((self.size, STORES, MAX_LEAD), dtype=np.int32)
        self.recent_demand = np.broadcast_to(BASE_DEMAND, (self.size, STORES)).copy()
        self.demand_total = np.zeros_like(self.stock)
        self.sales_total = np.zeros_like(self.stock)
        self.stockout_days = np.zeros_like(self.stock)
        self.order_total = np.zeros_like(self.stock)
        self.average_stock = np.zeros_like(self.stock)
        self.cost_total = np.zeros((self.size, 4), dtype=np.float64)
        self.rationing_days = np.zeros(self.size, dtype=np.int32)
        self.rows = np.arange(self.size)[:, None]
        self.stores = np.arange(STORES)

    def forecast(self):
        seasonal = BASE_DEMAND * WEEKLY[self.day % 7] * self.trace.promotion[self.day]
        return 0.70 * seasonal + 0.30 * self.recent_demand

    def observe(self):
        if self.day >= DAYS:
            return np.zeros((self.size, OBSERVATIONS), dtype=np.float32)
        day = self.day
        store_data = np.concatenate((self.stock[:, :, None] / 60,
                                     self.pipeline / 45,
                                     self.recent_demand[:, :, None] / 25,
                                     self.trace.promotion[day, :, :, None] - 1,
                                     self.forecast()[:, :, None] / 25), axis=-1)
        global_data = np.column_stack((self.trace.capacity[day] / 65,
                                       np.full(self.size, (DAYS - day) / DAYS),
                                       np.full(self.size, WEEKLY[day % 7])))
        return np.concatenate((store_data.reshape(self.size, -1), global_data), axis=1).astype(np.float32)

    def step(self, coverage):
        """Order before observing today's realized demand and new order lead times."""
        day = self.day
        if day >= DAYS:
            raise ValueError("The replenishment horizon has closed")
        days_left = DAYS - day
        target = np.ceil(np.clip(coverage, 0, days_left) * self.forecast()).astype(np.int32)
        requested = np.maximum(target - self.stock - self.pipeline.sum(axis=-1), 0)
        requested[:, BASE_LEAD >= days_left] = 0
        shipped = ration(requested, self.trace.capacity[day])
        self.rationing_days += shipped.sum(axis=1) < requested.sum(axis=1)
        self.order_total += shipped
        self.pipeline[self.rows, self.stores, self.trace.lead[day] - 1] += shipped

        demand = self.trace.demand[day]
        sold = np.minimum(self.stock, demand)
        lost = demand - sold
        self.stock -= sold
        self.recent_demand = 0.76 * self.recent_demand + 0.24 * demand
        self.demand_total += demand
        self.sales_total += sold
        self.average_stock += self.stock
        self.stockout_days += lost > 0
        costs = np.stack((HOLDING_COST * self.stock.sum(axis=1),
                          LOST_COST * lost.sum(axis=1),
                          PURCHASE_COST * shipped.sum(axis=1),
                          ORDER_COST * (shipped > 0).sum(axis=1)), axis=1)
        self.cost_total += costs
        self.day += 1
        self.stock += self.pipeline[:, :, 0]
        self.pipeline[:, :, :-1] = self.pipeline[:, :, 1:]
        self.pipeline[:, :, -1] = 0
        # A negative residual means the target is being exceeded on this day.
        service_residual = lost.sum(axis=1) - (1 - FILL_TARGET) * demand.sum(axis=1)
        return self.observe(), costs.sum(axis=1), service_residual

    def metrics(self):
        closing = self.stock + self.pipeline.sum(axis=-1)
        if not np.array_equal(self.start_stock + self.order_total, closing + self.sales_total):
            raise RuntimeError("The store-level stock and shipment ledger did not balance")
        total_demand = self.demand_total.sum(axis=1)
        total_sales = self.sales_total.sum(axis=1)
        site_fill = self.sales_total / np.maximum(self.demand_total, 1)
        metrics = []
        for i, seed in enumerate(self.seeds):
            metrics.append({
                "trace_seed": int(seed),
                "cost_per_day": float(self.cost_total[i].sum() / DAYS),
                "cost_components_per_day": dict(zip(("holding", "lost_sales", "purchase", "order"),
                                                    (self.cost_total[i] / DAYS).tolist(), strict=True)),
                "fill_rate": float(total_sales[i] / max(1, total_demand[i])),
                "worst_store_fill": float(site_fill[i].min()),
                "store_fill_rates": site_fill[i].tolist(),
                "demand_units": int(total_demand[i]),
                "lost_units": int(total_demand[i] - total_sales[i]),
                "orders_units": int(self.order_total[i].sum()),
                "ending_inventory_units": int(closing[i].sum()),
                "mean_network_stock": float(self.average_stock[i].sum() / DAYS),
                "stockout_store_days": int(self.stockout_days[i].sum()),
                "supplier_rationing_days": int(self.rationing_days[i]),
            })
        return metrics
