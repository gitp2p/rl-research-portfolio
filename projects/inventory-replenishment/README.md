# Inventory replenishment across a constrained retail network

Four stores replenish one SKU from a supplier with shared order capacity. This benchmark asks whether reinforcement learning can control ordering costs and stockouts when promotions and supplier delays change the demand and supply seen during training. All demand, capacity, lead times, and costs are synthetic.

## Results

| Policy | Cost units per day ↓ | Mean fill ↑ | Mean worst-store fill ↑ | Combined-shift fill ↑ |
| --- | ---: | ---: | ---: | ---: |
| Uniform order-up-to, cost tuned | 40.71 | 86.22% | 73.96% | 80.16% |
| Uniform order-up-to, service tuned | 40.45 | 87.90% | 76.60% | 81.88% |
| Lead-aware order-up-to, both calibrations | **39.10** | 87.72% | 84.34% | 81.22% |
| PPO | 39.89 | 88.76% | 84.55% | 82.46% |
| PPO with a service target | 40.45 | **92.04%** | **86.54%** | **86.12%** |

Service-targeted PPO improved mean fill by **3.28 percentage points** over PPO (95% paired seed bootstrap interval **+2.24 to +4.32**). Daily cost was 0.56 units higher on average, with a paired interval of −0.30 to +1.34. The strongest cost baseline, a lead-aware order-up-to policy, averaged **39.10 cost units per day**. Service-targeted PPO paid 1.35 more cost units per day than that baseline and filled 4.32 percentage points more demand on the mean trace.

The service target was **soft**. Service-targeted PPO met 92% when averaging fill rates equally across traces. Fill reached **91.86%** when weighted by demand volume and **86.12%** under the combined shift.

![Cost, unit fill rate, and worst-store fill by demand and supplier regime](results/replenishment-results.png)

[Per-run telemetry and calibration grid](results/full-run.json) · [Aggregates and paired uncertainty](results/summary.json)

## Simulator and policy decisions

- **Period and stock ledger.** Each period has 56 daily decisions. The controller observes opening stock, dated receipts already in transit, a demand forecast, that day's promotion and order quota, and time remaining. It orders before observing realized demand or the new shipment's lead time. Demand uses opening stock, with unmet units counted as lost sales. Receipts due the next morning become available after the day closes. The simulator checks that opening inventory plus orders matches sales plus closing inventory at each store.
- **Demand and supply.** Store-specific weekly profiles, promotion multipliers, shared Gamma demand shocks, and conditional Poisson arrivals create correlated unit demand. Stores have base lead times of one to three days. A Markov supplier shortage lowers order capacity and can extend lead times to six days. An exogenous trace is fixed before decisions, so every policy sees the same realized demand and supply for a given scenario and seed.
- **Ordering and rationing.** A policy selects days of demand coverage separately for each store. Requests equal coverage times forecast minus inventory position, rounded to a nonnegative integer. Inventory position includes both on-hand and in-transit units. The simulator allocates a constrained integer quota in proportion to requests, breaking fractional ties by store order. Both heuristics and learned policies use the same allocator.
- **Cost and deadline.** Daily cost is 0.24 per unit held at closing before receipts, 2.60 per lost sale, 0.35 per shipped unit, and 0.85 per store that receives a shipment commitment. Initial stock is sunk. The 56-day horizon is visible, order targets are capped by time remaining, and orders that cannot arrive by the final selling day under nominal lead times are disallowed. The ending inventory metric includes on-hand and in-transit units. There is no terminal salvage credit or purchase refund.

The causal forecast blends the calendar-and-promotion estimate (70%) with an exponentially weighted history of realized demand (30%). The simulator reveals all requested demand, including units lost during stockouts, after each day. A retail deployment with sales-only records would need a separate method to estimate censored demand and validate lead-time forecasts.

## Research protocol

| Stage | Design |
| --- | --- |
| Calibration | Evaluate 21 uniform coverage settings and 17 lead-aware settings on 48 dedicated nominal traces. The latter use each store's nominal lead time plus a common buffer. For each family choose the lowest-cost setting and the lowest-cost setting with mean fill at least 92%. The two lead-aware objectives selected the same target vector `[3.25, 4.25, 5.25, 4.25]`. |
| Training | Five paired seeds × two PPO variants × 84 updates × 32 complete episodes, or **1,505,280 training decisions**. Both variants train only on nominal traces. A shared actor with four categorical action heads selects coverage, and two value heads estimate discounted negative operating cost and negative service shortfall. |
| Service objective | The service residual is `lost_units − 0.08 × offered_units`, summed across stores. Standard PPO uses only operating cost in its policy advantage. The service-targeted variant uses the same PPO update with a nonnegative multiplier on the service advantage. The multiplier rises when the batch misses the target and falls when it exceeds it. |
| Final evaluation | Freeze the greedy policy after training. Use 64 held-out traces per regime for **2,560 learned-policy evaluations**. Score nominal conditions, heavier promotions, supplier delays, and both disruptions at once. The archive also includes 1,024 scripted evaluations, with 256 repeated because the two lead-aware calibrations selected the same policy. |

Mean fill is units fulfilled divided by offered units per trace, averaged equally over traces. Worst-store fill is the minimum of the four store-level ratios per trace, then averaged over traces. Volume-weighted fill divides total fulfilled units by total offered units. Reported intervals resample five paired training seeds on the fixed evaluation suites. They do not quantify uncertainty over a real demand population. The study covers a single SKU and supplier, fixed initial inventory, no store transfers, and known scheduled receipts once an order enters the pipeline.

## Reproduce

The archived run used Python 3.13.3 and PyTorch 2.10 on Apple silicon CPU. From this directory:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiment.py --profile full --workers 3 --output reproduced-full-run.json
.venv/bin/python report.py --input reproduced-full-run.json --summary reproduced-summary.json --figure reproduced-figure.png
```

Use `--profile pilot --output reproduced-pilot.json` for a shorter exercise with separate seeds. A second full run reproduced every learned-policy evaluation and training-history entry exactly on the reference environment. Duration is recorded separately.

The implementations are in [environment.py](environment.py), [experiment.py](experiment.py), and [report.py](report.py). The project was developed and run with Codex. Background: [OR-Gym and operations research benchmarks](https://arxiv.org/abs/2008.06319) and [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347).
