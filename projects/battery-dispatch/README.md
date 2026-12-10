# Battery dispatch under demand charges

This study asks whether a battery controller trained across several workload settings transfers to larger shifts in peak timing, solar production, and electricity rates. It compares two masked PyTorch Double DQN policies with three causal controls and an exact planner with perfect foresight.

## Results

The calibrated peak-shaving rule was the lowest-cost causal policy. It reduced mean cost by **6.79%** versus no dispatch, compared with **10.53%** for the perfect-foresight bound. Both learned policies cost slightly more than no dispatch on average. Domain randomization changed mean cost on the three shifted regimes by **+0.39** units per episode, with a 95% paired interval of **−0.57 to +1.21**.

| Policy | Nominal | Peak shift | Solar shift | Tariff shift | Mean cost | Mean peak (kW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No dispatch | 116.86 | 133.80 | 105.27 | 146.94 | 125.72 | 14.18 |
| Price arbitrage | 112.39 | 129.94 | 104.40 | 141.52 | 122.06 | 14.50 |
| Calibrated peak shaving | **108.41** | **125.67** | **99.95** | **134.69** | **117.18** | **11.71** |
| Nominal Double DQN | 115.71 | 134.54 | 106.30 | 148.41 | 126.24 | 14.00 |
| Randomized Double DQN | 116.47 | 134.57 | 106.81 | 149.05 | 126.72 | 14.20 |
| Exact planner with perfect foresight | 105.12 | 122.21 | 94.83 | 127.78 | 112.48 | 11.08 |

The nominal learner reduced average peak only slightly and added 1.21 units of wear per episode. The randomized learner added 1.02 units of wear while averaging a higher peak than idle. The calibrated rule lowered the demand-charge component from **47.23 to 39.01**, with **1.05** units of battery wear included in total cost. It is the preferred causal policy on this evaluation suite.

![Held-out billing costs, savings versus idle, and the paired effect of randomization](results/battery-results.png)

[Per-episode results and training histories](results/full-run.json) · [Cost components, tail costs, and intervals](results/summary.json)

## Operating model

- **Dispatch.** A 16 kWh battery starts at 8 kWh. Each hour, the controller selects a change in stored energy of −4, −2, 0, +2, or +4 kWh. A legal-action mask enforces capacity and reserves enough remaining time to restore 8 kWh at the end of the 48-hour episode. Charge and discharge efficiency are 90% each. Grid import is nonnegative and surplus is curtailed.
- **Cost.** Each episode totals imported energy at the current time-of-use rate, a charge on the maximum realized import, and wear at 0.026 synthetic cost units per internal kWh moved. Incremental peak charges telescope to the final demand charge, so summed rewards equal negative total cost. The 48-hour billing window is a model simplification.
- **Causal observations.** The 13 input features include current demand, solar, tariff, state of charge, realized import peak, hour and remaining time, and summaries of recent net load. Future realizations are hidden from learned and heuristic policies. The frozen evaluator generates the complete exogenous trace before any policy acts.
- **Controls.** No dispatch holds the battery idle. Price arbitrage charges at or below 0.13 and discharges at or above 0.29. Peak shaving targets the larger of a calibrated threshold and the import peak already reached. The two active rules use the same terminal viability mask as the learned policies.

### Exact planner

The dynamic program uses state `(hour, state of charge, peak import so far)`. Import is represented in integer units of 1/45 kW, which preserves all possible peaks on each trace exactly. For each feasible action the solver sums imported energy and wear with the value of the next state. It charges for the final peak at the terminal state and assigns infinite cost to any ending charge other than 8 kWh. The optimizer can see the whole trace, so its cost is a lower bound for causal policies under this model. Its chosen actions are replayed in the same simulator, where the cost must reconcile exactly to floating-point tolerance.

## Experimental protocol

| Stage | Recorded protocol |
| --- | --- |
| Nominal training | Online interactions with traces from nominal simulator parameters |
| Domain randomization | An equal-probability mixture of nominal and three milder training variations in peak timing, solar, and tariff |
| Matched optimization | 6 paired training seeds, 65,536 transitions per method and seed, identical masked Double DQN networks and hyperparameters |
| Control calibration | Select a single peak-shaving threshold from nine candidates between 7.5 and 15.5 kW on 12 separate development traces per training regime. This selected 10.5 kW. |
| Frozen evaluation | 24 reset seeds (83,000–83,023) in each of four regimes, shared across policies. Stronger peak, solar, and tariff shift parameters are reserved for evaluation. |

The learning loop uses eight synchronous environments, replay sampled in batches of 128, a 1,024-transition warmup, and a separate target network. The discount is 1 and the training reward is scaled by 0.1, preserving the undiscounted bill objective. Evaluation reports unscaled costs. Bootstrap intervals resample matched training seeds and condition on the fixed evaluation traces. Average and tail costs describe a generated system with one site, a linear wear proxy, and no export revenue.

## Reproduce

The reference run used Python 3.13 and PyTorch 2.10 on Apple silicon CPU. From this directory:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiment.py --profile full --workers 3 --output reproduced-full.json
.venv/bin/python report.py --input reproduced-full.json --summary reproduced-summary.json --figure reproduced-figure.png
```

For a short walkthrough, use `--profile pilot --output reproduced-pilot.json`. The pilot exercises the simulator, training, and oracle reconciliation on separate seeds with a smaller interaction budget. A second full CPU run reproduced the calibration, training histories, and all **1,536 evaluation episodes** exactly apart from timing. Every evaluated policy finished at 8 kWh and matched or exceeded the oracle cost.

The simulator, experiment, and analysis were developed and run with Codex. Background on the motivating problem is available in the [NREL System Advisor Model dispatch guide](https://sam.nrel.gov/images/web_page_files/sam-help-2024-12-12.pdf#page=311). The learned policies implement [Double DQN](https://arxiv.org/abs/1509.06461).
