# Reinforcement Learning Systems and Benchmarks

Two deployable RL systems cover batch job scheduling and live peer network maintenance. Both include Docker quickstarts and automated integration checks. Six RL benchmarks include training code, baseline comparisons, and recorded results.

## Cluster Shadow Scheduler

An authenticated decision API recommends batch job placements within CPU and memory limits, records decisions for safe retries, and scores a trained RL policy in shadow mode. The replay CLI compares deadline misses, queue wait, and resource utilization on the same workload.

- [Start the service with Docker](projects/cluster-scheduling/service/#start-with-docker)
- [Read the HTTP API contract](projects/cluster-scheduling/service/#http-contract)
- [Replay a workload](projects/cluster-scheduling/service/#replay-a-workload)
- [Contribute a policy, trace, or integration](CONTRIBUTING.md)

## Adaptive Peer Maintenance with RL

A live TLS peer network relays events across nodes and retries delivery from a durable queue. A Q-learning controller uses feedback from actual repairs to learn maintenance budgets, subject to health and resource limits. GitHub Actions verifies multi-hop delivery, controller downtime, and recovery after peer replacement.

- [Start the peer network with Docker](projects/adaptive-peer-maintenance/#run-the-full-system)
- [Inspect policy decisions and rollout controls](projects/adaptive-peer-maintenance/#policy-and-rollout)

## Operations RL

| Study | Decision and constraints | Evidence |
| --- | --- | --- |
| [Cluster job scheduling](projects/cluster-scheduling/) | Place queued jobs across heterogeneous workers under CPU and memory limits, deadlines, and bursty arrivals. | **32,768 logged decisions** and six training strategies. CQL improved on offline Double DQN, while online adaptation regressed and the priority/deadline heuristic led overall. |
| [Multi-location inventory replenishment](projects/inventory-replenishment/) | Replenish four stores under variable supplier capacity, delivery lead times, and a network fill-rate target. | Service-targeted PPO raised average fill from **88.76% to 92.04%** versus cost-only PPO. Volume-weighted fill was **91.86%**, and the lead-aware reorder rule had the lowest cost. |
| [Battery dispatch under demand charges](projects/battery-dispatch/) | Charge and discharge a site battery under capacity, power, and terminal state-of-charge constraints. | Calibrated peak shaving saved **6.79%** versus idle, and the exact cost bound showed **10.53%** potential savings. Neither Double DQN policy beat idle on average. |

## RL methods and benchmarks

| Study | Experimental design | Main finding |
| --- | --- | --- |
| [FrozenLake: exact policy audit](projects/frozenlake/) | Tabular Q-learning, 10 seeds, 5,000 held-out rollouts per policy, and an exact finite-horizon planner. | The learned policy averaged **73.14% exact success**, 1.28 points below the optimum for this map. |
| [CartPole: PPO under dynamics shifts](projects/deep-rl/) | PyTorch actor-critic, 8 paired seeds, and 524,288 transitions per trained policy. | Dynamics randomization raised mean return from **307.4 to 377.6 steps** across four shifted settings. A fixed controller reached the 500-step cap. |
| [Navigation: adaptive curriculum](projects/adaptive-curriculum/) | Goal-conditioned SARSA with 4 schedulers, paired seeds, and evaluation on unseen maps. | Uniform task sampling scored **47.11%** on held-out maps. Learning progress scored **42.23%**, with an interval for the difference that includes zero. |

## Reproduce the studies

Read each study for its run commands, seed allocation, per-run results, and limitations. The paired intervals describe variation across training seeds for the evaluation suites used in each study. Each experiment documents its own metric and budget.

The FrozenLake study builds on the existing FrozenLake lab.
