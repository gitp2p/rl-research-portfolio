# Reinforcement Learning Research Portfolio

Six reinforcement learning studies covering operations decisions, deep policy optimization, tabular control, and automatic curriculum design. Each study includes training code, recorded results, and instructions to reproduce them on a CPU.

## Cluster Shadow Scheduler

[Run the scheduler](projects/cluster-scheduling/service/) as a Docker service or compare its policies with the replay CLI. A deadline and best-fit rule provides the primary recommendation. A trained CQL candidate runs in shadow mode and can be replayed on the same workload in a separate simulator. See the [contributor guide](CONTRIBUTING.md) to submit a policy, trace, or integration.

## Operations case studies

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

## Start here

Read each study for its run commands, seed allocation, per-run results, and limitations. The paired intervals describe variation across training seeds for the evaluation suites used in each study. Each experiment documents its own metric and budget.

The FrozenLake study builds on the existing FrozenLake lab. The other studies were developed and run with Codex for this portfolio. The recorded runs used a local CPU on Apple silicon.
