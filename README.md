# Reinforcement Learning Research Portfolio

Four reinforcement learning studies covering offline-to-online learning, deep policy optimization, tabular control, and automatic curriculum design. Each study includes training code, recorded results, and instructions to reproduce them on a CPU.

## Featured study

[Offline-to-online RL for cluster scheduling](projects/cluster-scheduling/) pairs a multi-resource job simulator with **32,768 logged decisions**, six PyTorch training strategies, and four scripted controls. It measures on-time job completion under held-out burst and resource shifts. CQL improved on offline Double DQN, while online adaptation regressed and the priority/deadline heuristic led overall.

## Experiments

| Study | Experimental design | Main finding |
| --- | --- | --- |
| [FrozenLake: exact policy audit](projects/frozenlake/) | Tabular Q-learning, 10 seeds, 5,000 held-out rollouts per policy, and an exact finite-horizon planner. | The learned policy averaged **73.14% exact success**, 1.28 points below the optimum for this map. |
| [CartPole: PPO under dynamics shifts](projects/deep-rl/) | PyTorch actor-critic, 8 paired seeds, and 524,288 transitions per trained policy. | Dynamics randomization raised mean return from **307.4 to 377.6 steps** across four shifted settings. A fixed controller reached the 500-step cap. |
| [Navigation: adaptive curriculum](projects/adaptive-curriculum/) | Goal-conditioned SARSA with 4 schedulers, paired seeds, and evaluation on unseen maps. | Uniform task sampling scored **47.11%** on held-out maps. Learning progress scored **42.23%**, with an interval for the difference that includes zero. |

## Start here

Read each study for its run commands, seed allocation, per-run results, and limitations. The paired intervals describe variation across training seeds for the evaluation suites used in each study. Each experiment documents its own metric and budget.

The FrozenLake study builds on the existing FrozenLake lab. The cluster scheduling, PPO, and curriculum studies were developed and run with Codex for this portfolio. The recorded runs used a local CPU on Apple silicon.
