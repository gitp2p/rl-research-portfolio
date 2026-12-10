# Offline-to-online reinforcement learning for cluster scheduling

The [Cluster Shadow Scheduler](service/) serves the deadline and best-fit policy from this study and uses a fixed CQL checkpoint as a challenger. The service includes Docker setup, an HTTP decision API, and a CLI to compare both policies on recorded workloads.

Can a scheduler learn from logged dispatch decisions, then improve by interacting with a simulator? This study compares six PyTorch training strategies and four scripted controls under bursty arrivals, resource shifts, and job deadlines. It includes a synthetic workload generator, a capacity-constrained simulator, a reproducible logging pipeline, and a matched workload evaluation.

## Results

**The scripted priority/deadline scheduler was the strongest policy.** It completed 44.38% of offered jobs on time across the four workload regimes. Behavior cloning was the strongest learned policy on this metric at 39.56%. CQL improved on offline Double DQN by **0.75 percentage points** (paired 95% bootstrap interval **+0.18 to +1.24**), but missed the scripted baseline by 5.45 points. The CQL gain was largest on nominal traffic. Its point estimate was slightly lower than Double DQN on the mixed shift.

| Policy | Nominal | Burst | Memory shift | Mixed shift | Mean on-time rate | Mean episode return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Priority/deadline + best fit | 84.12% | 53.22% | 25.32% | 14.85% | **44.38%** | **32.56** |
| Shortest job + best fit | 79.30% | 48.36% | 22.86% | 13.95% | 41.12% | 27.90 |
| FIFO first fit | 79.72% | 46.32% | 20.39% | 11.48% | 39.48% | 26.86 |
| Masked random | 45.31% | 29.01% | 12.89% | 7.68% | 23.72% | −4.58 |
| Behavior cloning | 79.61% | 45.88% | 20.98% | 11.76% | **39.56%** | 26.30 |
| Offline Double DQN | 76.77% | 44.58% | 19.53% | 11.80% | 38.17% | 24.05 |
| Offline CQL | 79.11% | 45.41% | 19.71% | 11.48% | 38.93% | 25.88 |
| CQL → online, mixed replay | 74.44% | 44.45% | 19.25% | 11.45% | 37.40% | 22.15 |
| CQL → online, fresh replay only | 74.98% | 44.70% | 19.21% | 11.49% | 37.60% | 22.57 |
| Online Double DQN from scratch | 76.53% | 44.47% | 19.56% | 11.37% | 37.98% | 24.05 |

Online adaptation with mixed replay decreased the on-time rate by **1.53 points** relative to its frozen CQL checkpoint (95% interval **−2.53 to −0.57**). Its difference from the warm start using fresh replay only was **−0.20 points** [−1.41, +0.74]. With both learners using fresh replay only, the CQL initialization changed on-time completion by **−0.38 points** relative to scratch [−0.82, +0.10]. These intervals leave the effect of replay mixing and initialization on deadline completion uncertain at this budget.

![On-time completion across workload regimes and paired differences between learned policies](results/scheduling-results.png)

[Raw episode outcomes, training histories, and dataset fingerprint](results/full-run.json) · [Aggregated metrics and paired intervals](results/summary.json)

## Simulator and workload shifts

- **Resources and decisions.** Four heterogeneous workers provide CPU and memory capacities of `(8, 12)`, `(6, 20)`, `(12, 12)`, and `(8, 24)`. Each tick can dispatch one of the first three queued jobs to a worker or wait. A mask removes placements that exceed capacity. Running jobs are nonpreemptive, and the queue holds up to 12 jobs.
- **Observations.** The learner receives 66 normalized features for worker capacity, expected resource release in time buckets, visible job requirements, and queue summaries. It sees simulated job durations and deadlines. Future arrivals and the workload regime are hidden.
- **Reward and evaluation.** Completion earns job priority if on time and one quarter of priority if late. Queueing, overflow, and unfinished jobs at the horizon incur penalties. The main evaluation metric is the fraction of **all offered jobs** that finish on time, including drops and unfinished jobs in the denominator. Metrics also capture urgent-job SLA, throughput, queue wait, and CPU and memory utilization. Wait metrics cover dispatched jobs only.
- **Frozen traces.** At reset the simulator samples the full exogenous arrival trace. Every policy sees the same offered work for a given regime and seed. The nominal regime shares the training generator settings with new seeds. The three shifts vary burstiness, memory demand, and a combination of bursts, job mix, and urgency.

## Experimental protocol

| Stage | Budget | Data and comparison |
| --- | --- | --- |
| Logging | 256 episodes × 128 ticks = **32,768 transitions** | Training reset seeds 40,000–40,255. Each episode draws FIFO, deadline, or shortest-job logging with probabilities 70%, 20%, and 10%. On 6% of decisions the logger draws uniformly among legal actions. |
| Offline training | 1,600 updates per arm and training seed | Behavior cloning, Double DQN, and discrete CQL use the same immutable log, architecture, and batch size. The CQL penalty applies only to legal actions. |
| Online training | 8,192 new interactions per arm and seed | Compare the CQL checkpoint with 50% log replay, the same checkpoint with only fresh replay, and a learner initialized from scratch with only fresh replay. All three use the same simulator and exploration budgets. |
| Final evaluation | 24 traces × 4 regimes = **96 episodes per fitted policy** | Use reset seeds 80,000–80,023 in each regime. Six training seeds produce 36 learned policies and **3,456 learned-policy evaluations**. The four scripted controls add 384 episodes. |

The two hidden layers have 128 units each. The Q learners use Double DQN targets, a discount of 0.99, a Huber TD loss, and a target network updated every 100 gradient steps. CQL adds `0.5 × (logsumexp(Q over legal actions) − Q of the logged action)` to the TD loss. Online training copies weights, resets the optimizer, uses Double DQN updates, and anneals epsilon from 1.0 to 0.05 over the first 60% of the interaction budget.

Means weight workloads equally. Intervals resample six matched training seeds and are conditional on the single training log and fixed evaluation traces. The synthetic scheduler has small queues, observable job durations, static capacity, and a finite horizon. Results describe this simulator and training budget. This experiment does not compare alternative CQL strengths, interaction budgets, or fleet sizes.

## Reproduce on CPU

The archived run used Python 3.13 with PyTorch 2.10 on Apple silicon. From this directory:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiment.py --profile full --workers 3 --output reproduced-full-run.json
.venv/bin/python report.py --input reproduced-full-run.json --summary reproduced-summary.json --figure reproduced-figure.png
```

For a short walkthrough, use `--profile pilot --output reproduced-pilot.json`. The pilot has separate logging, training, and evaluation seeds. Choose an unused output filename for each run. A repeat of the full experiment on the reference environment reproduced the dataset fingerprint, training diagnostics, and every evaluation record exactly, apart from timings.

| File | Role |
| --- | --- |
| [environment.py](environment.py) | Workload generation, resource and job accounting, action masks, and heuristic policies |
| [dataset.py](dataset.py) | Mixed-policy log collection, action coverage, and SHA-256 fingerprint |
| [learning.py](learning.py) | Masked cloning, Double DQN, CQL, and online replay |
| [experiment.py](experiment.py) | Preset protocols, paired training, and CPU worker orchestration |
| [evaluation.py](evaluation.py) and [report.py](report.py) | Frozen evaluation, paired bootstrap, and plots |

The study was developed and run with Codex. It uses generated workloads and does not contain employer traces or production data. Algorithm references: [Conservative Q-Learning](https://arxiv.org/abs/2006.04779) and [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461).
