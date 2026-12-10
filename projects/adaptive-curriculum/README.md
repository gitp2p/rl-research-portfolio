# Adaptive curricula for goal-conditioned navigation

This experiment asks whether a teacher that reacts to the learner’s recent successes and failures can improve transfer to unseen mazes. It compares four task samplers under the same SARSA training budget and uses a scripted navigation policy as an independent control.

## Results

Uniform sampling had the highest mean success among the learned policies on both evaluation banks. Adding learning progress improved the point estimate over the competence-only teacher, with substantial uncertainty across seeds. The scripted Manhattan policy exceeded the learned policies on both banks.

| Task sampler or control | Development success AUC | Held-out success | Barrier shift success |
| --- | ---: | ---: | ---: |
| Uniform | 38.83% | **47.11%** | **51.41%** |
| Fixed easy-to-hard order | 37.42% | 34.77% | 39.22% |
| Competence only | 37.06% | 37.73% | 42.03% |
| Competence + learning progress | 36.02% | 42.23% | 45.86% |
| Masked random action | — | 16.02% | 12.50% |
| Greedy Manhattan distance | — | 76.17% | 68.36% |
| Shortest-path oracle | — | 100.00% | 100.00% |

Each learned result averages 10 training seeds, 48,000 transitions per seed and sampler, and 256 layouts per evaluation bank. Development AUC is the trapezoidal area under the success curve, normalized by the training budget. The [complete run](results/full-run.json) includes success weighted by path length (SPL), per-band results, per-seed learning curves, and task bank fingerprints.

![Development learning curves and final success on held-out and barrier layouts](results/curriculum-results.png)

Development bands show one standard deviation across training seeds. Transfer dots are individual seeds, diamonds are means, and dashed segments show the Manhattan control. For progress versus uniform, held-out success changed by **−4.88 percentage points**, with a 95% paired bootstrap interval of **[−12.07, +1.33]**. The barrier shift estimate was **−5.55 points [−12.27, +0.31]**. Intervals resample matched training seeds and condition on these fixed task banks.

One clue comes from allocation. The progress teacher spent 27.4% of its transitions on the hardest distance band versus 37.4% for uniform. The corresponding held-out success in that band was 12.3% versus 16.2%. That is a directional diagnostic. The experiment does not isolate how much of the performance gap came from these allocation differences.

## Experiment design

- **Environment.** The agent navigates a procedurally generated 9 × 9 board with legal cardinal moves, a goal reward of +1, a −0.01 step cost, and a 40-step rollout limit. A BFS pass assigns tasks to four balanced shortest-path bands (3–5, 6–8, 9–11, and 12–16 steps) and provides the oracle and SPL denominator.
- **Learner.** On-policy semi-gradient SARSA estimates action values from shared binary tiles for egocentric goal direction and local wall geometry. It uses `γ = 0.97`, an effective step size of `0.09 / active_tiles` per feature, and epsilon decaying from 0.30 to 0.08. The vocabulary is built from training layouts and frozen before encoding the other splits. Evaluation-only tiles are omitted. The learner never receives BFS distances or oracle actions as features, targets, or rewards.
- **Comparison.** Uniform starts each new episode from a uniformly sampled difficulty band. Ordered favors successive bands over successive quarters of the transition budget. Competence favors bands with a recent success rate near 55%. Progress adds a bonus when the latest 12 outcomes improve on the preceding window. Both adaptive teachers observe training outcomes only. The ordered and adaptive teachers reserve 25% of choices for uniform exploration.
- **Isolation.** Training has 256 layouts, development has 64, and each final evaluation bank has 256. Four fixed generator seeds and global layout deduplication keep banks disjoint. The shift adds an interior wall with a single opening, and start and goal can lie on either side. Development checkpoints track learning. The held-out banks score only the terminal policy, with no updates. Each sampler gets exactly 48,000 training interactions regardless of episode length.
- **Scope.** The learner uses a memoryless local representation, which can alias states needing different detours. The comparatively strong Manhattan result and substantial seed variation limit the case for the learned policies. This study measures curriculum scheduling for a fixed learner in a controlled environment.

## Reproduce

The training code uses the Python standard library. The archived run used Python 3.14.4 and a CPU. From this directory:

```bash
python3 experiment.py --steps 48000 --seeds 10 --output reproduced-results.json
```

The output path must be new. Training statistics and task fingerprints are deterministic for the recorded Python version under the same arguments. Dates and elapsed time are recorded separately. To regenerate the figure, install the optional plotting package in a virtual environment:

```bash
python -m pip install matplotlib==3.10.7
python plot_results.py reproduced-results.json reproduced-curriculum.png
```

## Background

The two-window teacher is a discrete implementation of the general learning-progress idea. It is distinct from the continuous ALP-GMM algorithm and the broader TeachMyAgent benchmark. [Portelas et al., teacher algorithms](https://arxiv.org/abs/1910.07224) · [Romac et al., TeachMyAgent](https://arxiv.org/abs/2103.09815)
