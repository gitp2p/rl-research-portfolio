# How close does Q-learning get to the FrozenLake optimum?

This study trains tabular Q-learning using sampled transitions on Gymnasium’s standard slippery 4×4 map. A fixed shortest path through safe tiles provides a baseline. Backward induction on the full transition model provides an exact reference for reaching the goal within 100 steps. [Gymnasium environment specification](https://gymnasium.farama.org/v1.2.3/environments/toy_text/frozen_lake/)

## Results

| Policy | Goal success on held-out rollouts | Exact goal success at 100 steps |
| --- | ---: | ---: |
| Fixed shortest path | 4.44% | 4.48% |
| Tabular Q-learning | **73.32%** | **73.14%** |
| Finite-horizon optimum | — | 74.42% |

Q-learning beat the fixed baseline in all 10 runs. The paired mean gain was **68.88 percentage points**, with a 95% seed bootstrap interval of **66.80 to 70.62 points**. Mean exact success for the learned policies was **1.28 points** below the optimum. Individual held-out success rates ranged from **64.6% to 76.8%**. [Per-seed results](results.json)

![Checkpoint goal rates for 10 independent training seeds and exact reference rates](learning-curve.png)

## Experimental design

For each of 10 training seeds, train for 12,000 episodes. Use ε-greedy exploration, a visit-dependent learning rate, and a discount of 0.99. Freeze the final greedy policy before evaluation. The Q-learning updates use only transitions sampled during training. The transition model is used separately for exact evaluation and planning.

| Stage | Seed allocation per training run `s` | Use |
| --- | --- | --- |
| Training | Environment RNG starts at `1000 + s`, and exploration RNG starts at `100 + s` | Update the Q table |
| Checkpoints | 200 seeds starting at `100000 + 1000*s` | Plot learning curves at episodes 0, 500, 2,000, 5,000, 9,000 and 12,000 |
| Final evaluation | 500 seeds starting at `1000000 + 500*s` | Pair both policies on the same 500 seeds per run |

Pool the 10 final evaluation blocks for 5,000 episodes per policy. Count falling into a hole and reaching the step limit without a goal as failures. Compute the confidence interval by resampling 10 paired run-level differences 10,000 times. The checkpoint plot reuses evaluation seeds within each run for comparability. The final evaluation uses a separate seed range.

The shortest-path baseline follows intended moves without accounting for slips, which explains its low success. The exact optimum gives a stronger reference. It can use a different action for the same state depending on the remaining horizon, while the learned policy uses a fixed action for each state. These results describe a single map and transition model. The bootstrap interval does not quantify generalization to other maps.

## Reproduce

Run from this directory with Python 3.13. The recorded run used Python 3.13.3 on macOS arm64 and the pinned versions in `requirements.txt`.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B experiment.py --plot reproduced-curve.png > reproduced-results.json
diff -u results.json reproduced-results.json
```

The JSON contains the learned actions, exact probabilities, checkpoint rates and goal, hole and timeout counts for each seed. The experiment and checked-in artifacts come from the earlier FrozenLake lab and are included here as a reproducible work sample. [Experiment code](experiment.py)
