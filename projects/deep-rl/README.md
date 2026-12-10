# CartPole PPO under unseen dynamics

Does episode-level dynamics randomization improve the performance of a PPO policy on CartPole physics outside its training range? Both variants use the same observations, discrete actions, network, optimizer, and training budget. One variant trains with default Gymnasium physics. The other draws the pole half-length, gravity, and actuator force independently at each reset. The policy observes position, velocity, angle, and angular velocity, with the sampled physics hidden.

## Results

Randomization increased mean return across the four shifted conditions from **307.4 to 377.6 steps per episode**, a paired gain of **70.2** (95% seed bootstrap interval **8.7 to 126.9**). Seven of eight paired seeds improved on the shift average. The largest gain came from the short pole with low gravity and a strong actuator. Mean return fell slightly on the short pole with high gravity and a weak actuator.

| Evaluation condition | Fixed physics PPO | Randomized physics PPO | Uniform random | Linear controller |
| --- | ---: | ---: | ---: | ---: |
| Default | 322.7 | 350.9 | 22.4 | 500.0 |
| Short pole, high gravity, weak actuator | 343.7 | 341.5 | 14.8 | 500.0 |
| Long pole, low gravity, strong actuator | 282.9 | 349.8 | 23.4 | 500.0 |
| Short pole, low gravity, strong actuator | 269.4 | 428.3 | 11.8 | 500.0 |
| Long pole, high gravity, weak actuator | 333.5 | 390.8 | 30.4 | 500.0 |
| Mean across shifted conditions | 307.4 | 377.6 | 20.1 | 500.0 |

![Training curves and final returns under shifted physics](learning-and-transfer.png)

Training curves use sampled actions and the last 50 completed training episodes. The final evaluation uses the greedy policy. The fixed linear controller reached the 500-step cap in every evaluation episode. The PPO gain compares two learned policies in this simulator under four chosen shifts. Eight seeds make the uncertainty estimate coarse, and shifts that alter several parameters at once limit what the study can say about any individual parameter.

## Protocol

- **Training.** From-scratch PyTorch PPO with a shared two-layer actor-critic, generalized advantage estimation, a clipped policy objective, and a linear learning-rate schedule. Eight synchronous environments collect 128 steps per update. Run 512 updates, or 524,288 environment transitions, for each variant and training seed. Use eight matched seeds for 16 trained policies and 8,388,608 training transitions in total.
- **Episode boundaries.** The rollout collector evaluates the observation immediately after the action and before any reset. Value targets bootstrap when the episode reaches its time limit, and GAE traces end at every reset.
- **Evaluation.** Run the final greedy policy for 32 episodes per condition using the same separate reset seeds for every model and baseline. Measure mean steps before termination or the 500-step cap. Include uniform random actions and a fixed linear state-feedback controller as controls. Only the final model enters the evaluation suite.
- **Analysis.** Average the four shifted condition means equally within each training seed. Quantify the change with a paired percentile bootstrap over eight seed-level differences using 20,000 resamples. The inference unit is the trained seed, and the interval conditions on the chosen scenarios and resets.

### Physics settings

Pole mass remains at the Gymnasium default throughout. The held-out suite shifts three dynamics parameters together, so this experiment does not estimate the effect of any single parameter.

| Condition | Pole half-length (m) | Gravity (m/s²) | Force (N) |
| --- | ---: | ---: | ---: |
| Default training and nominal evaluation | 0.50 | 9.8 | 10.0 |
| Randomized training range | 0.25–0.75 | 7.0–13.0 | 7.0–13.0 |
| Short pole, high gravity, weak actuator | 0.20 | 13.5 | 6.5 |
| Long pole, low gravity, strong actuator | 0.85 | 6.0 | 14.5 |
| Short pole, low gravity, strong actuator | 0.22 | 5.5 | 14.0 |
| Long pole, high gravity, weak actuator | 0.85 | 14.5 | 6.5 |

The initial 65,536-transition pilot yielded nominal returns of 88.8 and 111.2 for fixed and randomized PPO, respectively. The final protocol increased the budget eightfold, locked a fresh suite of shifted physics presets and reset seeds, and kept both training arms on equal budgets. The pilot used earlier shift presets and is excluded from the final comparison.

## Reproduce

From this directory, with Python 3.13 on Apple silicon macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --output reproduced-results.json
python report.py --input reproduced-results.json --summary reproduced-summary.json --figure reproduced-figure.png
```

For a shorter walkthrough of the training and reporting pipeline, pass `--seeds 11 --updates 8 --eval-episodes 4` to `experiment.py` and use a distinct output filename. These settings are for inspecting the workflow. For the experiment figures, use the full reference settings.

The reference runs used single-threaded PyTorch on Apple silicon CPU and took about 285 training seconds in total across four parallel workers. Runtime fields will vary on reruns.

[Experiment source](experiment.py) · [Analysis source](report.py) · [Raw runs and episode returns](results.json) · [Summary and paired effects](summary.json)

## References

- Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Schulman et al. (2016), [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- Farama Foundation, [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) and [Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
