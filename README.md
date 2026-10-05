# Reinforcement Learning for Blackjack Strategy — Pilot Study

This repository preserves the code, report, and presentation from a collaborative blackjack reinforcement-learning pilot completed at Stony Brook University in AMS 691 Fall 2025. The project explored tabular Monte Carlo (MC) control with exploring starts and proximal policy optimization (PPO) under an infinite-deck sampling model.

This is the historical pilot, not the implementation for the subsequent controlled six-algorithm study maintained separately as `blackjack`.

## Research question and methods

The pilot investigated whether reinforcement-learning agents could learn blackjack decision rules and how an expanded action space affected the implementation and evaluation of those agents.

| Component | Tabular MC pilot | PPO pilot |
| --- | --- | --- |
| Script | `mc_blackjack.py` | `ppo_blackjack_with_double_split.py` |
| Actions | Stand, Hit | Stand, Hit, Double, Split |
| Observation | Player total, dealer upcard, usable-ace indicator | The same three features plus Double/Split eligibility indicators, normalized for the neural network |
| Training setup | Exploring starts and greedy policy improvement | Stable-Baselines3 PPO with an MLP policy |
| Default training budget | 1,000,000 episode attempts | 1,000,000 requested environment timesteps |
| Final evaluation | 20,000 rounds | 20,000 rounds |

Both implementations draw cards independently with replacement and make the dealer stand on soft 17. The PPO environment permits at most one split, creating two hands, and permits doubling after a split. Its eligibility indicators are observation features, not an action mask.

The supplied entry points use `natural=False` and `sab=False`: they do not activate a 3:2 natural-blackjack bonus. The code contains optional natural-blackjack handling, but that should not be confused with the default experimental configuration.

The two agents do **not** use a matched action space, observation space, or training-budget unit. Their results therefore do not establish a controlled ranking of MC versus PPO.

## Reported results

The final report, dated December 12, 2025, reports the following evaluation results:

| Metric | Tabular MC | PPO |
| --- | ---: | ---: |
| Mean round return | −0.04595 | −0.07955 |
| Standard deviation of round returns | 0.95160 | 0.96996 |
| Positive-return rounds | 43.09% | 41.83% |
| Negative-return rounds | 47.68% | 49.89% |
| Zero-return rounds | 9.23% | 8.28% |

## Repository contents

| File | Purpose |
| --- | --- |
| [`mc_blackjack.py`](mc_blackjack.py) | Historical tabular MC training, evaluation, and policy-table script |
| [`ppo_blackjack_with_double_split.py`](ppo_blackjack_with_double_split.py) | Historical four-action environment, PPO training, evaluation, and policy-table script |
| [`report.pdf`](docs/report.pdf) | Original final project report |
| [`presentation.pptx`](docs/presentation.pptx) | Original project presentation |
| [`requirements.txt`](requirements.txt) | Installation constraints for a new working environment; not the original experiment's lockfile |

No external dataset is needed: the scripts generate simulated card draws. No material from the subsequent six-algorithm study is included here.

## Requirements

- Python 3.10 or later; Python 3.12 is a reasonable starting point for a new environment.
- NumPy and Gymnasium for the MC script.
- Stable-Baselines3, its PyTorch dependency, and TensorBoard for the PPO script.

`requirements.txt` pins Stable-Baselines3 to 2.7.0 and constrains the other direct dependencies. These are installation choices for this archive, not a recovered record of the original 2025 environment. They do not by themselves guarantee numerical reproduction.

From the repository's root directory, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Or activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch is installed as a Stable-Baselines3 dependency. GPU-specific installations may need separate PyTorch configuration; GPU execution is not required by the supplied scripts.

## Purpose of the runner scripts

### `mc_blackjack.py`

Builds a custom two-action simulator, samples exploring starts, updates tabular action values, and prints the learned policy and evaluation statistics. Its simulator uses a legacy interface: `reset()` returns an observation and `step()` returns three values. It is used directly by the MC script and should not be passed to a modern Gymnasium/SB3 pipeline without an adapter.

### `ppo_blackjack_with_double_split.py`

Builds a four-action Gymnasium environment with a normalized five-feature observation, trains a PPO policy, saves a model, evaluates the final policy, and prints hard-total, soft-total, and pair decision tables.

The supplied PPO script uses two 128-unit hidden layers for each of the policy and value networks and a constant learning rate of `3e-4`. The report instead describes 64-unit layers and linear learning-rate decay. The script retains an older `net_arch` list-of-dictionaries syntax, which may produce a compatibility warning with newer Stable-Baselines3 versions.

## Quick usage examples

A short MC smoke run, which is not a reproduction of the reported experiment:

```bash
python -c "from mc_blackjack import BlackjackEnv, mc_es_blackjack, evaluate_policy; policy, Q = mc_es_blackjack(num_episodes=1000, seed=123, verbose=False); stats = evaluate_policy(policy, BlackjackEnv(), n_eval_episodes=100, seed=10000000); print({k: v for k, v in stats.items() if k != 'returns'})"
```

Keep `verbose=False` for short MC runs: the original progress-reporting expression divides by zero for budgets below 1,000 when verbosity is enabled.

Run the original default training and evaluation entry points:

```bash
python mc_blackjack.py
python ppo_blackjack_with_double_split.py
```

Both are substantial training runs. The MC budget counts episode attempts and can skip starts that it cannot construct. PPO uses rollout batches and can complete more timesteps than the requested budget. Neither script accepts command-line flags; shorter PPO experiments require a separate, explicitly documented edit or driver.

## Outputs produced

- **MC:** Policy tables, evaluation statistics, and example action values printed to the terminal. The supplied script does not save the learned policy or raw returns to disk.
- **PPO final model:** `ppo_blackjack_model.zip`.
- **PPO callback checkpoint:** `logs/best_model/best_model.zip`.
- **PPO callback evaluations:** `logs/results/evaluations.npz`.
- **PPO training logs:** `ppo_blackjack_tb/`.
- **PPO terminal output:** Final evaluation statistics and policy tables.

The final PPO evaluation uses the final in-memory model, not automatically the callback's best checkpoint. Repeated runs can replace model/checkpoint files; preserve any results you intend to compare before rerunning.

To inspect TensorBoard logs after a PPO run:

```bash
tensorboard --logdir ppo_blackjack_tb
```

Generated checkpoints and logs are intentionally excluded from version control. They are not included as historical evidence of the reported results.

## Limitations and reproducibility

- **Unequal experimental settings:** MC has two actions and PPO has four. Training episodes and training timesteps are different units.
- **Historical report–code differences:** Network size, learning-rate schedule, and the default natural-blackjack bonus require reconciliation.
- **MC visit convention:** The report describes first-visit MC, but the supplied backward loop suppresses earlier repeated state–action occurrences, retaining the last occurrence in a trajectory.
- **Seed handling:** The original MC evaluation seed range overlaps its training seed range. The PPO entry point does not specify a training seed. Neither should be described as a fully documented independent-seed replication protocol.
- **Invalid PPO actions:** Double/Split eligibility is not enforced by a policy mask. Invalid-action branches apply a penalty and can subsequently settle the same hand again; this needs review before the environment is used as a benchmark.
- **Simplified rules and observation:** Independent card draws omit finite-shoe composition and card counting. Split-ace handling and other casino rules are simplified. The PPO observation does not encode all queued-hand and accumulated-return information.
- **Missing original run artifacts:** The historical checkpoints, raw returns, and exact environment versions are absent.

The pilot is useful as a record of implementation choices and lessons that motivated the later controlled study. It is not a validated casino strategy, a claim of optimal play, or evidence that one algorithm is generally superior.
