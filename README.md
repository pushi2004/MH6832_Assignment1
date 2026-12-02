# MH6832 Assignment 1 — Portfolio optimization in a binomial market

This repository contains a reproducible implementation of the three assignment tasks. The market and portfolio menu are defined once in `model.py` and reused throughout.

- `run_task1.py` performs exact model-based value iteration and saves Figure 1 plus the final value and greedy choice.
- `run_task2.py` performs exact policy iteration with linear-system policy evaluation and saves Figure 2 plus the selected wealth-level policy table.
- `run_task3.py` trains first-visit Monte Carlo control with exploring starts and two on-policy epsilon-greedy rates. It saves Figure 3 and the learning-curve and fresh-exit summaries.

## Experimental design

- Ten stocks start at positive reference prices `P_i,0=100`; each weekly return is independently +10% or -10% across stocks and weeks, so prices remain positive. The implementation uses returns directly because price levels do not enter the self-financing wealth update. Uninvested cash remains in wealth and earns zero interest.
- Up probabilities: 0.30, 0.35, ..., 0.75 (all distinct).
- Wealth grid: 40, 41, ..., 60; initial wealth 50; lower exit below 40; upper exit at or above 61.
- Ten actions: invest $20 in exactly one stock; all are feasible on the grid.
- The mean-variance condition holds for stock 6 versus stock 3: expected dollar changes are 0.20 versus -0.40, and variances are 3.96 versus 3.84. High is reachable by choosing stock 10 for six consecutive weeks and observing six up returns, with probability `0.75**6 > 0`.
- Utility: `1 - exp(-0.05*y)`; weekly discount factor: 0.95.
- Task 1 tolerance: 1e-12; the plotted history includes the required initial value `v_0(x_0)=0`. Task 2 starts from stock 1 at every wealth level, evaluates exactly by solving a linear system, and retains the current action when action values tie within 1e-12. `run_task2.py` checks its initial-state value against Task 1 and writes the difference and value-iteration error bound. With the current parameters, the final policies agree at every wealth state.
- Task 3 starts each run with `q_hat=0` and stock 1 as the initial policy at every wealth level; ties select the smallest stock index. Exploring starts samples uniformly from the 21 wealth states × 10 feasible actions and deterministically adopts the updated greedy action at every visited state after each episode. The on-policy runs use fixed epsilon values 0.10 and 0.30. Training seeds are 20261130, 20261131, and 20261132; checkpoints are 100, 1,000, 5,000, and 20,000 episodes. Table 2 uses 5,000 fresh episodes per policy, with test seeds 20261230 and 20261231. The forced-termination rule uses 11 consecutive all-down weeks; from the highest continuing wealth (60), those losses reach 38 and therefore trigger Low by the 11th week.
- Episode-length pilot: `run_pilot.py` simulates 1,000 episodes from wealth 50 under each of two fixed policies (always stock 1, p=0.30; always stock 10, p=0.75). With seeds 88101 and 88102, mean lengths were 14.440 and 12.338 weeks, respectively; the 95th percentiles were 30 and 24 weeks. This establishes baseline path lengths. The 20,000-episode MC budget and checkpoints through 20,000 are used to inspect learning beyond 5,000 episodes; the actual change in gap is shown in Figure 3.

## Setup

Use Python 3.10 or later. Check the active interpreter with `python --version` before creating the virtual environment; use that same Python version in PyCharm. From the project directory, create and activate a virtual environment, then install:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Run from the project root so output figures are written to `results/`:

```bash
python run_task1.py
python run_task2.py
python run_task3.py
python run_pilot.py
```

Expected figures are `results/value_iteration.pdf`, `results/policy_iteration.pdf`, and `results/exploration_sensitivity.pdf`. Results are also written to `results/task1_summary.csv`, `results/task2_policy_table.csv`, `results/task2_summary.csv`, and `results/task3_summary.csv`. The scripts print values and policy choices for the report. Keep the random seeds fixed when reproducing Task 3.




