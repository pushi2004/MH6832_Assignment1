from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

from dynamic_programming import policy_iteration, value_iteration
from model import BinomialPortfolioMDP


def main():
    mdp = BinomialPortfolioMDP()
    value, policy, history, rounds = policy_iteration(mdp)
    vi_value, vi_policy, _ = value_iteration(mdp, tolerance=1e-12)
    value_gap = abs(value[mdp.initial_state] - vi_value[mdp.initial_state])
    comparison_bound = 1e-12 / (1.0 - mdp.cfg.gamma)
    differing_states = [int(mdp.wealth[s]) for s in range(mdp.n_states) if policy[s] != vi_policy[s]]
    selected_q = mdp.policy_action_values(value)[np.arange(mdp.n_states), policy]
    evaluation_residual = float(np.max(np.abs(value - selected_q)))
    out = Path("results")
    out.mkdir(exist_ok=True)
    plt.plot(range(len(history)), history, marker="o")
    plt.xlabel("Policy round j")
    plt.ylabel("Policy value at initial wealth $x_0=50$")
    plt.title("Task 2: Policy iteration")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "policy_iteration.pdf")
    print(f"Rounds: {len(history)}; final v(x0): {value[mdp.initial_state]:.10f}")
    print(f"Task 1 value at x0: {vi_value[mdp.initial_state]:.10f}; absolute difference: {value_gap:.3g}")
    print(f"Value-iteration error bound from eta: {comparison_bound:.3g}")
    print(f"Maximum policy-evaluation Bellman residual: {evaluation_residual:.3g}")
    print(f"Final policy choices differing from Task 1: {differing_states or 'none'}")
    if value_gap > comparison_bound:
        raise ArithmeticError("Task 1 and Task 2 values differ beyond the value-iteration error bound")
    print("Wealth | initial | after first improvement | final")
    for wealth in (40, 45, 50, 55, 60):
        s = wealth - mdp.cfg.lower
        first = rounds[min(1, len(rounds) - 1)][s]
        print(f"{wealth:>6} | stock {rounds[0][s] + 1:>2} | stock {first + 1:>2} | stock {policy[s] + 1:>2}")
    with (out / "task2_policy_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("wealth", "initial_stock", "after_first_improvement_stock", "final_stock"))
        for wealth in (40, 45, 50, 55, 60):
            s = wealth - mdp.cfg.lower
            first = rounds[min(1, len(rounds) - 1)][s]
            writer.writerow((wealth, rounds[0][s] + 1, first + 1, policy[s] + 1))
    with (out / "task2_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("policy_rounds", "policy_iteration_value_x0", "value_iteration_value_x0", "absolute_difference", "vi_error_bound", "policy_evaluation_residual", "tie_tolerance", "differing_policy_states"))
        writer.writerow((len(history), value[mdp.initial_state], vi_value[mdp.initial_state], value_gap, comparison_bound, evaluation_residual, 1e-12, ";".join(map(str, differing_states)) or "none"))


if __name__ == "__main__":
    main()

