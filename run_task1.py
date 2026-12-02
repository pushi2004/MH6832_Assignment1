from pathlib import Path
import csv

import matplotlib.pyplot as plt

from dynamic_programming import value_iteration
from model import BinomialPortfolioMDP


def main():
    mdp = BinomialPortfolioMDP()
    value, policy, history = value_iteration(mdp, tolerance=1e-12)
    out = Path("results")
    out.mkdir(exist_ok=True)
    sweeps = len(history) - 1
    plt.plot(range(len(history)), history, marker=".")
    plt.xlabel("Value-iteration sweep k")
    plt.ylabel("Value at initial wealth $x_0=50$")
    plt.title("Task 1: Value iteration")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "value_iteration.pdf")
    print(f"Sweeps: {sweeps}; v*(x0): {value[mdp.initial_state]:.10f}")
    print(f"Greedy portfolio at x0: stock {policy[mdp.initial_state] + 1}")
    with (out / "task1_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tolerance", "sweeps", "value_at_x0", "greedy_stock_at_x0"))
        writer.writerow((1e-12, sweeps, value[mdp.initial_state], policy[mdp.initial_state] + 1))


if __name__ == "__main__":
    main()

