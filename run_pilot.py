"""Pilot episode lengths under low- and high-up-probability fixed policies."""
import numpy as np

from model import BinomialPortfolioMDP
from run_task3 import sample_episode


def main():
    mdp = BinomialPortfolioMDP()
    for stock, seed in ((0, 88101), (9, 88102)):
        rng = np.random.default_rng(seed)
        policy = np.full(mdp.n_states, stock, dtype=int)
        lengths = []
        exits = []
        for _ in range(1000):
            episode, terminal = sample_episode(mdp, rng, policy)
            lengths.append(len(episode))
            exits.append(terminal)
        print(
            f"stock={stock + 1}, episodes=1000, mean={np.mean(lengths):.3f}, "
            f"median={np.median(lengths):.0f}, p95={np.quantile(lengths, 0.95):.0f}, "
            f"max={max(lengths)}, low={exits.count('Low') / len(exits):.4f}, "
            f"high={exits.count('High') / len(exits):.4f}"
        )


if __name__ == "__main__":
    main()
