"""First-visit Monte Carlo control experiments for Task 3."""
from __future__ import annotations

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

from dynamic_programming import policy_iteration
from model import BinomialPortfolioMDP


def sample_episode(mdp, rng, greedy_policy, epsilon=0.0, start_pair=None, force_after=11):
    """Simulate one episode and return (state, action, reward) transitions."""
    if start_pair is None:
        state = mdp.initial_state
        action = choose_action(rng, greedy_policy, state, epsilon, mdp.n_actions)
    else:
        state, action = start_pair
    episode = []
    all_down_streak = 0
    terminal = None
    p_up = np.asarray(mdp.cfg.probabilities)
    other_down = np.prod(1.0 - p_up) / (1.0 - p_up)
    while True:
        up = rng.random() < p_up[action]
        is_all_down = (not up) and (rng.random() < other_down[action])
        all_down_streak = all_down_streak + 1 if is_all_down else 0
        weekly_return = mdp.cfg.r_up if up else mdp.cfg.r_down
        y = float(mdp.wealth[state] + mdp.cfg.investment * weekly_return)
        reward = mdp.utility(y)
        episode.append((state, action, reward))
        if y < mdp.cfg.lower:
            terminal = "Low"
            break
        if y >= mdp.cfg.upper:
            terminal = "High"
            break
        if all_down_streak >= force_after:
            terminal = "Low"
            break
        state = int(np.floor(y)) - mdp.cfg.lower
        action = choose_action(rng, greedy_policy, state, epsilon, mdp.n_actions)
    return episode, terminal


def choose_action(rng, policy, state, epsilon, n_actions):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return int(policy[state])


def update_first_visit(episode, q, counts, gamma):
    returns = np.zeros(len(episode))
    running = 0.0
    for t in range(len(episode) - 1, -1, -1):
        running = episode[t][2] + gamma * running
        returns[t] = running
    first_index = {}
    for t, (state, action, _) in enumerate(episode):
        first_index.setdefault((state, action), t)
    for (state, action), t in first_index.items():
        counts[state, action] += 1
        q[state, action] += (returns[t] - q[state, action]) / counts[state, action]


def greedy_policy_preserving_unvisited(q, counts, previous_policy):
    """Greedy on visited states; keep the prior action where no pair was sampled."""
    greedy = np.argmax(q, axis=1)
    unvisited = counts.sum(axis=1) == 0
    greedy[unvisited] = previous_policy[unvisited]
    return greedy


def train(mdp, method, epsilon, seed, budget, checkpoints):
    rng = np.random.default_rng(seed)
    q = np.zeros((mdp.n_states, mdp.n_actions))
    counts = np.zeros_like(q, dtype=np.int64)
    policy = np.zeros(mdp.n_states, dtype=int)  # Fixed tie rule: smallest stock index.
    values = {}
    exact_vi, _, _, _ = policy_iteration(mdp)
    optimum = float(exact_vi[mdp.initial_state])
    for n in range(1, budget + 1):
        if method == "exploring_starts":
            state = int(rng.integers(mdp.n_states))
            action = int(rng.integers(mdp.n_actions))
            episode, _ = sample_episode(mdp, rng, policy, start_pair=(state, action))
        else:
            episode, _ = sample_episode(mdp, rng, policy, epsilon=epsilon)
        update_first_visit(episode, q, counts, mdp.cfg.gamma)
        visited_states = {state for state, _, _ in episode}
        for state in visited_states:
            greedy = int(np.argmax(q[state]))
            policy[state] = greedy
        if n in checkpoints:
            greedy = greedy_policy_preserving_unvisited(q, counts, policy)
            if method == "exploring_starts":
                value = mdp.policy_value(greedy)
            else:
                value = mdp.policy_value(greedy, epsilon=epsilon)
            values[n] = (float(optimum - value[mdp.initial_state]), greedy.copy())
    return q, policy, values, counts


def fresh_exit_statistics(mdp, policy, epsilon, seed, episodes=5000):
    rng = np.random.default_rng(seed)
    low = high = 0
    total_weeks = 0
    for _ in range(episodes):
        path, terminal = sample_episode(mdp, rng, policy, epsilon=epsilon)
        total_weeks += len(path)
        low += terminal == "Low"
        high += terminal == "High"
    return low / episodes, high / episodes, total_weeks / episodes


def main():
    mdp = BinomialPortfolioMDP()
    _, _, _, _ = policy_iteration(mdp)
    checkpoints = (100, 1000, 5000, 20000)
    budget = checkpoints[-1]
    runs = [
        ("Exploring starts", "exploring_starts", 0.0, 20261130),
        ("Epsilon greedy (0.10)", "epsilon", 0.10, 20261131),
        ("Epsilon greedy (0.30)", "epsilon", 0.30, 20261132),
    ]
    results = []
    trained = {}
    for label, method, epsilon, seed in runs:
        q, policy, values, counts = train(mdp, method, epsilon, seed, budget, set(checkpoints))
        results.append((label, epsilon, values))
        trained[label] = greedy_policy_preserving_unvisited(q, counts, policy)

    out = Path("results")
    out.mkdir(exist_ok=True)
    summary_rows = []
    fig, ax = plt.subplots()
    for label, _, values in results:
        xs = sorted(values)
        ys = [values[n][0] for n in xs]
        ax.plot(xs, ys, marker="o", label=label)
        for n in xs:
            summary_rows.append({
                "section": "learning_curve",
                "policy": label,
                "episodes": n,
                "optimality_gap": values[n][0],
                "greedy_stock_at_x0": int(values[n][1][mdp.initial_state] + 1),
                "low_exit_fraction": "",
                "high_exit_fraction": "",
                "mean_weeks_to_exit": "",
            })
        print(f"{label}: first greedy stock={values[xs[0]][1][mdp.initial_state] + 1}, "
              f"last greedy stock={values[xs[-1]][1][mdp.initial_state] + 1}")
    ax.set_xscale("log")
    ax.set_xlabel("Training episodes n")
    ax.set_ylabel(r"Optimality gap $v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.set_title("Task 3: First-visit Monte Carlo control")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exploration_sensitivity.pdf")

    # Table 2 uses equal numbers of fresh episodes, one deterministic greedy policy
    # from exploring starts and the final epsilon-greedy policy for epsilon=0.10.
    print("\nFresh-episode exit statistics (fill Table 2):")
    for label, policy, epsilon, seed in (
        ("Greedy after exploring starts", trained["Exploring starts"], 0.0, 20261230),
        ("Epsilon-greedy (0.10)", trained["Epsilon greedy (0.10)"], 0.10, 20261231),
    ):
        low, high, mean_weeks = fresh_exit_statistics(mdp, policy, epsilon, seed, episodes=5000)
        print(f"{label}: Low={low:.4f}, High={high:.4f}, mean weeks={mean_weeks:.3f}")
        summary_rows.append({
            "section": "fresh_exit_test",
            "policy": label,
            "episodes": 5000,
            "optimality_gap": "",
            "greedy_stock_at_x0": int(policy[mdp.initial_state] + 1),
            "low_exit_fraction": low,
            "high_exit_fraction": high,
            "mean_weeks_to_exit": mean_weeks,
        })
    with (out / "task3_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()

