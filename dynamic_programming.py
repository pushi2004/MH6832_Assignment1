"""Value iteration and policy iteration for Task 1 and Task 2."""
from __future__ import annotations

import numpy as np

from model import BinomialPortfolioMDP


def value_iteration(mdp: BinomialPortfolioMDP, tolerance: float = 1e-10):
    value = np.zeros(mdp.n_states)
    # Include v_0(x_0)=0 so Figure 1 displays the specified starting point.
    history = [float(value[mdp.initial_state])]
    while True:
        q = mdp.policy_action_values(value)
        updated = np.max(q, axis=1)
        history.append(float(updated[mdp.initial_state]))
        if np.max(np.abs(updated - value)) <= tolerance:
            value = updated
            break
        value = updated
    policy = mdp.greedy_actions(mdp.policy_action_values(value))
    return value, policy, np.asarray(history)


def policy_iteration(mdp: BinomialPortfolioMDP):
    policy = np.zeros(mdp.n_states, dtype=int)  # Initial policy: stock 1 everywhere.
    history = []
    rounds = []
    while True:
        value = mdp.policy_value(policy)
        history.append(float(value[mdp.initial_state]))
        rounds.append(policy.copy())
        q = mdp.policy_action_values(value)
        improved = mdp.greedy_actions(q, tie_keep=policy)
        if np.array_equal(improved, policy):
            break
        policy = improved
    return value, policy, np.asarray(history), rounds

