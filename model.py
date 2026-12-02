"""Finite binomial market used by all three assignment tasks."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Settings:
    lower: int = 40
    initial: int = 50
    upper: int = 61
    alpha: float = 0.05
    gamma: float = 0.95
    investment: float = 20.0
    r_up: float = 0.10
    r_down: float = -0.10
    probabilities: tuple[float, ...] = (
        0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70, 0.75,
    )


class BinomialPortfolioMDP:
    """Exact finite MDP; outcomes are enumerated rather than sampled."""

    def __init__(self, settings: Settings = Settings()) -> None:
        self.cfg = settings
        probabilities = settings.probabilities
        if len(probabilities) < 10:
            raise ValueError("The market must contain at least 10 stocks")
        if any(not 0.0 < p < 1.0 for p in probabilities) or len(set(probabilities)) != len(probabilities):
            raise ValueError("Up probabilities must be distinct and lie strictly between 0 and 1")
        if not settings.r_up > 0.0 or not -1.0 < settings.r_down < 0.0:
            raise ValueError("Returns must satisfy r_up > 0 and -1 < r_down < 0")
        if not 0 < settings.lower < settings.initial < settings.upper:
            raise ValueError("Require 0 < lower < initial < upper")
        if settings.alpha <= 0.0 or not 0.0 < settings.gamma < 1.0:
            raise ValueError("Require alpha > 0 and 0 < gamma < 1")
        if not 0.0 < settings.investment <= settings.lower:
            raise ValueError("The portfolio cost must be positive and no greater than lower wealth")
        self.wealth = np.arange(settings.lower, settings.upper, dtype=int)
        self.n_states = len(self.wealth)
        self.n_actions = len(settings.probabilities)
        self.initial_state = settings.initial - settings.lower
        if settings.initial not in self.wealth:
            raise ValueError("Initial wealth must belong to the wealth grid")

        # Action a invests the full $20 in exactly one stock.
        self.actions = np.eye(self.n_actions) * settings.investment
        self.outcomes = np.asarray(list(product((0, 1), repeat=self.n_actions)), dtype=int)
        probs = np.asarray(settings.probabilities)
        self.outcome_prob = np.prod(np.where(self.outcomes == 1, probs, 1.0 - probs), axis=1)
        returns = np.where(self.outcomes == 1, settings.r_up, settings.r_down)
        # Expected one-step reward and nonterminal transition probability.
        self.reward = np.zeros((self.n_states, self.n_actions))
        self.transition = np.zeros((self.n_states, self.n_actions, self.n_states))
        for si, x in enumerate(self.wealth):
            for ai, action in enumerate(self.actions):
                next_wealth = x + returns @ action
                for oi, y in enumerate(next_wealth):
                    self.reward[si, ai] += self.outcome_prob[oi] * self.utility(y)
                    if y >= settings.upper:
                        continue  # High is terminal with value zero.
                    if y < settings.lower:
                        continue  # Low is terminal with value zero.
                    next_state = int(np.floor(y)) - settings.lower
                    self.transition[si, ai, next_state] += self.outcome_prob[oi]

    def utility(self, wealth: float) -> float:
        return float(1.0 - np.exp(-self.cfg.alpha * wealth))

    def greedy_actions(self, q_values: np.ndarray, tie_keep: np.ndarray | None = None) -> np.ndarray:
        """Argmax with a deterministic rule; optionally retain tied old actions."""
        best = np.max(q_values, axis=1)
        result = np.argmax(q_values, axis=1)
        if tie_keep is not None:
            for s in range(self.n_states):
                if np.isclose(q_values[s, tie_keep[s]], best[s], atol=1e-12, rtol=0.0):
                    result[s] = tie_keep[s]
        return result

    def policy_value(self, policy: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        """Solve the exact policy value; epsilon=0 evaluates a deterministic policy."""
        action_prob = np.full((self.n_states, self.n_actions), epsilon / self.n_actions)
        action_prob[np.arange(self.n_states), policy] += 1.0 - epsilon
        r_pi = np.sum(action_prob * self.reward, axis=1)
        p_pi = np.einsum("sa,san->sn", action_prob, self.transition)
        return np.linalg.solve(np.eye(self.n_states) - self.cfg.gamma * p_pi, r_pi)

    def policy_action_values(self, value: np.ndarray) -> np.ndarray:
        return self.reward + self.cfg.gamma * np.einsum("san,n->sa", self.transition, value)

