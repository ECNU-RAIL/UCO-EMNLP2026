"""Exact reward equations used by UCO.

This module has no model or framework dependencies so the method can be tested
independently from a distributed training environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class UCORewardConfig:
    balance: float = 0.5
    alpha: float = 2.0
    delta: float = 0.7
    scaffold_penalty: float = 0.2
    gamma: float = 0.95


def _finite(values: Iterable[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if not result:
        raise ValueError(f"{name} must not be empty")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def sum_token_log_probabilities(token_log_probabilities: Iterable[float | None]) -> float:
    """Sum candidate-token log probabilities as specified by Equation 3."""

    valid = [float(value) for value in token_log_probabilities if value is not None]
    if not valid:
        raise ValueError("candidate token log probabilities must not be empty")
    if not all(math.isfinite(value) for value in valid):
        raise ValueError("candidate token log probabilities must be finite")
    return float(sum(valid))


def progress_reward(
    candidate_log_probabilities: Sequence[float],
    semantic_similarities: Sequence[float],
    *,
    balance: float = 0.5,
    alpha: float = 2.0,
    delta: float = 0.7,
) -> float:
    """Compute Equations 3-5 using the best oracle-generated candidate."""

    log_probabilities = _finite(candidate_log_probabilities, "candidate_log_probabilities")
    similarities = _finite(semantic_similarities, "semantic_similarities")
    if len(log_probabilities) != len(similarities):
        raise ValueError("candidate scores and similarities must have equal length")
    if not 0.0 <= balance <= 1.0:
        raise ValueError("balance must be in [0, 1]")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")

    potential = math.tanh(alpha * max(log_probabilities))
    semantic = max(similarities) - delta
    return float(balance * potential + (1.0 - balance) * semantic)


def zpd_level(level_log_probabilities: Sequence[float]) -> int:
    """Compute Equation 7 for the five ordered scaffold levels."""

    probabilities = _finite(level_log_probabilities, "level_log_probabilities")
    if len(probabilities) != 5:
        raise ValueError("exactly five scaffold-level probabilities are required")
    best_level = max(range(5), key=probabilities.__getitem__)
    return max(0, best_level - 1)


def scaffold_reward(
    *,
    actual_level: int,
    target_level: int,
    level_log_probability: float,
    penalty: float = 0.2,
) -> float:
    """Compute Equation 8 for the teacher action's scaffold level."""

    if actual_level not in range(5) or target_level not in range(5):
        raise ValueError("scaffold levels must be integers from 0 to 4")
    if not math.isfinite(level_log_probability):
        raise ValueError("level_log_probability must be finite")
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be finite and positive")
    if actual_level == target_level:
        return float(1.0 / (1.0 + math.exp(-level_log_probability)) + 0.5)
    return float(-penalty * abs(actual_level - target_level))


def total_reward(progress: float, scaffold: float) -> float:
    """Compute Equation 9 without introducing an extra weighting coefficient."""

    if not math.isfinite(progress) or not math.isfinite(scaffold):
        raise ValueError("reward components must be finite")
    return float(progress + scaffold)


def discounted_return(turn_rewards: Sequence[float], *, gamma: float = 0.95) -> float:
    """Compute the rollout return R_i = sum_t gamma**t r_t."""

    rewards = _finite(turn_rewards, "turn_rewards")
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be finite and in [0, 1]")
    return float(sum((gamma**turn) * reward for turn, reward in enumerate(rewards)))
