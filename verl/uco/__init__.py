"""Paper-aligned components for Unidirectional Cognitive Optimization."""

from .rewards import (
    UCORewardConfig,
    discounted_return,
    progress_reward,
    scaffold_reward,
    sum_token_log_probabilities,
    total_reward,
    zpd_level,
)

__all__ = [
    "UCORewardConfig",
    "discounted_return",
    "progress_reward",
    "scaffold_reward",
    "sum_token_log_probabilities",
    "total_reward",
    "zpd_level",
]
