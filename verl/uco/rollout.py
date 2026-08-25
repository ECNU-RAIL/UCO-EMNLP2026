"""Small integration helpers for wiring UCO into verl rollouts."""

from __future__ import annotations

from typing import Any, Sequence

from .rewards import discounted_return


def append_student_observation(request: Any, processing_class: Any, observation: str) -> None:
    if not observation.strip():
        raise ValueError("student observation must not be empty")
    request.add_user_message(processing_class, observation)


def sequence_reward(turn_rewards: Sequence[float], *, gamma: float = 0.95) -> float:
    return discounted_return(turn_rewards, gamma=gamma)
