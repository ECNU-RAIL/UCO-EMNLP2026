"""Reward-manager adapter for UCO's precomputed rollout return."""

from __future__ import annotations

from typing import Any

import torch

from .registry import register


@register("teacher_student")
class TeacherStudentRewardManager:
    """Pass the paper-aligned rollout reward to the trainer unchanged."""

    def __init__(self, tokenizer: Any, **_: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, data: Any, return_dict: bool = False, **_: Any) -> dict[str, Any]:
        del return_dict
        batch = getattr(data, "batch", None)
        if batch is None or "rewards" not in batch:
            raise ValueError("precomputed UCO rewards are required from the multi-turn rollout")
        rewards = batch["rewards"]
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.as_tensor(rewards, dtype=torch.float32)
        if not torch.isfinite(rewards).all():
            raise ValueError("precomputed UCO rewards must be finite")
        return {"reward_tensor": rewards, "reward_extra_info": {}}
