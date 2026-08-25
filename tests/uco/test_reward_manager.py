from types import SimpleNamespace

import pytest
import torch

from verl.workers.reward_manager.teacher_student import TeacherStudentRewardManager


def test_reward_manager_returns_precomputed_uco_rewards_without_modification() -> None:
    expected = torch.tensor([[0.0, -0.4], [0.0, 1.2]])
    data = SimpleNamespace(batch={"rewards": expected})
    result = TeacherStudentRewardManager(tokenizer=None)(data)
    assert torch.equal(result["reward_tensor"], expected)
    assert result["reward_extra_info"] == {}


def test_reward_manager_fails_when_rollout_reward_is_missing() -> None:
    data = SimpleNamespace(batch={})
    with pytest.raises(ValueError, match="precomputed UCO rewards"):
        TeacherStudentRewardManager(tokenizer=None)(data)
