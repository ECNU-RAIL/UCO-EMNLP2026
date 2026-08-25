import math

import pytest

from verl.uco.rewards import (
    UCORewardConfig,
    discounted_return,
    progress_reward,
    scaffold_reward,
    sum_token_log_probabilities,
    total_reward,
    zpd_level,
)


def test_paper_defaults_are_immutable_and_exact() -> None:
    config = UCORewardConfig()
    assert config.balance == 0.5
    assert config.alpha == 2.0
    assert config.delta == 0.7
    assert config.scaffold_penalty == 0.2
    assert config.gamma == 0.95
    with pytest.raises((AttributeError, TypeError)):
        config.gamma = 1.0  # type: ignore[misc]


def test_progress_reward_matches_equations_3_to_5() -> None:
    value = progress_reward([-2.0, -1.0], [0.6, 0.9])
    expected = 0.5 * math.tanh(2.0 * -1.0) + 0.5 * (0.9 - 0.7)
    assert value == pytest.approx(expected)


def test_candidate_log_probability_is_token_sum_not_average() -> None:
    assert sum_token_log_probabilities([-0.2, None, -0.3]) == pytest.approx(-0.5)


def test_zpd_moves_one_level_toward_greater_challenge() -> None:
    assert zpd_level([-3.0, -2.0, -0.2, -1.0, -4.0]) == 1
    assert zpd_level([-0.1, -2.0, -3.0, -4.0, -5.0]) == 0


def test_scaffold_reward_matches_equation_8() -> None:
    matched = scaffold_reward(actual_level=2, target_level=2, level_log_probability=-1.0)
    assert matched == pytest.approx(1 / (1 + math.exp(1.0)) + 0.5)
    assert scaffold_reward(actual_level=4, target_level=2, level_log_probability=-1.0) == pytest.approx(-0.4)


def test_total_reward_is_unweighted_sum() -> None:
    assert total_reward(-0.25, 0.8) == pytest.approx(0.55)


def test_discounted_return_uses_paper_gamma() -> None:
    assert discounted_return([1.0, 2.0, 3.0]) == pytest.approx(1 + 0.95 * 2 + 0.95**2 * 3)


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (progress_reward, ([], [0.1])),
        (progress_reward, ([-1.0], [])),
        (zpd_level, ([0.0, 1.0],)),
        (discounted_return, ([float("nan")],)),
        (sum_token_log_probabilities, ([None],)),
    ],
)
def test_invalid_reward_inputs_fail_closed(function, args) -> None:
    with pytest.raises(ValueError):
        function(*args)
