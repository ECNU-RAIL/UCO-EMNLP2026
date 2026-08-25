import asyncio

import pytest

from verl.uco.interaction import UCOInteraction
from verl.uco.rollout import append_student_observation, sequence_reward


class FakeStudentClient:
    def __init__(self) -> None:
        self.generated_histories = []

    async def generate_response(self, problem, history):
        self.generated_histories.append(list(history))
        return "student reply"

    async def score_candidates(self, problem, history, candidates):
        if len(candidates) > 1:
            return [-2.0, -1.0, -3.0, -4.0, -5.0]
        hint = history[-1]["content"]
        level = int(hint.rsplit(" ", 1)[-1])
        return [[-4.0, -2.0, -0.5, -1.0, -3.0][level]]


class FakeOracleClient:
    async def generate_candidates(self, problem, history, teacher_action, *, count=5):
        assert history[-1]["role"] == "assistant"
        return [f"candidate {index}" for index in range(count)]

    async def generate_scaffold_hints(self, problem, history, student_response):
        return [f"hint level {index}" for index in range(5)]

    async def classify_scaffold_level(self, teacher_action):
        return 1


class FakeSemanticScorer:
    def similarities(self, student_response, candidates):
        return [0.1, 0.8, 0.3, 0.2, 0.4]


def make_interaction() -> tuple[UCOInteraction, FakeStudentClient]:
    student = FakeStudentClient()
    interaction = UCOInteraction(
        {"max_turns": 10, "num_candidates": 5, "random_seed": 7},
        student_client=student,
        oracle_client=FakeOracleClient(),
        semantic_scorer=FakeSemanticScorer(),
    )
    return interaction, student


def test_teacher_action_produces_student_observation_and_paper_reward() -> None:
    interaction, student = make_interaction()
    messages = [
        {"role": "user", "content": "problem"},
        {"role": "assistant", "content": "teacher hint"},
    ]
    done, observation, reward, metrics = asyncio.run(
        interaction.generate_response(
            "instance-1",
            messages,
            init_instance={"problem": "problem", "ground_truth": "student reply"},
        )
    )
    assert done is False
    assert observation == "student reply"
    assert student.generated_histories[0][-1] == {"role": "assistant", "content": "teacher hint"}
    assert metrics["teacher_action"] == "teacher hint"
    assert metrics["actual_scaffold_level"] == 1
    assert metrics["target_scaffold_level"] == 1
    assert reward == pytest.approx(metrics["r_progress"] + metrics["r_scaffold"])
    assert metrics["r_total"] == pytest.approx(reward)


def test_correct_student_text_does_not_add_bonus_or_force_termination() -> None:
    interaction, _ = make_interaction()
    done, _, reward, metrics = asyncio.run(
        interaction.generate_response(
            "instance-2",
            [{"role": "user", "content": "problem"}, {"role": "assistant", "content": "guide"}],
            init_instance={"problem": "problem", "ground_truth": "student reply"},
        )
    )
    assert done is False
    assert "correctness_bonus" not in metrics
    assert reward == pytest.approx(metrics["r_total"])


def test_teacher_controls_end_of_conversation() -> None:
    interaction, student = make_interaction()
    done, observation, reward, metrics = asyncio.run(
        interaction.generate_response(
            "instance-3",
            [{"role": "user", "content": "problem"}, {"role": "assistant", "content": "<end_of_conversation>"}],
            init_instance={"problem": "problem"},
        )
    )
    assert done is True
    assert observation == ""
    assert reward == 0.0
    assert metrics["termination"] == "teacher"
    assert student.generated_histories == []


def test_missing_teacher_action_fails_closed() -> None:
    interaction, _ = make_interaction()
    with pytest.raises(ValueError, match="assistant"):
        asyncio.run(
            interaction.generate_response(
                "instance-4",
                [{"role": "user", "content": "problem"}],
                init_instance={"problem": "problem"},
            )
        )


def test_verl_registry_path_uses_canonical_uco_interaction() -> None:
    from verl.interactions.teacher_student_interaction import TeacherStudentInteraction

    assert issubclass(TeacherStudentInteraction, UCOInteraction)


def test_rollout_appends_fixed_student_as_user_and_discounts_turn_rewards() -> None:
    class FakeRequest:
        def __init__(self) -> None:
            self.calls = []

        def add_user_message(self, processing_class, content) -> None:
            self.calls.append((processing_class, content))

    request = FakeRequest()
    append_student_observation(request, "tokenizer", "student reply")
    assert request.calls == [("tokenizer", "student reply")]
    assert sequence_reward([1.0, 2.0]) == pytest.approx(1.0 + 0.95 * 2.0)
