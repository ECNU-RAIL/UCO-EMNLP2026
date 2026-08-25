import asyncio
import json

import pytest

from verl.uco.clients import (
    OracleClientConfig,
    StudentClient,
    StudentClientConfig,
    build_student_messages,
    extract_candidate_log_probability,
    parse_candidates,
    parse_scaffold_hints,
    parse_scaffold_level,
)
from verl.services import gemini_service


def test_oracle_configuration_requires_environment_key(monkeypatch) -> None:
    monkeypatch.delenv("ORACLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ORACLE_API_KEY"):
        OracleClientConfig.from_env()


def test_oracle_configuration_uses_paper_model(monkeypatch) -> None:
    monkeypatch.setenv("ORACLE_API_KEY", "test-only-key")
    monkeypatch.delenv("ORACLE_MODEL", raising=False)
    config = OracleClientConfig.from_env()
    assert config.model == "gemini-2.5-pro"
    assert config.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


def test_student_configuration_uses_fixed_paper_model() -> None:
    config = StudentClientConfig()
    assert config.model == "Qwen/Qwen2.5-14B-Instruct"


def test_candidate_log_probability_is_summed_from_character_offset() -> None:
    payload = {
        "choices": [
            {
                "logprobs": {
                    "text_offset": [0, 5, 10, 14],
                    "token_logprobs": [None, -0.1, -0.2, -0.3],
                }
            }
        ]
    }
    assert extract_candidate_log_probability(payload, candidate_start=10) == pytest.approx(-0.5)


def test_student_messages_preserve_teacher_as_user_and_student_as_assistant() -> None:
    history = [
        {"role": "user", "content": "Solve x + 1 = 2"},
        {"role": "assistant", "content": "What should we undo first?"},
        {"role": "user", "content": "Subtract one."},
    ]
    messages = build_student_messages("Solve x + 1 = 2", history)
    assert messages[0]["role"] == "system"
    assert messages[1:] == [
        {"role": "user", "content": "What should we undo first?"},
        {"role": "assistant", "content": "Subtract one."},
    ]


def test_oracle_candidate_parser_requires_requested_count() -> None:
    content = json.dumps({"candidates": ["step one", "step two"]})
    assert parse_candidates(content, expected_count=2) == ["step one", "step two"]
    with pytest.raises(ValueError, match="exactly 3"):
        parse_candidates(content, expected_count=3)


def test_oracle_scaffold_parser_requires_all_five_levels() -> None:
    hints = [f"level {level}" for level in range(5)]
    assert parse_scaffold_hints(json.dumps({"hints": hints})) == hints
    with pytest.raises(ValueError, match="five"):
        parse_scaffold_hints(json.dumps({"hints": hints[:4]}))


@pytest.mark.parametrize(("content", "expected"), [("2", 2), ('{"level": 4}', 4)])
def test_scaffold_level_parser_accepts_only_zero_to_four(content, expected) -> None:
    assert parse_scaffold_level(content) == expected
    with pytest.raises(ValueError):
        parse_scaffold_level("5")


def test_student_client_rejects_mock_log_probabilities() -> None:
    client = StudentClient(StudentClientConfig())
    with pytest.raises(ValueError):
        client.validate_candidate_scores([-1.0, float("nan")])


def test_oracle_service_exposes_all_paper_support_endpoints(monkeypatch) -> None:
    class FakeOracle:
        async def generate_candidates(self, problem, history, teacher_action, *, count=5):
            return [f"candidate {index}" for index in range(count)]

        async def generate_scaffold_hints(self, problem, history, student_response):
            return [f"hint {index}" for index in range(5)]

        async def classify_scaffold_level(self, teacher_action):
            return 2

    monkeypatch.setattr(gemini_service, "get_oracle_client", lambda: FakeOracle())
    candidates = asyncio.run(
        gemini_service.generate_candidates(
            gemini_service.CandidateRequest(problem="p", dialogue_history=[], teacher_action="a", count=5)
        )
    )
    hints = asyncio.run(
        gemini_service.generate_scaffold_hints(
            gemini_service.ScaffoldHintRequest(problem="p", dialogue_history=[], student_response="s")
        )
    )
    level = asyncio.run(gemini_service.classify_scaffold_level(gemini_service.LevelRequest(teacher_action="a")))
    assert len(candidates.candidates) == 5
    assert len(hints.hints) == 5
    assert level.level == 2
