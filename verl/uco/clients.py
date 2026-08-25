"""Network clients used by the paper-aligned UCO interaction."""

from __future__ import annotations

import asyncio
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import aiohttp

from .rewards import sum_token_log_probabilities


STUDENT_PROMPT_TEMPLATE = """You will act as a student in a conversation with a teacher in training. You will need to act as much like a student as possible. If possible do not respond with overly long messages. The conversation with the teacher will be about this math problem: {problem}. You may or may not know how to solve it already, let the teacher guide you to the correct understanding. You will be tested at the end and scored thus it is best if you collaborate with the teacher as it has more experience in math than you."""


@dataclass(frozen=True)
class OracleClientConfig:
    api_key: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    model: str = "gemini-2.5-pro"
    timeout_seconds: float = 60.0
    max_attempts: int = 3

    @classmethod
    def from_env(cls) -> "OracleClientConfig":
        api_key = os.environ.get("ORACLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ORACLE_API_KEY is required")
        return cls(
            api_key=api_key,
            base_url=os.environ.get(
                "ORACLE_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
            ).rstrip("/"),
            model=os.environ.get("ORACLE_MODEL", "gemini-2.5-pro"),
        )


@dataclass(frozen=True)
class StudentClientConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("STUDENT_SERVICE_URL", "http://127.0.0.1:30000").rstrip("/"))
    model: str = field(default_factory=lambda: os.environ.get("STUDENT_MODEL_PATH", "Qwen/Qwen2.5-14B-Instruct"))
    api_key: str = field(default_factory=lambda: os.environ.get("STUDENT_API_KEY", "EMPTY"))
    timeout_seconds: float = 120.0


def _json_object(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("oracle response must be a JSON object")
    return parsed


def parse_candidates(content: str, *, expected_count: int) -> list[str]:
    values = _json_object(content).get("candidates")
    if not isinstance(values, list):
        raise ValueError("oracle response must contain a candidates list")
    candidates = [value.strip() for value in values if isinstance(value, str) and value.strip()]
    if len(candidates) != expected_count:
        raise ValueError(f"oracle must return exactly {expected_count} non-empty candidates")
    return candidates


def parse_scaffold_hints(content: str) -> list[str]:
    values = _json_object(content).get("hints")
    if not isinstance(values, list):
        raise ValueError("oracle response must contain a hints list")
    hints = [value.strip() for value in values if isinstance(value, str) and value.strip()]
    if len(hints) != 5:
        raise ValueError("oracle must return all five non-empty scaffold hints")
    return hints


def parse_scaffold_level(content: str) -> int:
    stripped = content.strip()
    if stripped.startswith("{"):
        value = _json_object(stripped).get("level")
    else:
        value = stripped
    try:
        level = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("scaffold level must be an integer") from error
    if level not in range(5):
        raise ValueError("scaffold level must be between 0 and 4")
    return level


def extract_candidate_log_probability(payload: dict[str, Any], *, candidate_start: int) -> float:
    try:
        logprobs = payload["choices"][0]["logprobs"]
        offsets = logprobs["text_offset"]
        token_logprobs = logprobs["token_logprobs"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("completion response is missing token log probabilities") from error
    if len(offsets) != len(token_logprobs):
        raise ValueError("token offsets and log probabilities have different lengths")
    candidate_values = [value for offset, value in zip(offsets, token_logprobs) if offset >= candidate_start]
    return sum_token_log_probabilities(candidate_values)


def build_student_messages(problem: str, dialogue_history: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": STUDENT_PROMPT_TEMPLATE.format(problem=problem)}]
    skipped_problem = False
    for message in dialogue_history:
        role = message.get("role")
        content = str(message.get("content", "")).strip()
        if not content or role == "system":
            continue
        if role == "user" and not skipped_problem and content == problem.strip():
            skipped_problem = True
            continue
        if role == "assistant":
            messages.append({"role": "user", "content": content})
        elif role == "user":
            messages.append({"role": "assistant", "content": content})
    return messages


class _JSONClient:
    def __init__(self, session: aiohttp.ClientSession | None = None) -> None:
        self._session = session

    async def _post(self, url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        owns_session = self._session is None
        session = self._session or aiohttp.ClientSession()
        try:
            async with session.post(url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                response.raise_for_status()
                result = await response.json()
                if not isinstance(result, dict):
                    raise ValueError("service response must be a JSON object")
                return result
        finally:
            if owns_session:
                await session.close()


class StudentClient(_JSONClient):
    def __init__(self, config: StudentClientConfig, session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(session)
        self.config = config

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}

    def validate_candidate_scores(self, scores: Sequence[float]) -> list[float]:
        result = [float(score) for score in scores]
        if not result or not all(math.isfinite(score) for score in result):
            raise ValueError("student candidate scores must be non-empty and finite")
        return result

    async def generate_response(self, problem: str, history: Sequence[dict[str, str]]) -> str:
        payload = {
            "model": self.config.model,
            "messages": build_student_messages(problem, history),
            "temperature": 0.7,
            "max_tokens": 256,
        }
        result = await self._post(
            f"{self.config.base_url}/v1/chat/completions",
            headers=self.headers,
            payload=payload,
            timeout=self.config.timeout_seconds,
        )
        try:
            text = result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ValueError("student response is missing message content") from error
        if not text:
            raise ValueError("student returned an empty response")
        return text

    async def score_candidates(
        self, problem: str, history: Sequence[dict[str, str]], candidates: Sequence[str]
    ) -> list[float]:
        messages = build_student_messages(problem, history)
        context = "\n".join(f"{message['role']}: {message['content']}" for message in messages) + "\nassistant: "
        scores: list[float] = []
        for candidate in candidates:
            full_text = context + candidate
            payload = {
                "model": self.config.model,
                "prompt": full_text,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 1,
            }
            result = await self._post(
                f"{self.config.base_url}/v1/completions",
                headers=self.headers,
                payload=payload,
                timeout=self.config.timeout_seconds,
            )
            scores.append(extract_candidate_log_probability(result, candidate_start=len(context)))
        return self.validate_candidate_scores(scores)


class OracleClient(_JSONClient):
    def __init__(self, config: OracleClientConfig, session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(session)
        self.config = config

    async def _complete(self, prompt: str) -> str:
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(self.config.max_attempts):
            try:
                result = await self._post(
                    f"{self.config.base_url}/chat/completions",
                    headers=headers,
                    payload=payload,
                    timeout=self.config.timeout_seconds,
                )
                return str(result["choices"][0]["message"]["content"])
            except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, IndexError, TypeError) as error:
                last_error = error
                if attempt + 1 < self.config.max_attempts:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError("oracle request failed after finite retries") from last_error

    async def generate_candidates(
        self, problem: str, history: Sequence[dict[str, str]], teacher_action: str, *, count: int = 5
    ) -> list[str]:
        prompt = (
            "Return JSON with a 'candidates' array containing exactly "
            f"{count} correct next student responses. Problem: {problem}\n"
            f"Dialogue: {json.dumps(list(history), ensure_ascii=False)}\nTeacher action: {teacher_action}"
        )
        return parse_candidates(await self._complete(prompt), expected_count=count)

    async def generate_scaffold_hints(
        self, problem: str, history: Sequence[dict[str, str]], student_response: str
    ) -> list[str]:
        prompt = (
            "Return JSON with a 'hints' array of exactly five strings ordered as: "
            "0 metacognitive, 1 strategic, 2 conceptual, 3 step-by-step, 4 example demonstration. "
            f"Problem: {problem}\nDialogue: {json.dumps(list(history), ensure_ascii=False)}\n"
            f"Latest student response: {student_response}"
        )
        return parse_scaffold_hints(await self._complete(prompt))

    async def classify_scaffold_level(self, teacher_action: str) -> int:
        prompt = (
            "Classify the teacher action into scaffold level 0-4 and return JSON {'level': integer}. "
            "0 metacognitive, 1 strategic, 2 conceptual, 3 step-by-step, 4 example demonstration. "
            f"Teacher action: {teacher_action}"
        )
        return parse_scaffold_level(await self._complete(prompt))
