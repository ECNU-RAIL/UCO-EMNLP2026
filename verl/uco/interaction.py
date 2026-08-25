"""Paper-aligned multi-turn teacher/student environment for UCO."""

from __future__ import annotations

import os
import random
from typing import Any, Protocol, Sequence

from .clients import OracleClient, OracleClientConfig, StudentClient, StudentClientConfig
from .rewards import UCORewardConfig, progress_reward, scaffold_reward, total_reward, zpd_level


class SemanticScorer(Protocol):
    def similarities(self, student_response: str, candidates: Sequence[str]) -> Sequence[float]: ...


class BGESemanticScorer:
    """Cosine similarity scorer using the BGE-M3 model reported in the paper."""

    def __init__(self, model_name_or_path: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name_or_path = model_name_or_path or os.environ.get("BGE_MODEL_PATH", "BAAI/bge-m3")
        self.model = SentenceTransformer(self.model_name_or_path)

    def similarities(self, student_response: str, candidates: Sequence[str]) -> list[float]:
        if not candidates:
            raise ValueError("semantic candidates must not be empty")
        embeddings = self.model.encode([student_response, *candidates], normalize_embeddings=True)
        response_embedding = embeddings[0]
        return [float(response_embedding @ candidate_embedding) for candidate_embedding in embeddings[1:]]


class UCOInteraction:
    """Turn-level UCO environment where the actor is the teacher policy."""

    end_token = "<end_of_conversation>"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        student_client: StudentClient | None = None,
        oracle_client: OracleClient | None = None,
        semantic_scorer: SemanticScorer | None = None,
    ) -> None:
        config = dict(config or {})
        self.config = config
        self.max_turns = int(config.get("max_turns", config.get("max_steps", 10)))
        self.num_candidates = int(config.get("num_candidates", 5))
        if self.max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if self.num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        self.reward_config = UCORewardConfig(
            balance=float(config.get("balance", config.get("lambda_weight", 0.5))),
            alpha=float(config.get("alpha", config.get("alpha_c", 2.0))),
            delta=float(config.get("delta", 0.7)),
            scaffold_penalty=float(config.get("scaffold_penalty", config.get("scaffold_c", 0.2))),
            gamma=float(config.get("gamma", 0.95)),
        )
        self.student_client = student_client or StudentClient(
            StudentClientConfig(
                base_url=str(
                    config.get("student_service_url", os.environ.get("STUDENT_SERVICE_URL", "http://127.0.0.1:30000"))
                ).rstrip("/"),
                model=str(config.get("student_model", os.environ.get("STUDENT_MODEL_PATH", "Qwen/Qwen2.5-14B-Instruct"))),
                api_key=os.environ.get("STUDENT_API_KEY", "EMPTY"),
            )
        )
        if oracle_client is None:
            oracle_config = OracleClientConfig.from_env()
            configured_model = str(config.get("oracle_model", oracle_config.model))
            oracle_config = OracleClientConfig(
                api_key=oracle_config.api_key,
                base_url=oracle_config.base_url,
                model=configured_model,
                timeout_seconds=oracle_config.timeout_seconds,
                max_attempts=oracle_config.max_attempts,
            )
            oracle_client = OracleClient(oracle_config)
        self.oracle_client = oracle_client
        self.semantic_scorer = semantic_scorer or BGESemanticScorer(config.get("embedding_model"))
        self._rng = random.Random(int(config.get("random_seed", 0)))
        self._states: dict[str, dict[str, Any]] = {}

    async def start_interaction(self, instance_id: str | None = None, **kwargs: Any) -> str:
        if instance_id is None:
            instance_id = str(kwargs.get("instance_id", ""))
        if not instance_id:
            raise ValueError("instance_id is required")
        problem = str(kwargs.get("problem", "")).strip()
        if not problem:
            raise ValueError("problem is required")
        self._states[instance_id] = {"problem": problem, "turn": 0}
        return instance_id

    def _state(self, instance_id: str, init_instance: dict[str, Any] | None) -> dict[str, Any]:
        if instance_id not in self._states:
            if not init_instance:
                raise ValueError(f"init_instance is required for new interaction {instance_id}")
            problem = str(init_instance.get("problem", "")).strip()
            if not problem:
                raise ValueError("init_instance.problem is required")
            self._states[instance_id] = {"problem": problem, "turn": 0}
        return self._states[instance_id]

    @staticmethod
    def _teacher_action(messages: Sequence[dict[str, str]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "assistant":
                action = str(message.get("content", "")).strip()
                if action:
                    return action
        raise ValueError("the rollout must contain an assistant teacher action")

    async def generate_response(
        self,
        instance_id: str,
        messages: list[dict[str, str]],
        processing_class: Any = None,
        *,
        init_instance: dict[str, Any] | None = None,
        **_: Any,
    ) -> tuple[bool, str, float, dict[str, Any]]:
        del processing_class
        state = self._state(instance_id, init_instance)
        teacher_action = self._teacher_action(messages)
        if self.end_token in teacher_action:
            return True, "", 0.0, {"termination": "teacher", "teacher_action": teacher_action}

        problem = state["problem"]
        student_response = await self.student_client.generate_response(problem, messages)
        candidates = await self.oracle_client.generate_candidates(
            problem,
            messages,
            teacher_action,
            count=self.num_candidates,
        )
        candidate_log_probabilities = await self.student_client.score_candidates(problem, messages, candidates)
        semantic_similarities = list(self.semantic_scorer.similarities(student_response, candidates))
        r_progress = progress_reward(
            candidate_log_probabilities,
            semantic_similarities,
            balance=self.reward_config.balance,
            alpha=self.reward_config.alpha,
            delta=self.reward_config.delta,
        )

        level_hints = await self.oracle_client.generate_scaffold_hints(problem, messages, student_response)
        sampled_candidate = self._rng.choice(candidates)
        level_probabilities: list[float] = []
        for hint in level_hints:
            counterfactual_history = [*messages[:-1], {"role": "assistant", "content": hint}]
            score = await self.student_client.score_candidates(problem, counterfactual_history, [sampled_candidate])
            level_probabilities.append(score[0])
        target_level = zpd_level(level_probabilities)
        actual_level = await self.oracle_client.classify_scaffold_level(teacher_action)
        r_scaffold = scaffold_reward(
            actual_level=actual_level,
            target_level=target_level,
            level_log_probability=level_probabilities[actual_level],
            penalty=self.reward_config.scaffold_penalty,
        )
        reward = total_reward(r_progress, r_scaffold)

        state["turn"] += 1
        should_terminate = state["turn"] >= self.max_turns
        metrics = {
            "teacher_action": teacher_action,
            "student_observation": student_response,
            "turn": state["turn"],
            "r_progress": r_progress,
            "r_scaffold": r_scaffold,
            "r_total": reward,
            "actual_scaffold_level": actual_level,
            "target_scaffold_level": target_level,
            "level_log_probabilities": level_probabilities,
            "candidate_log_probabilities": candidate_log_probabilities,
            "semantic_similarities": semantic_similarities,
        }
        return should_terminate, student_response, reward, metrics
