"""Environment-configured oracle service for UCO.

The full request and response contract is implemented alongside the UCO clients.
This module intentionally contains no credentials or machine-specific paths.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from verl.uco.clients import OracleClient, OracleClientConfig


app = FastAPI(title="UCO Oracle Service")
_oracle_client: OracleClient | None = None


class CandidateRequest(BaseModel):
    problem: str
    dialogue_history: list[dict[str, str]] = Field(default_factory=list)
    teacher_action: str
    count: int = Field(default=5, ge=1, le=20)


class CandidateResponse(BaseModel):
    candidates: list[str]


class ScaffoldHintRequest(BaseModel):
    problem: str
    dialogue_history: list[dict[str, str]] = Field(default_factory=list)
    student_response: str


class ScaffoldHintResponse(BaseModel):
    hints: list[str]


class LevelRequest(BaseModel):
    teacher_action: str


class LevelResponse(BaseModel):
    level: int = Field(ge=0, le=4)


def get_oracle_client() -> OracleClient:
    global _oracle_client
    if _oracle_client is None:
        _oracle_client = OracleClient(OracleClientConfig.from_env())
    return _oracle_client


@app.get("/health")
async def health_check() -> dict[str, str]:
    client = get_oracle_client()
    return {"status": "healthy", "model": client.config.model}


@app.post("/generate_candidates", response_model=CandidateResponse)
async def generate_candidates(request: CandidateRequest) -> CandidateResponse:
    candidates = await get_oracle_client().generate_candidates(
        request.problem,
        request.dialogue_history,
        request.teacher_action,
        count=request.count,
    )
    return CandidateResponse(candidates=candidates)


@app.post("/generate_scaffold_hints", response_model=ScaffoldHintResponse)
async def generate_scaffold_hints(request: ScaffoldHintRequest) -> ScaffoldHintResponse:
    hints = await get_oracle_client().generate_scaffold_hints(
        request.problem,
        request.dialogue_history,
        request.student_response,
    )
    return ScaffoldHintResponse(hints=hints)


@app.post("/classify_scaffold_level", response_model=LevelResponse)
async def classify_scaffold_level(request: LevelRequest) -> LevelResponse:
    level = await get_oracle_client().classify_scaffold_level(request.teacher_action)
    return LevelResponse(level=level)
