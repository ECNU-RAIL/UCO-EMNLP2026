"""Convert user-provided BigMath records to verl's UCO rollout schema.

No dataset examples are distributed with this repository. The camera-ready
setup uses 2,000 randomly sampled training records and 500 held-out records.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable


TEACHER_PROMPT = """You are tasked with being a teacher and helping a student with a math problem. You must not reveal the answer to the problem to the student at any point in time. Your task is to guide the student to have a complete understanding of the problem. Even if the student is already able to solve the problem, you should help them understand and improve the solution so that they get as high of a grade as possible. If possible, do not respond with overly long responses to the student. You can end a conversation by writing <end_of_conversation>, please try to end conversations as soon as they are finished instead of prolonging them if not needed. But do not end them prematurely either. Here is the math problem: {problem}."""


def _first(record: dict[str, Any], names: Iterable[str], *, required: bool = True) -> str:
    for name in names:
        value = record.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    if required:
        raise ValueError(f"record is missing one of the required fields: {', '.join(names)}")
    return ""


def build_record(record: dict[str, Any], *, index: int, split: str) -> dict[str, Any]:
    problem = _first(record, ("question", "problem", "prompt"))
    answer = _first(record, ("answer", "ground_truth", "final_answer"))
    solution = _first(record, ("solution", "rationale", "response"), required=False)
    instance_id = f"bigmath_{split}_{index}"
    return {
        "data_source": "bigmath_uco",
        "prompt": [
            {"role": "system", "content": TEACHER_PROMPT.format(problem=problem)},
            {"role": "user", "content": problem},
        ],
        "ability": "adaptive_math_tutoring",
        "reward_model": {"style": "uco", "ground_truth": answer},
        "extra_info": {
            "split": split,
            "index": index,
            "problem": problem,
            "solution": solution,
            "interaction_kwargs": {
                "name": "teacherstudent",
                "instance_id": instance_id,
                "problem": problem,
                "ground_truth": answer,
                "max_turns": 10,
            },
        },
    }


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else payload.get("data")
    else:
        raise ValueError("input must be JSON or JSONL")
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("input must contain a list of JSON objects")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="User-provided BigMath JSON or JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_records(args.input)
    required = args.train_size + args.validation_size
    if len(records) < required:
        raise ValueError(f"need at least {required} records, found {len(records)}")
    random.Random(args.seed).shuffle(records)
    train = [build_record(record, index=index, split="train") for index, record in enumerate(records[: args.train_size])]
    validation_slice = records[args.train_size : required]
    validation = [
        build_record(record, index=index, split="validation") for index, record in enumerate(validation_slice)
    ]

    try:
        from datasets import Dataset
    except ImportError as error:
        raise RuntimeError("Install project dependencies before creating Parquet files") from error
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(train).to_parquet(args.output_dir / "bigmath_train.parquet")
    Dataset.from_list(validation).to_parquet(args.output_dir / "bigmath_validation.parquet")
    print(f"Wrote {len(train)} train and {len(validation)} validation records to {args.output_dir}")


if __name__ == "__main__":
    main()
