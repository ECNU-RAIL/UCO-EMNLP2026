#!/usr/bin/env bash
set -euo pipefail

: "${ORACLE_API_KEY:?Set ORACLE_API_KEY in the environment}"
: "${STUDENT_SERVICE_URL:=http://127.0.0.1:30000}"

test -f data/processed/bigmath_train.parquet || {
  echo "Missing data/processed/bigmath_train.parquet; run examples/uco/prepare_bigmath.py first." >&2
  exit 1
}
test -f data/processed/bigmath_validation.parquet || {
  echo "Missing data/processed/bigmath_validation.parquet; run examples/uco/prepare_bigmath.py first." >&2
  exit 1
}

python -m verl.trainer.main_ppo \
  --config-path "$(pwd)/examples/uco/config" \
  --config-name grpo_trainer
