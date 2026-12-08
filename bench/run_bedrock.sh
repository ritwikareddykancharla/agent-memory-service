#!/usr/bin/env bash
# Re-run the real-model subset against Amazon Bedrock.
# Credentials come from the standard AWS environment; nothing is stored in this repository.
#   AWS_PROFILE=<your profile> ./bench/run_bedrock.sh
#   BEDROCK_LLM_MODEL_ID=us.anthropic.claude-haiku-4-5-20251001-v1:0 AWS_PROFILE=<profile> ./bench/run_bedrock.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-us-west-2}"
export BEDROCK_LLM_MODEL_ID="${BEDROCK_LLM_MODEL_ID:-us.anthropic.claude-sonnet-4-6}"
if [[ -z "${AWS_PROFILE:-}" && -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
  echo "Set AWS_PROFILE (or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY) first." >&2
  exit 1
fi
uv run python -m bench.run_bedrock --max-user-turns "${MAX_USER_TURNS:-40}"
