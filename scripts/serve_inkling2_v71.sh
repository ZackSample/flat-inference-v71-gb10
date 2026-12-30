#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${TF_BIN:-tensorfold-native}"
MODEL="${MODEL:?Set MODEL=/path/to/inkling-2-mini-derisked}"
DRAFTER="${DRAFTER:-}"
PORT="${PORT:-18895}"
CTX="${CTX:-262144}"
NO_DRAFTS="${NO_DRAFTS:-1}"

export TF_INKLING2_V71="${TF_INKLING2_V71:-1}"
export TF_V71_MODE="${TF_V71_MODE:-planes}"
export TF_V71_BETA_MILLE="${TF_V71_BETA_MILLE:-40}"
export TF_V71_RHO_MILLE="${TF_V71_RHO_MILLE:-1000}"
export TF_V71_CAP34="${TF_V71_CAP34:-0}"
export TF_V71_COMPACT_RING="${TF_V71_COMPACT_RING:-0}"

ARGS=(serve "$MODEL" --host 127.0.0.1 --port "$PORT" --context "$CTX" --parallel 1 --prompt-cache-gib 0)
if [[ "$NO_DRAFTS" == "1" || -z "$DRAFTER" ]]; then
  ARGS+=(--no-drafts)
else
  ARGS+=(--drafter "$DRAFTER")
fi
exec "$BIN" "${ARGS[@]}"
