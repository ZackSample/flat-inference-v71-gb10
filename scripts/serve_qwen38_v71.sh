#!/usr/bin/env bash
# Launch Qwen3.8-27B-NVFP4 with Official Flat Inference v7.1 (Stéphane Fourdrinier, DOI: 10.5281/zenodo.25772344)
# Usage:
#   TENSORFOLD_BIN=/path/to/tensorfold-native MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 ./serve_qwen38_v71.sh
set -euo pipefail

TENSORFOLD_BIN="${TENSORFOLD_BIN:-tensorfold-native}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your Qwen3.8-27B-NVFP4 checkpoint directory}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8089}"
CONTEXT="${CONTEXT:-262144}"
YARN_FACTOR="${YARN_FACTOR:-}"
MODE="${TF_QWEN35_V71_MODE:-planes}"       # planes | full_q4 | q43 | bf16
BETA_MILLE="${TF_QWEN35_V71_BETA_MILLE:-100}"
RHO_MILLE="${TF_QWEN35_V71_RHO_MILLE:-1000}"
CAP34="${TF_QWEN35_V71_CAP34:-0}"
PROPE="${TF_QWEN35_V71_PROPE:-1}"
MTP_UNION="${TF_QWEN35_V71_MTP_UNION:-1}"
USE_MTP="${USE_MTP:-1}"

DRAFT_ARGS=()
if [ "$USE_MTP" = "1" ]; then
  DRAFT_ARGS=(--drafter "$MODEL_DIR")
else
  DRAFT_ARGS=(--no-drafts)
fi

YARN_ARGS=()
if [ -n "$YARN_FACTOR" ]; then
  YARN_ARGS=(--rope-yarn "$YARN_FACTOR")
fi

exec env \
  TF_QWEN35_V71=1 \
  TF_QWEN35_V71_MODE="$MODE" \
  TF_QWEN35_V71_BETA_MILLE="$BETA_MILLE" \
  TF_QWEN35_V71_RHO_MILLE="$RHO_MILLE" \
  TF_QWEN35_V71_CAP34="$CAP34" \
  TF_QWEN35_V71_PROPE="$PROPE" \
  TF_QWEN35_V71_MTP_UNION="$MTP_UNION" \
  "$TENSORFOLD_BIN" serve "$MODEL_DIR" \
    --host "$HOST" --port "$PORT" \
    --no-thinking --context "$CONTEXT" --parallel 1 --prompt-cache-gib 0 \
    --backend cuda "${YARN_ARGS[@]}" "${DRAFT_ARGS[@]}"
