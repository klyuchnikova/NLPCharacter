#!/usr/bin/env bash
# Judge score distributions + emotion/trait vector cosine heatmaps for the report.
#
# Usage:
#   conda activate dl_inference
#   ./scripts/plot_report.sh
#
# Requires judge JSON; vector heatmaps need emotion_vectors/ and persona_vectors/ locally.

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

MODEL_TAG="${MODEL_TAG:-Qwen2.5-3B-Instruct}"
JUDGE_JSON="${JUDGE_JSON:-results/qwen-3b-instruct/deepseek_prompts_markup_extract.json}"
COLLISION="${COLLISION:-results/${MODEL_TAG}_emotion_trait_collision.csv}"
EMOTION_VEC="${EMOTION_VEC:-emotion_vectors/${MODEL_TAG}}"
TRAIT_VEC="${TRAIT_VEC:-persona_vectors/${MODEL_TAG}}"

ARGS=(
  --judge-json "$JUDGE_JSON"
  --figures-dir figures
  --latex-dir docs/latex
  --layer "${LAYER:--1}"
)

if [[ -f "$COLLISION" ]]; then
  ARGS+=(--collision-csv "$COLLISION")
fi
if [[ -d "$EMOTION_VEC" ]]; then
  ARGS+=(--emotion-dir "$EMOTION_VEC")
fi
if [[ -d "$TRAIT_VEC" ]]; then
  ARGS+=(--trait-dir "$TRAIT_VEC")
fi

python -m analysis.plot_report "${ARGS[@]}" "$@"

STEERING_SUMMARY="${STEERING_SUMMARY:-results/qwen-3b-instruct/emotion_steering_classifier/summary.csv}"
if [[ -f "$STEERING_SUMMARY" ]]; then
  python -m analysis.plot_steering_scores --summary "$STEERING_SUMMARY" --figures-dir figures
fi

echo ""
echo "Figures: figures/"
echo "Steering: figures/steering_score_vs_layer.png, figures/steering/by_emotion/"
echo "LaTeX:   docs/latex/"
