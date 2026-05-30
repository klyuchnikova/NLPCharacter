#!/usr/bin/env bash
# Full eval pipeline: pairwise judge → re-extract traits (/2) → steering → score.
#
# Usage:
#   conda activate dl_inference
#   source configs/.env
#   ./scripts/run_eval_pipeline.sh
#
# Skips inference if CSVs exist. Set REEXTRACT=1 to rebuild trait vectors with /2.
# Steering uses held-out eval questions (max 100 per target).

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL")}"
JUDGE="${JUDGE:-meta-llama/llama-3.3-70b-instruct}"
JUDGE_MODE="${JUDGE_MODE:-api}"
MAX_EXAMPLES="${MAX_EXAMPLES:-100}"
LAYER="${LAYER:-14}"
EMOTION_COEFFS="${EMOTION_COEFFS:-0,2,4}"
TRAIT_COEFFS="${TRAIT_COEFFS:-0,1,2}"

EMOTION_DIR="${EMOTION_DIR:-eval_emotion/${MODEL_TAG}}"
TRAIT_DIR="${TRAIT_DIR:-eval_trait/${MODEL_TAG}}"
EMOTION_VEC="${EMOTION_VEC:-emotion_vectors/${MODEL_TAG}}"
TRAIT_VEC="${TRAIT_VEC:-persona_vectors/${MODEL_TAG}}"
RESULTS="${RESULTS:-results/${MODEL_TAG}}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-${OPENROUTER_API_KEY:-}}"

mkdir -p "$RESULTS"

if [[ "$JUDGE_MODE" == "offline" ]]; then
  echo "JUDGE_MODE=offline — use ./scripts/run_eval_pipeline_offline.sh instead"
  echo "  export  → build judge JSON batches"
  echo "  import  → after external LLM, load completed.json"
  exit 0
fi

echo "=== 1/6 Pairwise LLM on inference CSVs (limit ${MAX_EXAMPLES}) ==="
python -m emotion.run_pairwise_judge \
  --data-dir "$EMOTION_DIR" \
  --emotion all \
  --limit "$MAX_EXAMPLES" \
  --model "$JUDGE" \
  --out "$RESULTS/judge_emotion_pairwise.csv"

python -m trait.run_pairwise_judge \
  --data-dir "$TRAIT_DIR" \
  --trait bigfive \
  --limit "$MAX_EXAMPLES" \
  --model "$JUDGE" \
  --out "$RESULTS/judge_trait_pairwise.csv"

if [[ "${REEXTRACT:-0}" == "1" ]]; then
  echo ""
  echo "=== 2/6 Re-extract vectors (traits /2, judge-filtered) ==="
  python -m emotion.extract_vectors \
    --model_name "$MODEL" \
    --data-dir "$EMOTION_DIR" \
    --save-dir "$EMOTION_VEC" \
    --emotion all \
    --judge-scores "$RESULTS/judge_emotion_pairwise.csv" \
    --threshold 60

  python -m trait.extract_vectors \
    --model_name "$MODEL" \
    --data-dir "$TRAIT_DIR" \
    --save-dir "$TRAIT_VEC" \
    --trait bigfive \
    --version extract \
    --judge-scores "$RESULTS/judge_trait_pairwise.csv" \
    --threshold 60
else
  echo ""
  echo "=== 2/6 Skipping re-extract (set REEXTRACT=1 to rebuild trait vectors with /2) ==="
fi

echo ""
echo "=== 3/6 Emotion steering benchmark ==="
python -m eval.steer_eval \
  --kind emotion \
  --targets anger,fear,joy,sadness,guilt,shame,disgust \
  --emotion-vector-dir "$EMOTION_VEC" \
  --layers "$LAYER" \
  --coeffs "$EMOTION_COEFFS" \
  --max-examples "$MAX_EXAMPLES" \
  --out "$RESULTS/steer_emotion.csv"

echo ""
echo "=== 4/6 Trait steering benchmark ==="
python -m eval.steer_eval \
  --kind trait \
  --targets inventive,dependable,outgoing,compassionate,nervous \
  --trait-vector-dir "$TRAIT_VEC" \
  --layers "$LAYER" \
  --coeffs "$TRAIT_COEFFS" \
  --max-examples "$MAX_EXAMPLES" \
  --out "$RESULTS/steer_trait.csv"

echo ""
echo "=== 5/6 Combo steering (emotion + trait) ==="
python -m eval.steer_eval \
  --kind combo \
  --targets "anger+outgoing,joy+nervous" \
  --emotion-vector-dir "$EMOTION_VEC" \
  --trait-vector-dir "$TRAIT_VEC" \
  --layers "$LAYER" \
  --coeffs "0,1" \
  --max-examples "$MAX_EXAMPLES" \
  --out "$RESULTS/steer_combo.csv"

echo ""
echo "=== 6/6 Score steered outputs (dumb test + pairwise LLM) ==="
python -m eval.score_steered \
  --csv "$RESULTS/steer_emotion.csv" \
  --mode both \
  --model "$JUDGE" \
  --out "$RESULTS/scores_emotion.csv"

python -m eval.score_steered \
  --csv "$RESULTS/steer_trait.csv" \
  --mode both \
  --model "$JUDGE" \
  --out "$RESULTS/scores_trait.csv"

python -m eval.score_steered \
  --csv "$RESULTS/steer_combo.csv" \
  --mode both \
  --model "$JUDGE" \
  --out "$RESULTS/scores_combo.csv"

echo ""
echo "Done. Key outputs:"
echo "  Pairwise (extraction): $RESULTS/judge_emotion_pairwise.csv, judge_trait_pairwise.csv"
echo "  Steering CSVs:         $RESULTS/steer_{emotion,trait,combo}.csv"
echo "  Score summaries:       $RESULTS/scores_{emotion,trait,combo}.csv"
