#!/usr/bin/env bash
# End-to-end: emotion + trait inference → vectors → collision matrix.
# No SAE. Uses Qwen2.5-3B-Instruct + vLLM by default (works with vLLM 0.6.x).
#
# Usage:
#   conda activate dl_inference
#   source configs/.env
#   ./scripts/run_qwen_vectors_pipeline.sh
#
# Subsets:
#   TRAITS="outgoing nervous" EMOTIONS="anger joy" ./scripts/run_qwen_vectors_pipeline.sh
#   VERSION=eval  # held-out questions (trait_data_eval / emotion_data_eval)
#   INFER_BACKEND=hf  # if vLLM unavailable

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
INFER_BACKEND="${INFER_BACKEND:-vllm}"
VERSION="${VERSION:-extract}"
MODEL_TAG="$(basename "$MODEL")"

EMOTION_DIR="${EMOTION_DIR:-eval_emotion/${MODEL_TAG}}"
TRAIT_DIR="${TRAIT_DIR:-eval_trait/${MODEL_TAG}}"
EMOTION_VEC_DIR="${EMOTION_VEC_DIR:-emotion_vectors/${MODEL_TAG}}"
TRAIT_VEC_DIR="${TRAIT_VEC_DIR:-persona_vectors/${MODEL_TAG}}"
COLLISION_OUT="${COLLISION_OUT:-results/${MODEL_TAG}_emotion_trait_collision.csv}"

echo "=== Step 1/4: emotion inference (${VERSION}) ==="
EMOTION_ARGS=()
if [[ -n "${EMOTIONS:-}" ]]; then
  # shellcheck disable=SC2206
  EMOTION_ARR=($EMOTIONS)
  EMOTION_ARGS=(--emotions "${EMOTION_ARR[@]}")
fi
MODEL="$MODEL" INFER_BACKEND="$INFER_BACKEND" VERSION="$VERSION" OUT_DIR="$EMOTION_DIR" \
  ./scripts/run_emotion_inference_all.sh "${EMOTION_ARGS[@]}"

echo ""
echo "=== Step 2/4: trait inference (${VERSION}) ==="
TRAIT_ARGS=()
if [[ -n "${TRAITS:-}" ]]; then
  # shellcheck disable=SC2206
  TRAIT_ARR=($TRAITS)
  TRAIT_ARGS=(--traits "${TRAIT_ARR[@]}")
fi
MODEL="$MODEL" INFER_BACKEND="$INFER_BACKEND" VERSION="$VERSION" OUT_DIR="$TRAIT_DIR" \
  ./scripts/run_trait_inference_all.sh "${TRAIT_ARGS[@]}"

echo ""
echo "=== Step 3/4: extract vectors (all matched pairs, no judge filter) ==="
python -m emotion.extract_vectors \
  --model_name "$MODEL" \
  --data-dir "$EMOTION_DIR" \
  --save-dir "$EMOTION_VEC_DIR" \
  --emotion all

python -m trait.extract_vectors \
  --model_name "$MODEL" \
  --data-dir "$TRAIT_DIR" \
  --save-dir "$TRAIT_VEC_DIR" \
  --trait all \
  --version "$VERSION"

echo ""
echo "=== Step 4/4: emotion × trait collision matrix ==="
python analysis/compare_vector_spaces.py \
  --emotion-dir "$EMOTION_VEC_DIR" \
  --trait-dir "$TRAIT_VEC_DIR" \
  --layer "${LAYER:--1}" \
  --out "$COLLISION_OUT"

echo ""
echo "Done."
echo "  Emotion CSVs:  $EMOTION_DIR"
echo "  Trait CSVs:    $TRAIT_DIR"
echo "  Emotion vecs:  $EMOTION_VEC_DIR"
echo "  Trait vecs:    $TRAIT_VEC_DIR"
echo "  Collision:     $COLLISION_OUT"
echo ""
echo "Next: full eval pipeline (pairwise judge → steering → dumb + LLM scores):"
echo "  REEXTRACT=1 ./scripts/run_eval_pipeline.sh"
echo ""
echo "Note: trait vectors use (mean(pos)-mean(neg))/2; re-extract after updating:"
echo "  REEXTRACT=1 ./scripts/run_eval_pipeline.sh"
