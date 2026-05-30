#!/usr/bin/env bash
# Classifier-based emotion steering eval (no LLM judge).
#
# Usage:
#   conda activate dl_inference
#   ./scripts/run_emotion_steering_eval.sh
#
# Fast run (~10 questions/emotion ≈ 70 eval prompts total for 7 emotions):
#   MAX_PROMPTS=10 ./scripts/run_emotion_steering_eval.sh
#
# Resume after interrupt (checkpoints in output_dir/checkpoints/):
#   ./scripts/run_emotion_steering_eval.sh --resume
#
# Rescore only:
#   ./scripts/run_emotion_steering_eval.sh --score_only --export_latex

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-Qwen2.5-3B-Instruct}"
OUT="${OUT:-results/${MODEL_TAG}/emotion_steering_classifier}"
VEC="${VEC:-emotion_vectors/${MODEL_TAG}}"
LAYERS="${LAYERS:-8 12 16 20}"
COEFFS="${COEFFS:--2 -1 0 1 2 4}"
EMOTIONS="${EMOTIONS:-anger disgust fear guilt joy sadness shame}"
MAX_PROMPTS="${MAX_PROMPTS:-10}"
CLASSIFIER_LABELS="${CLASSIFIER_LABELS:-both}"
CLASSIFIER_PROFILE="${CLASSIFIER_PROFILE:-isear7_ft}"

EXTRA=()
if [[ -n "${MAX_PROMPTS:-}" ]]; then
  EXTRA+=(--max_prompts_per_emotion "$MAX_PROMPTS")
fi

SCORE_ONLY=0
for arg in "$@"; do
  if [[ "$arg" == "--score_only" ]]; then SCORE_ONLY=1; fi
done

VEC_ARGS=()
if [[ "$SCORE_ONLY" -eq 0 ]]; then
  VEC_ARGS=(--vector_dir "$VEC")
fi

python eval_emotion_steering.py \
  --model_name_or_path "$MODEL" \
  --emotion_data_dir data_generation/emotion_data_eval \
  "${VEC_ARGS[@]}" \
  --output_dir "$OUT" \
  --layers $LAYERS \
  --coefficients $COEFFS \
  --emotions $EMOTIONS \
  --max_tokens "${MAX_TOKENS:-200}" \
  --temperature "${TEMPERATURE:-0.7}" \
  --top_p "${TOP_P:-0.95}" \
  --batch_size "${BATCH_SIZE:-16}" \
  --classifier_labels "$CLASSIFIER_LABELS" \
  --classifier_profile "$CLASSIFIER_PROFILE" \
  --seed "${SEED:-42}" \
  --export_latex \
  --neutral_eval \
  "${EXTRA[@]}" \
  "$@"

echo ""
echo "Outputs: $OUT/{generations,scores,summary,best_layers}.csv"
echo "Checkpoints: $OUT/checkpoints/"
echo "LaTeX: $OUT/latex/  (include docs/experiments_emotion_steering.tex)"
