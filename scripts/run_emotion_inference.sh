#!/usr/bin/env bash
# Generate emotion pos/neg CSVs with a local or HF causal LM (no judge).
#
# Usage:
#   source configs/.env   # HF_TOKEN, optional MODEL / CUDA_VISIBLE_DEVICES
#   ./scripts/run_emotion_inference.sh
#
# Or:
#   MODEL=unsloth/Llama-3.2-1B-Instruct VERSION=extract ./scripts/run_emotion_inference.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "PyTorch cannot see a GPU. Run: conda activate spa-env"
  exit 1
fi

VERSION="${VERSION:-extract}"
MODEL="${MODEL:-unsloth/Llama-3.2-1B-Instruct}"
INFER_BACKEND="${INFER_BACKEND:-hf}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL")}"
OUT_DIR="${OUT_DIR:-eval_emotion/${MODEL_TAG}}"

if [[ ! -f "data_generation/emotion_data_${VERSION}/anger.json" ]]; then
  if [[ -d datasets/emotion ]] && compgen -G "datasets/emotion/*.json" > /dev/null; then
    echo "Splitting emotion packs → emotion_data_extract / emotion_data_eval ..."
    python data_generation/split_trait_data.py --kind emotion --validate
  else
    echo "Missing emotion packs. Add datasets/emotion/emotion_*_prompts.json then split."
    exit 1
  fi
fi

python -m emotion.run_inference \
  --model "$MODEL" \
  --version "$VERSION" \
  --output_dir "$OUT_DIR" \
  --infer_backend "$INFER_BACKEND" \
  --dtype "${DTYPE:-float16}" \
  --temperature 0 \
  "$@"

echo ""
echo "Next: pairwise judge (OpenRouter)"
echo "  export OPENAI_API_KEY=\${OPENROUTER_API_KEY}"
echo "  python -m emotion.run_pairwise_judge --data-dir $OUT_DIR --model meta-llama/llama-3.3-70b-instruct --out results/${MODEL_TAG}/judge_scores.csv"
