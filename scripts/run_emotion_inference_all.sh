#!/usr/bin/env bash
# Local inference for all emotions (pos + neg), no API judge.
#
# Usage:
#   conda activate spa-env
#   source configs/.env
#   INFER_BACKEND=vllm ./scripts/run_emotion_inference_all.sh
#
# Requires spa-env (torch 2.x + CUDA). configs/.env must use CUDA_VISIBLE_DEVICES=0
# on a single-GPU machine (index 1 hides all GPUs → CPU fallback → very slow).

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

# Single V100 on this host is index 0; .env must not set 1.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if ! python -c "import torch; assert torch.cuda.is_available(), 'no cuda'" 2>/dev/null; then
  echo "PyTorch cannot see a GPU. Run: conda activate spa-env"
  echo "Then: python -c \"import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))\""
  exit 1
fi

VERSION="${VERSION:-extract}"

if [[ ! -d datasets/emotion ]] || [[ -z "$(ls -A datasets/emotion/*.json 2>/dev/null || true)" ]]; then
  echo "No datasets/emotion/*.json found."
  echo "Copy your emotion_*_prompts.json files into datasets/emotion/ first."
else
  if [[ ! -f "data_generation/emotion_data_${VERSION}/anger.json" ]]; then
    echo "Splitting emotion packs into emotion_data_extract / emotion_data_eval ..."
    python data_generation/split_trait_data.py --kind emotion --validate
  fi
fi

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
INFER_BACKEND="${INFER_BACKEND:-hf}"
MODEL_BASENAME="$(basename "$MODEL")"
OUT_DIR="${OUT_DIR:-eval_emotion/${MODEL_BASENAME}}"

python -m emotion.run_inference \
  --model "$MODEL" \
  --version "$VERSION" \
  --output_dir "$OUT_DIR" \
  --infer_backend "$INFER_BACKEND" \
  --dtype "${DTYPE:-float16}" \
  --max_tokens "${MAX_TOKENS:-256}" \
  --temperature 0 \
  "$@"

echo ""
echo "Optional: build paired judge JSON (separate step, needs both pos+neg CSVs):"
echo "  python -m emotion.paired_judge --output_dir $OUT_DIR --version $VERSION"
