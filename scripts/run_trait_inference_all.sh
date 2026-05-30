#!/usr/bin/env bash
# Local inference for all Big Five traits (pos + neg), no API judge.
#
# Usage:
#   conda activate spa-env
#   source configs/.env
#   MODEL=Qwen/Qwen2.5-3B-Instruct INFER_BACKEND=vllm ./scripts/run_trait_inference_all.sh
#
# vLLM 0.6.x on older CUDA works with Qwen2.5; Gemma-3 needs newer vLLM.
# VERSION=eval runs trait_data_eval (held-out questions).

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if ! python -c "import torch; assert torch.cuda.is_available(), 'no cuda'" 2>/dev/null; then
  echo "PyTorch cannot see a GPU. Run: conda activate spa-env"
  exit 1
fi

VERSION="${VERSION:-extract}"

if [[ ! -f "data_generation/trait_data_${VERSION}/outgoing.json" ]]; then
  echo "Splitting trait packs into trait_data_eval / trait_data_extract ..."
  python data_generation/split_trait_data.py --kind trait --validate
fi

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
INFER_BACKEND="${INFER_BACKEND:-vllm}"
MODEL_BASENAME="$(basename "$MODEL")"
OUT_DIR="${OUT_DIR:-eval_trait/${MODEL_BASENAME}}"

# Default: Big Five poles (same as scripts/generate_vec.sh). TRAITS=all for every pack.
if [[ -z "${TRAITS:-}" ]]; then
  TRAITS="inventive dependable outgoing compassionate nervous"
fi

EXTRA=()
if [[ "$TRAITS" != "all" ]]; then
  # shellcheck disable=SC2206
  TRAIT_ARR=($TRAITS)
  EXTRA=(--traits "${TRAIT_ARR[@]}")
fi

python -m trait.run_inference \
  --model "$MODEL" \
  --version "$VERSION" \
  --output_dir "$OUT_DIR" \
  --infer_backend "$INFER_BACKEND" \
  --dtype "${DTYPE:-float16}" \
  --max_tokens "${MAX_TOKENS:-256}" \
  --temperature 0 \
  "${EXTRA[@]}" \
  "$@"

echo ""
echo "Next: extract trait vectors (no judge, all pairs):"
echo "  python -m trait.extract_vectors --model_name $MODEL --data-dir $OUT_DIR --save-dir persona_vectors/${MODEL_BASENAME}"
