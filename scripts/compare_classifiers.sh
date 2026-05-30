#!/usr/bin/env bash
# Rescore existing steering generations with multiple classifier profiles.
#
# Usage:
#   conda activate dl_inference
#   ./scripts/compare_classifiers.sh
#
# Fast (SamLowe only):
#   PROFILES=goemotions_isear7,goemotions_native ./scripts/compare_classifiers.sh
#
# Include ISEAR-finetuned RoBERTa-large (slower, needs ~4GB VRAM):
#   PROFILES=goemotions_isear7,isear7_ft ./scripts/compare_classifiers.sh

set -euo pipefail
cd "$(dirname "$0")/.."

GEN="${GEN:-results/qwen-3b-instruct/emotion_steering_classifier/generations.csv}"
PROFILES="${PROFILES:-goemotions_isear7,goemotions_native,isear7_ft}"
OUT="${OUT:-figures/classifier_compare}"
DEVICE="${CLASSIFIER_DEVICE:-0}"

python -m analysis.compare_classifiers \
  --generations "$GEN" \
  --profiles "$PROFILES" \
  --figures-dir "$OUT" \
  --device "$DEVICE" \
  "$@"

echo ""
echo "See: $OUT/peak_gain_by_classifier.png and $OUT/*/gain_heatmap.png"
