#!/usr/bin/env bash
# Steering eval score plots: S(e,l,alpha) vs layer + heatmaps per emotion.
#
# Usage:
#   ./scripts/plot_steering_scores.sh
#   SPLIT=neutral ./scripts/plot_steering_scores.sh

set -euo pipefail
cd "$(dirname "$0")/.."

SUMMARY="${SUMMARY:-results/qwen-3b-instruct/emotion_steering_classifier/summary.csv}"
FIGURES="${FIGURES:-figures}"
SPLIT="${SPLIT:-emotion_eval}"

python -m analysis.plot_steering_scores \
  --summary "$SUMMARY" \
  --figures-dir "$FIGURES" \
  --split "$SPLIT" \
  "$@"

echo ""
echo "Main figures:"
echo "  $FIGURES/steering_score_vs_layer.png"
echo "  $FIGURES/steering_gain_vs_layer.png"
echo "  $FIGURES/steering_score_heatmap.png"
echo "  $FIGURES/steering_gain_heatmap.png"
echo "Per-emotion: $FIGURES/steering/by_emotion/"
