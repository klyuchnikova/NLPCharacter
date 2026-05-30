#!/usr/bin/env bash
# Offline judge workflow (no OpenRouter API calls).
#
# Phase A — export judge prompts, run steering locally (GPU), export steering judges:
#   ./scripts/run_eval_pipeline_offline.sh export
#
# Phase B — after you run an external LLM and save completed.json:
#   ./scripts/run_eval_pipeline_offline.sh import
#
# Phase C — continue pipeline (re-extract if needed, encoder dumb test on emotions):
#   REEXTRACT=1 ./scripts/run_eval_pipeline_offline.sh continue

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f configs/.env ]]; then
  # shellcheck disable=SC1091
  source configs/.env
fi

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL")}"
MAX_EXAMPLES="${MAX_EXAMPLES:-100}"
LAYER="${LAYER:-14}"
EMOTION_COEFFS="${EMOTION_COEFFS:-0,2,4}"
TRAIT_COEFFS="${TRAIT_COEFFS:-0,1,2}"

EMOTION_DIR="${EMOTION_DIR:-eval_emotion/${MODEL_TAG}}"
TRAIT_DIR="${TRAIT_DIR:-eval_trait/${MODEL_TAG}}"
EMOTION_VEC="${EMOTION_VEC:-emotion_vectors/${MODEL_TAG}}"
TRAIT_VEC="${TRAIT_VEC:-persona_vectors/${MODEL_TAG}}"
RESULTS="${RESULTS:-results/${MODEL_TAG}}"
BATCH_DIR="${BATCH_DIR:-${RESULTS}/judge_batches}"
COMPLETED="${COMPLETED:-${BATCH_DIR}/completed.json}"

cmd="${1:-export}"

case "$cmd" in
  export)
    mkdir -p "$BATCH_DIR"
    echo "=== Export extraction judge batches (pairwise pos vs neg) ==="
    python -m eval.export_judge_batch \
      --model-tag "$MODEL_TAG" \
      --emotion-dir "$EMOTION_DIR" \
      --trait-dir "$TRAIT_DIR" \
      --out-dir "$BATCH_DIR" \
      --stage extraction \
      --limit "$MAX_EXAMPLES" \
      --also-jsonl \
      --combined

    echo ""
    echo "Run your external LLM on each item (system_prompt + eval_prompt)."
    echo "Save scores to: $COMPLETED"
    echo 'Format: [{"id":"...", "score":72, "raw_response":"72"}, ...]'
    echo ""
    echo "Then: ./scripts/run_eval_pipeline_offline.sh import"
    ;;

  export-steering)
    mkdir -p "$BATCH_DIR"
    echo "=== GPU steering (no judge API) ==="
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    python -m eval.steer_eval --kind emotion \
      --targets anger,fear,joy,sadness,guilt,shame,disgust \
      --emotion-vector-dir "$EMOTION_VEC" --layers "$LAYER" --coeffs "$EMOTION_COEFFS" \
      --max-examples "$MAX_EXAMPLES" --out "$RESULTS/steer_emotion.csv"
    python -m eval.steer_eval --kind trait \
      --targets inventive,dependable,outgoing,compassionate,nervous \
      --trait-vector-dir "$TRAIT_VEC" --layers "$LAYER" --coeffs "$TRAIT_COEFFS" \
      --max-examples "$MAX_EXAMPLES" --out "$RESULTS/steer_trait.csv"
    python -m eval.steer_eval --kind combo \
      --targets "anger+outgoing,joy+nervous" \
      --emotion-vector-dir "$EMOTION_VEC" --trait-vector-dir "$TRAIT_VEC" \
      --layers "$LAYER" --coeffs "0,1" --max-examples "$MAX_EXAMPLES" --out "$RESULTS/steer_combo.csv"

    echo "=== Export steering judge batches ==="
    python -m eval.export_judge_batch \
      --model-tag "$MODEL_TAG" \
      --out-dir "$BATCH_DIR" \
      --stage steering \
      --steer-emotion "$RESULTS/steer_emotion.csv" \
      --steer-trait "$RESULTS/steer_trait.csv" \
      --steer-combo "$RESULTS/steer_combo.csv" \
      --also-jsonl
    echo "Save steering judge scores to $COMPLETED (append or separate file) and import."
    ;;

  import)
    if [[ ! -f "$COMPLETED" ]]; then
      echo "Missing $COMPLETED"
      echo "Create it from batch JSONs — see ${BATCH_DIR}/completed.template.json"
      exit 1
    fi
    python -m eval.import_judge_results \
      --batch-dir "$BATCH_DIR" \
      --results "$COMPLETED" \
      --out-dir "$RESULTS" \
      --merge-completed
    echo "Imported → $RESULTS/judge_*.csv"
    ;;

  continue)
    echo "=== Emotion dumb test (GoEmotions encoder, no API) ==="
    for f in steer_emotion steer_trait steer_combo; do
      if [[ -f "$RESULTS/${f}.csv" ]]; then
        python -m eval.score_steered --csv "$RESULTS/${f}.csv" --mode dumb \
          --out "$RESULTS/scores_${f}_encoder.csv" || true
      fi
    done

    if [[ "${REEXTRACT:-0}" == "1" ]]; then
      echo "=== Re-extract vectors with judge filter ==="
      python -m emotion.extract_vectors --model_name "$MODEL" --data-dir "$EMOTION_DIR" \
        --save-dir "$EMOTION_VEC" --emotion all \
        --judge-scores "$RESULTS/judge_emotion_pairwise.csv" --threshold 60
      python -m trait.extract_vectors --model_name "$MODEL" --data-dir "$TRAIT_DIR" \
        --save-dir "$TRAIT_VEC" --trait bigfive --version extract \
        --judge-scores "$RESULTS/judge_trait_pairwise.csv" --threshold 60
    fi
    echo "Done. Pairwise LLM summaries: $RESULTS/judge_steer_*_summary.csv"
    ;;

  *)
    echo "Usage: $0 {export|export-steering|import|continue}"
    exit 1
    ;;
esac
