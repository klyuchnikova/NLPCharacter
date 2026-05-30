# NLPCharacter

Activation steering for **7 ISEAR emotions** (+ Big Five trait vectors for comparison) on **Qwen2.5-3B-Instruct**.

Paper / write-up: `docs/experiments_emotion_steering.tex`

## Setup (once)

```bash
conda activate dl_inference          # or: bash create_dl_inference_env.sh
source configs/.env                    # MODEL, MODEL_TAG, CUDA_VISIBLE_DEVICES
```

`emotion_vectors/` and `persona_vectors/` are gitignored — you generate them locally (step 1).

---

## Pipeline (in order)

### 1 · Generate responses → extract vectors → collision matrix

```bash
source configs/.env
./scripts/run_qwen_vectors_pipeline.sh
```

| Output | Path |
|--------|------|
| Emotion inference CSVs | `eval_emotion/qwen-3b-instruct/{emotion}_{pos,neg}.csv` |
| Trait inference CSVs | `eval_trait/Qwen2.5-3B-Instruct/{trait}_{pos,neg}.csv` |
| Emotion vectors | `emotion_vectors/Qwen2.5-3B-Instruct/{emotion}_response_avg_diff.pt` |
| Trait vectors | `persona_vectors/Qwen2.5-3B-Instruct/{trait}_response_avg_diff.pt` |
| Emotion×trait cosine table | `results/Qwen2.5-3B-Instruct_emotion_trait_collision.csv` |

Subset example: `EMOTIONS="anger joy" TRAITS="outgoing" ./scripts/run_qwen_vectors_pipeline.sh`

---

### 2 · Pairwise judge on extraction pairs (optional, for analysis / filtering)

Export batches → run external judge (DeepSeek etc.) → import:

```bash
JUDGE_MODE=offline ./scripts/run_eval_pipeline_offline.sh

python -m eval.import_judge_results \
  --batch-dir results/qwen-3b-instruct/judge_batches \
  --results results/qwen-3b-instruct/deepseek_prompts_markup_extract.json
```

| Output | Path |
|--------|------|
| Judge batches (export) | `results/qwen-3b-instruct/judge_batches/` |
| Imported judge JSON | `results/qwen-3b-instruct/deepseek_prompts_markup_extract.json` |

Extract vectors with judge filter (optional):

```bash
python -m emotion.extract_vectors \
  --data-dir eval_emotion/qwen-3b-instruct \
  --save-dir emotion_vectors/Qwen2.5-3B-Instruct \
  --judge-scores results/qwen-3b-instruct/deepseek_prompts_markup_extract.json \
  --threshold 60 --emotion all
```

---

### 3 · Emotion steering eval (classifier, no LLM judge)

```bash
MAX_PROMPTS=10 ./scripts/run_emotion_steering_eval.sh
```

Fast run: 10 eval prompts/emotion + 10 neutral prompts. Re-run the same command to **resume** from checkpoints.

| Output | Path |
|--------|------|
| All generations | `results/qwen-3b-instruct/emotion_steering_classifier/generations.csv` |
| Classifier scores | `.../scores.csv` |
| Layer×coeff summary | `.../summary.csv` |
| Best configs | `.../best_layers.csv` |
| Resume checkpoints | `.../checkpoints/{emotion}__L{layer}__c{coeff}.csv` |
| LaTeX table fragments | `.../latex/` (if `--export_latex`) |

**Rescore only** (no GPU generation, no vectors needed):

```bash
OUT=results/qwen-3b-instruct/emotion_steering_classifier_isear \
  CLASSIFIER_PROFILE=isear7_ft \
  ./scripts/run_emotion_steering_eval.sh --score_only
```

Classifier profiles (`emotion/classifier_profiles.py`):

| Profile | Model | Notes |
|---------|-------|-------|
| `isear7_ft` | `alex-shvets/roberta-large-emopillars-contextless-isear` | **Default.** ISEAR-finetuned |
| `goemotions_isear7` | `SamLowe/roberta-base-go_emotions` | 28 labels → 7 ISEAR (renormalized) |
| `goemotions_native` | SamLowe | Raw mapped scores, no 7-way renorm |

Compare classifiers on the same generations:

```bash
./scripts/compare_classifiers.sh
# → figures/classifier_compare/
```

Direct CLI (full control):

```bash
python eval_emotion_steering.py \
  --vector_dir emotion_vectors/Qwen2.5-3B-Instruct \
  --output_dir results/qwen-3b-instruct/emotion_steering_classifier \
  --max_prompts_per_emotion 10 \
  --neutral_eval \
  --classifier_profile isear7_ft \
  --export_latex --resume
```

---

### 4 · Figures for the report

```bash
./scripts/plot_report.sh              # judge distributions + emotion×trait heatmaps
./scripts/plot_steering_scores.sh     # S(e,l,α) vs layer + gain heatmaps
./scripts/compare_classifiers.sh      # classifier comparison bar chart
```

| Figure | Path |
|--------|------|
| Judge score violins | `figures/judge_scores_{emotion,trait}.png` |
| Emotion×trait cosine | `figures/emotion_trait_collision.png` |
| Steering score vs layer | `figures/steering_score_vs_layer.png` |
| Steering gain vs layer | `figures/steering_gain_vs_layer.png` |
| Layer×α heatmaps | `figures/steering_{score,gain}_heatmap.png` |
| Per-emotion heatmaps | `figures/steering/by_emotion/` |
| Classifier comparison | `figures/classifier_compare/peak_gain_by_classifier.png` |
| ISEAR gain heatmap | `figures/classifier_compare/isear7_ft/gain_heatmap.png` |

LaTeX tables (manual copy or `\input`): `docs/latex/`

---

## Key scripts

| Script | What it does |
|--------|----------------|
| `scripts/run_qwen_vectors_pipeline.sh` | End-to-end inference + vectors + collision |
| `scripts/run_emotion_steering_eval.sh` | Steering eval wrapper |
| `scripts/plot_report.sh` | Judge + collision figures |
| `scripts/plot_steering_scores.sh` | Steering score/gain plots |
| `scripts/compare_classifiers.sh` | Rescore + compare classifier profiles |

## Key code

| File | Role |
|------|------|
| `eval_emotion_steering.py` | Main steering eval + classifier scoring |
| `activation_steer.py` | HF activation hook |
| `emotion/extract_vectors.py` | Emotion vector extraction |
| `trait/extract_vectors.py` | Trait vector extraction |
| `emotion/scorer.py` | Classifier batch scoring |
| `analysis/compare_classifiers.py` | Multi-classifier comparison |
| `analysis/plot_steering_scores.py` | Steering plots from `summary.csv` |

## Data

| Path | Contents |
|------|----------|
| `data_generation/emotion_data_{extract,eval}/` | 7 emotions, JSON prompt packs |
| `data_generation/trait_data_{extract,eval}/` | Big Five trait packs |
| `datasets/emotion/` | Original emotion prompt JSONs |
| `datasets/isear.csv` | ISEAR source |

## Baseline

**NPTI/** — GPT-4 Big Five trait scoring (`NPTI/gpt4_score.py`).

## License

MIT — see [LICENSE](LICENSE).
