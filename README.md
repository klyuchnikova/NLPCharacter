# NLPCharacter — emotion & trait activation steering (Qwen2.5-3B)

Course project: extract contrastive steering vectors for **seven ISEAR emotions** and **Big Five trait poles**, evaluate steering with an external emotion classifier (no LLM judge at eval time).

Model: [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

## Setup

```bash
conda activate dl_inference   # or: bash create_dl_inference_env.sh
cp configs/.env.example configs/.env   # set MODEL, CUDA_VISIBLE_DEVICES, API keys if needed
```

Large artifacts (`emotion_vectors/`, `persona_vectors/`) are gitignored — regenerate locally (step 2).

## Pipeline

### 1. Inference + vectors + collision matrix

```bash
source configs/.env
./scripts/run_qwen_vectors_pipeline.sh
```

Writes CSVs to `eval_emotion/` and `eval_trait/`, vectors to `emotion_vectors/` and `persona_vectors/`, collision CSV to `results/`.

### 2. Pairwise judge on extraction pairs (optional filter / analysis)

Offline batch export → external judge → import:

```bash
JUDGE_MODE=offline ./scripts/run_eval_pipeline_offline.sh
python -m eval.import_judge_results \
  --batch-dir results/qwen-3b-instruct/judge_batches \
  --results results/qwen-3b-instruct/deepseek_prompts_markup_extract.json
```

### 3. Classifier-based emotion steering eval

```bash
MAX_PROMPTS=10 ./scripts/run_emotion_steering_eval.sh
# resume after interrupt: re-run same command (--resume is default)
```

Outputs: `generations.csv`, `scores.csv`, `summary.csv`, `best_layers.csv`, checkpoints, LaTeX fragments.

### 4. Report figures & LaTeX tables

```bash
./scripts/plot_report.sh
```

Produces judge score distributions and emotion×trait cosine heatmaps in `figures/`, tables in `docs/latex/`. Include `docs/experiments_emotion_steering.tex` in your paper.

## Baselines

- **NPTI/** — GPT-4 Big Five scoring baseline (`gpt4_score.py`, `test.py` for vector steering smoke test)
- **Unsteered** ($\alpha=0$) and **negative steering** in `eval_emotion_steering.py`

## Layout

| Path | Purpose |
|------|---------|
| `emotion/`, `trait/` | Inference, vector extraction, pairwise judge |
| `eval/` | Judge batches, steering eval helpers, LaTeX export |
| `analysis/` | Collision matrix + report plots |
| `data_generation/` | Emotion/trait prompt packs (extract + eval splits) |
| `activation_steer.py` | HF activation hook |
| `eval_emotion_steering.py` | Main steering + GoEmotions classifier eval |
| `NPTI/` | External baseline |

## License

MIT — see [LICENSE](LICENSE).
