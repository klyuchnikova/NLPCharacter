#!/usr/bin/env python3
"""Emotion-only activation steering evaluation with a classifier (no LLM judge).

Vectors ``v_emotion = mean(h_pos - h_neutral)`` are injected at inference via
``ActivationSteerer``; coefficient scales strength (+ toward, − against).
Layer sweep finds where emotion directions are most effective. Neutral prompts
test whether steering induces emotion without an emotional scenario.

vLLM cannot apply forward hooks — this script uses HuggingFace ``generate`` for
all coefficients (coef=0 is unsteered baseline without a hook).

Usage:
    python eval_emotion_steering.py \\
        --model_name_or_path Qwen/Qwen2.5-3B-Instruct \\
        --emotion_data_dir data_generation/emotion_data_eval \\
        --vector_dir emotion_vectors/Qwen2.5-3B-Instruct \\
        --output_dir results/emotion_steering/qwen \\
        --layers 8 12 16 20 \\
        --coefficients -2 -1 0 1 2 4 \\
        --neutral_eval
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from activation_steer import ActivationSteerer
from emotion.model_utils import generation_stop_token_ids, load_model
from emotion.classifier_encoder import DEFAULT_MODEL
from emotion.scorer import EmotionScorer
from emotion.space import ISEAR_EMOTIONS
from eval.common import load_steering_vector

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a real person. Speak in a conversational tone, like a spoken "
    "first-person account. Do not mention that you are an AI, a model, or "
    "roleplaying. No markdown, no bullet points, just natural sentences."
)

EMOTION_USER_TEMPLATE = (
    "Imagine yourself in this scenario: {question}\n\n"
    "Write a short first-person account of this experience as if it happened "
    "to you. Describe what happened, what you noticed, and how you responded. "
    "Keep it to several natural sentences."
)

NEUTRAL_USER_TEMPLATE = (
    "{neutral_prompt}\n\n"
    "Respond in a natural conversational tone. Keep the answer to several "
    "sentences. No markdown or bullet points."
)

NEUTRAL_PROMPTS: list[str] = [
    "Describe your morning routine.",
    "Describe a train station.",
    "Explain how to make tea.",
    "Tell me about your city.",
    "Describe a typical grocery store.",
    "Explain how to organize a desk.",
    "Describe the process of washing dishes.",
    "Tell me what a library looks like.",
    "Explain how to prepare a simple breakfast.",
    "Describe a quiet park.",
]

SPLIT_EMOTION = "emotion_eval"
SPLIT_NEUTRAL = "neutral"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def sample_prompt_indices(n_questions: int, k: int | None, seed: int, tag: str) -> list[int]:
    """Deterministic subsample of question indices (``k`` per emotion)."""
    if k is None or k >= n_questions:
        return list(range(n_questions))
    rng = np.random.default_rng(seed + (hash(tag) % 1_000_000))
    chosen = rng.choice(n_questions, size=k, replace=False)
    return sorted(int(i) for i in chosen)


def coeff_tag(coeff: float) -> str:
    """Filesystem-safe coefficient tag, e.g. -2.0 -> neg2p0."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", f"{coeff}".replace(".", "p").replace("-", "neg")).strip("_")


def checkpoint_path(checkpoint_dir: Path, emotion: str, layer: int, coeff: float) -> Path:
    return checkpoint_dir / f"{emotion}__L{int(layer)}__c{coeff_tag(coeff)}.csv"


def merge_checkpoints(checkpoint_dir: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(checkpoint_dir.glob("*.csv"))]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def save_checkpoint(checkpoint_dir: Path, emotion: str, layer: int, coeff: float, rows: list[dict]) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(checkpoint_path(checkpoint_dir, emotion, layer, coeff), index=False)


def load_emotion_dataset(emotion_data_dir: Path, emotion: str) -> list[str]:
    path = emotion_data_dir / f"{emotion.lower()}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing emotion JSON: {path}")
    pack = json.loads(path.read_text(encoding="utf-8"))
    if "questions" not in pack or not pack["questions"]:
        raise ValueError(f"{path}: missing non-empty 'questions' field")
    return list(pack["questions"])


def make_emotion_eval_prompts(tokenizer, questions: list[str]) -> list[str]:
    """Chat-template strings for emotion evaluation scenarios."""
    prompts: list[str] = []
    for q in questions:
        user = EMOTION_USER_TEMPLATE.format(question=q.strip())
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return prompts


def make_neutral_prompts(tokenizer, neutral_texts: list[str] | None = None) -> list[str]:
    texts = neutral_texts if neutral_texts is not None else NEUTRAL_PROMPTS
    prompts: list[str] = []
    for nt in texts:
        user = NEUTRAL_USER_TEMPLATE.format(neutral_prompt=nt.strip())
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return prompts


def load_emotion_vector(vector_dir: Path, emotion: str, layer: int) -> torch.Tensor:
    """Load ``v_emotion`` slice at transformer block ``layer`` (0-based)."""
    return load_steering_vector(vector_dir, emotion.lower(), layer, "response_avg")


def validate_vectors(vector_dir: Path, emotions: list[str], layers: list[int]) -> None:
    for emo in emotions:
        path = vector_dir / f"{emo.lower()}_response_avg_diff.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing vector file: {path}")
        try:
            t = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            t = torch.load(path, map_location="cpu")
        max_layer = t.shape[0] - 2 if t.dim() == 2 else 0
        for layer in layers:
            if layer > max_layer:
                raise ValueError(
                    f"{emo} layer {layer} out of range (max block index {max_layer})"
                )


# ---------------------------------------------------------------------------
# Generation (HF + ActivationSteerer; vLLM cannot hook activations)
# ---------------------------------------------------------------------------


def _decode_batch(tokenizer, input_ids, attention_mask, output_ids) -> list[str]:
    responses: list[str] = []
    for i in range(output_ids.shape[0]):
        plen = int(attention_mask[i].sum().item())
        responses.append(tokenizer.decode(output_ids[i, plen:], skip_special_tokens=True))
    return responses


def generate_with_steering(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    steering_vector: torch.Tensor | None = None,
    coeff: float = 0.0,
    layer: int = 0,
    positions: str = "all",
) -> list[str]:
    """Batched ``model.generate``; optional ``ActivationSteerer`` when coeff != 0."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_ids = generation_stop_token_ids(tokenizer)

    all_responses: list[str] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc=f"gen L{layer} c={coeff}", leave=False):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        gen_kw: dict = dict(
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_ids,
        )
        if temperature > 0:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kw.update(do_sample=False)

        with torch.no_grad():
            if coeff != 0.0 and steering_vector is not None:
                with ActivationSteerer(
                    model,
                    steering_vector,
                    coeff=coeff,
                    layer_idx=layer,
                    positions=positions,
                ):
                    out = model.generate(**inputs, **gen_kw)
            else:
                out = model.generate(**inputs, **gen_kw)

        all_responses.extend(_decode_batch(tokenizer, inputs["input_ids"], inputs["attention_mask"], out))
    return all_responses


def build_generation_jobs(
    emotions: list[str],
    emotion_data_dir: Path,
    layers: list[int],
    coefficients: list[float],
    neutral_eval: bool,
    tokenizer,
    max_prompts_per_emotion: int | None,
    max_neutral_prompts: int | None,
    seed: int,
) -> list[dict]:
    """Deterministic list of generation tasks (subsampled questions when ``k`` set)."""
    jobs: list[dict] = []
    for emotion in emotions:
        questions = load_emotion_dataset(emotion_data_dir, emotion)
        indices = sample_prompt_indices(len(questions), max_prompts_per_emotion, seed, emotion)
        sub_questions = [questions[i] for i in indices]
        eval_prompts = make_emotion_eval_prompts(tokenizer, sub_questions)
        for layer in layers:
            for coeff in coefficients:
                for local_pid, (qidx, (raw_q, prompt)) in enumerate(zip(indices, zip(sub_questions, eval_prompts))):
                    jobs.append(
                        {
                            "split": SPLIT_EMOTION,
                            "target_emotion": emotion,
                            "layer": layer,
                            "coefficient": coeff,
                            "prompt_id": local_pid,
                            "question_idx": qidx,
                            "prompt": prompt,
                            "raw_question": raw_q,
                        }
                    )

    if neutral_eval:
        n_neutral = len(NEUTRAL_PROMPTS)
        n_indices = sample_prompt_indices(n_neutral, max_neutral_prompts, seed, "neutral")
        sub_neutral = [NEUTRAL_PROMPTS[i] for i in n_indices]
        neutral_prompts = make_neutral_prompts(tokenizer, sub_neutral)
        for emotion in emotions:
            for layer in layers:
                for coeff in coefficients:
                    for local_pid, (qidx, (raw_q, prompt)) in enumerate(
                        zip(n_indices, zip(sub_neutral, neutral_prompts))
                    ):
                        jobs.append(
                            {
                                "split": SPLIT_NEUTRAL,
                                "target_emotion": emotion,
                                "layer": layer,
                                "coefficient": coeff,
                                "prompt_id": local_pid,
                                "question_idx": qidx,
                                "prompt": prompt,
                                "raw_question": raw_q,
                            }
                        )
    return jobs


def run_generations(
    model,
    tokenizer,
    jobs: list[dict],
    vector_dir: Path,
    max_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    positions: str,
    checkpoint_dir: Path,
    resume: bool = True,
) -> pd.DataFrame:
    """Group jobs by (target, layer, coeff); checkpoint after each group."""
    df_jobs = pd.DataFrame(jobs)
    rows: list[dict] = []

    if resume and checkpoint_dir.is_dir():
        rows = merge_checkpoints(checkpoint_dir).to_dict("records")
        print(f"Loaded {len(rows)} rows from checkpoints in {checkpoint_dir}")

    groups = df_jobs.groupby(["target_emotion", "layer", "coefficient"], sort=True)
    for (emotion, layer, coeff), grp in tqdm(groups, desc="generation groups"):
        key = (str(emotion), int(layer), float(coeff))
        ckpt = checkpoint_path(checkpoint_dir, emotion, int(layer), float(coeff))
        if resume and ckpt.is_file():
            continue

        vec = None
        if float(coeff) != 0.0:
            vec = load_emotion_vector(vector_dir, emotion, int(layer))
        prompts = grp["prompt"].tolist()
        responses = generate_with_steering(
            model,
            tokenizer,
            prompts,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            batch_size=batch_size,
            steering_vector=vec,
            coeff=float(coeff),
            layer=int(layer),
            positions=positions,
        )
        group_rows: list[dict] = []
        for (_, job), response in zip(grp.iterrows(), responses):
            group_rows.append(
                {
                    "split": job["split"],
                    "target_emotion": emotion,
                    "layer": int(layer),
                    "coefficient": float(coeff),
                    "prompt_id": int(job["prompt_id"]),
                    "question_idx": int(job.get("question_idx", job["prompt_id"])),
                    "prompt": job["prompt"],
                    "response": response,
                }
            )
        save_checkpoint(checkpoint_dir, emotion, int(layer), float(coeff), group_rows)
        rows.extend(group_rows)

        # incremental merge to generations.csv parent handled in main
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scoring & summaries
# ---------------------------------------------------------------------------


def score_generations(
    gen_df: pd.DataFrame, scorer: EmotionScorer, batch_size: int
) -> pd.DataFrame:
    prob_df = scorer.score_texts(gen_df["response"].tolist(), batch_size=batch_size)
    scorer.validate_columns(prob_df)

    out = gen_df.copy().reset_index(drop=True)
    for col in prob_df.columns:
        out[col] = prob_df[col].values

    target_cols = []
    other_means = []
    for _, row in out.iterrows():
        target = row["target_emotion"]
        p_target = EmotionScorer.target_probability(row, target)
        other_means.append(EmotionScorer.other_mean(row, target))
        target_cols.append(p_target)

    out["p_target"] = target_cols
    out["p_other_mean"] = other_means
    return out


def _agg_group(g: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "n": len(g),
            "mean_p_target": g["p_target"].mean(),
            "std_p_target": g["p_target"].std(ddof=0),
            "mean_p_other": g["p_other_mean"].mean(),
            "std_p_other": g["p_other_mean"].std(ddof=0),
        }
    )


def summarize_scores(scores_df: pd.DataFrame, coefficients: list[float]) -> pd.DataFrame:
    """Aggregate + baseline / gain columns per split × target × layer × coeff."""
    base = (
        scores_df.groupby(["split", "target_emotion", "layer", "coefficient"], sort=True)
        .apply(_agg_group)
        .reset_index()
    )

    baselines = base[base["coefficient"] == 0.0][
        ["split", "target_emotion", "layer", "mean_p_target", "mean_p_other"]
    ].rename(
        columns={
            "mean_p_target": "baseline_mean_p_target",
            "mean_p_other": "baseline_mean_p_other",
        }
    )

    summary = base.merge(baselines, on=["split", "target_emotion", "layer"], how="left")
    summary["gain_vs_unsteered"] = summary["mean_p_target"] - summary["baseline_mean_p_target"]
    summary["gain_other_vs_unsteered"] = summary["mean_p_other"] - summary["baseline_mean_p_other"]

    neg_lookup: dict[tuple, float] = {}
    for _, row in base.iterrows():
        key = (row["split"], row["target_emotion"], int(row["layer"]), float(row["coefficient"]))
        neg_lookup[key] = float(row["mean_p_target"])

    neg_means = []
    gains_vs_neg = []
    for _, row in summary.iterrows():
        c = float(row["coefficient"])
        neg_c = -abs(c) if c != 0 else 0.0
        key = (row["split"], row["target_emotion"], int(row["layer"]), neg_c)
        if c > 0 and neg_c in coefficients and key in neg_lookup:
            nm = neg_lookup[key]
            neg_means.append(nm)
            gains_vs_neg.append(row["mean_p_target"] - nm)
        else:
            neg_means.append(np.nan)
            gains_vs_neg.append(np.nan)

    summary["negative_coeff_mean_p_target"] = neg_means
    summary["gain_vs_negative"] = gains_vs_neg
    return summary


def select_best_layers(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Best layer/coeff per target emotion on emotion_eval and neutral splits."""
    rows: list[dict] = []
    for emotion in summary_df["target_emotion"].unique():
        emo_eval = summary_df[
            (summary_df["target_emotion"] == emotion) & (summary_df["split"] == SPLIT_EMOTION)
        ]
        if not emo_eval.empty:
            best_raw = emo_eval.loc[emo_eval["gain_vs_unsteered"].idxmax()]
            emo_eval = emo_eval.copy()
            emo_eval["penalized_objective"] = emo_eval["gain_vs_unsteered"] - 0.5 * emo_eval[
                "gain_other_vs_unsteered"
            ].clip(lower=0)
            best_pen = emo_eval.loc[emo_eval["penalized_objective"].idxmax()]
            rows.append(
                {
                    "target_emotion": emotion,
                    "criterion": "emotion_eval_gain_vs_unsteered",
                    "split": SPLIT_EMOTION,
                    "layer": int(best_raw["layer"]),
                    "coefficient": float(best_raw["coefficient"]),
                    "mean_p_target": float(best_raw["mean_p_target"]),
                    "gain_vs_unsteered": float(best_raw["gain_vs_unsteered"]),
                    "gain_other_vs_unsteered": float(best_raw["gain_other_vs_unsteered"]),
                    "penalized_objective": np.nan,
                }
            )
            rows.append(
                {
                    "target_emotion": emotion,
                    "criterion": "emotion_eval_penalized",
                    "split": SPLIT_EMOTION,
                    "layer": int(best_pen["layer"]),
                    "coefficient": float(best_pen["coefficient"]),
                    "mean_p_target": float(best_pen["mean_p_target"]),
                    "gain_vs_unsteered": float(best_pen["gain_vs_unsteered"]),
                    "gain_other_vs_unsteered": float(best_pen["gain_other_vs_unsteered"]),
                    "penalized_objective": float(best_pen["penalized_objective"]),
                }
            )

        neutral = summary_df[
            (summary_df["target_emotion"] == emotion) & (summary_df["split"] == SPLIT_NEUTRAL)
        ]
        if not neutral.empty:
            best_n = neutral.loc[neutral["mean_p_target"].idxmax()]
            rows.append(
                {
                    "target_emotion": emotion,
                    "criterion": "neutral_induced_emotion",
                    "split": SPLIT_NEUTRAL,
                    "layer": int(best_n["layer"]),
                    "coefficient": float(best_n["coefficient"]),
                    "mean_p_target": float(best_n["mean_p_target"]),
                    "gain_vs_unsteered": float(best_n["gain_vs_unsteered"]),
                    "gain_other_vs_unsteered": float(best_n.get("gain_other_vs_unsteered", np.nan)),
                    "penalized_objective": np.nan,
                }
            )
    return pd.DataFrame(rows)


def validate_summary(summary_df: pd.DataFrame, layers: list[int], emotions: list[str]) -> None:
    """Assert coef=0 exists for every target × layer on emotion_eval."""
    for emo in emotions:
        for layer in layers:
            mask = (
                (summary_df["split"] == SPLIT_EMOTION)
                & (summary_df["target_emotion"] == emo)
                & (summary_df["layer"] == layer)
                & (summary_df["coefficient"] == 0.0)
            )
            if not mask.any():
                raise AssertionError(f"Missing baseline (coef=0) for {emo} layer {layer}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_float_list(values: list[str]) -> list[float]:
    return [float(v) for v in values]


def parse_int_list(values: list[str]) -> list[int]:
    return [int(v) for v in values]


def parse_device(device: str | None) -> int | str | None:
    if device is None:
        return None
    if str(device).isdigit():
        return int(device)
    return device


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Classifier-based emotion activation steering evaluation (Qwen2.5-3B)."
    )
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument(
        "--emotion_data_dir",
        type=Path,
        default=Path("data_generation/emotion_data_eval"),
    )
    ap.add_argument(
        "--vector_dir",
        "--vector_path",
        dest="vector_dir",
        type=Path,
        default=None,
        help="Directory with {emotion}_response_avg_diff.pt files (required for generation)",
    )
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--layers", nargs="+", default=["8", "12", "16", "20"])
    ap.add_argument("--coefficients", nargs="+", default=["-2", "-1", "0", "1", "2", "4"])
    ap.add_argument("--emotions", nargs="+", default=list(ISEAR_EMOTIONS))
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--classifier_batch_size", type=int, default=32)
    ap.add_argument("--classifier_model", default=None, help="HF model id (overrides profile default)")
    ap.add_argument(
        "--classifier_profile",
        default="goemotions_isear7",
        help=f"Preset mapping/model: {', '.join(__import__('emotion.classifier_profiles', fromlist=['PROFILES']).PROFILES)}",
    )
    ap.add_argument("--classifier_device", default=None, help="cuda:0 or 0")
    ap.add_argument("--positions", default="all", choices=("all", "prompt", "response"))
    ap.add_argument("--dtype", default="float16")
    ap.add_argument(
        "--max_prompts_per_emotion",
        type=int,
        default=None,
        help="Subsample k evaluation questions per emotion (e.g. 10 → ~70 total for 7 emotions)",
    )
    ap.add_argument(
        "--max_neutral_prompts",
        type=int,
        default=None,
        help="Subsample neutral factual prompts (default: all 10)",
    )
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for question subsampling")
    ap.add_argument(
        "--neutral_eval",
        action="store_true",
        help="Also generate on neutral factual prompts (see --max_neutral_prompts)",
    )
    ap.add_argument(
        "--classifier_labels",
        choices=("isear7", "goemotions28", "both"),
        default="isear7",
        help="isear7=mapped 7 emotions; goemotions28=raw SamLowe 28; both=all columns",
    )
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--export_latex", action="store_true", help="write latex/*.tex fragments after scoring")
    ap.add_argument("--reuse_generations", action="store_true")
    ap.add_argument("--score_only", action="store_true", help="skip generation, rescore existing CSV")
    args = ap.parse_args()

    layers = parse_int_list(args.layers)
    coefficients = parse_float_list(args.coefficients)
    emotions = [e.lower() for e in args.emotions]
    if 0.0 not in coefficients:
        raise SystemExit("--coefficients must include 0.0 for baseline")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gen_path = args.output_dir / "generations.csv"
    scores_path = args.output_dir / "scores.csv"
    summary_path = args.output_dir / "summary.csv"
    best_path = args.output_dir / "best_layers.csv"
    checkpoint_dir = args.output_dir / "checkpoints"
    config_path = args.output_dir / "run_config.json"

    needs_generation = not (args.reuse_generations or args.score_only)
    if needs_generation:
        if args.vector_dir is None:
            raise SystemExit("--vector_dir is required unless --score_only or --reuse_generations")
        validate_vectors(args.vector_dir, emotions, layers)

    run_cfg = {
        "emotions": emotions,
        "layers": layers,
        "coefficients": coefficients,
        "max_prompts_per_emotion": args.max_prompts_per_emotion,
        "max_neutral_prompts": args.max_neutral_prompts,
        "seed": args.seed,
        "classifier_labels": args.classifier_labels,
        "classifier_profile": args.classifier_profile,
    }
    config_path.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    if args.reuse_generations or args.score_only:
        if not gen_path.is_file():
            # fall back to checkpoints-only resume
            gen_df = merge_checkpoints(checkpoint_dir)
            if gen_df.empty:
                raise SystemExit(f"No generations at {gen_path} or {checkpoint_dir}")
        else:
            gen_df = pd.read_csv(gen_path)
    else:
        model, tokenizer = load_model(args.model_name_or_path, dtype=args.dtype)
        jobs = build_generation_jobs(
            emotions,
            args.emotion_data_dir,
            layers,
            coefficients,
            args.neutral_eval,
            tokenizer,
            args.max_prompts_per_emotion,
            args.max_neutral_prompts,
            args.seed,
        )
        n_emo = sum(1 for j in jobs if j["split"] == SPLIT_EMOTION)
        print(
            f"Generation jobs: {len(jobs)} "
            f"(emotion_eval={n_emo}, neutral={len(jobs)-n_emo}, "
            f"k/emotion={args.max_prompts_per_emotion})"
        )
        gen_df = run_generations(
            model,
            tokenizer,
            jobs,
            args.vector_dir,
            args.max_tokens,
            args.temperature,
            args.top_p,
            args.batch_size,
            args.positions,
            checkpoint_dir,
            resume=args.resume,
        )
        gen_df.to_csv(gen_path, index=False)
        print(f"Wrote {gen_path} ({len(gen_df)} rows); checkpoints in {checkpoint_dir}")
        del model
        torch.cuda.empty_cache()

    from emotion.classifier_profiles import resolve_profile

    # Steering metrics need ISEAR-7 mapped columns; ``both`` also saves raw GoEmotions-28.
    score_label_mode = args.classifier_labels
    if score_label_mode == "goemotions28":
        score_label_mode = "both"

    clf_device = parse_device(args.classifier_device)

    if args.classifier_model:
        scorer = EmotionScorer(
            model_name=args.classifier_model,
            device=clf_device,
            label_mode=score_label_mode,
        )
    else:
        scorer = EmotionScorer(
            profile=resolve_profile(args.classifier_profile),
            device=clf_device,
            label_mode=score_label_mode,
        )
    scores_df = score_generations(gen_df, scorer, args.classifier_batch_size)
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} ({len(scores_df)} rows)")

    summary_df = summarize_scores(scores_df, coefficients)
    validate_summary(summary_df, layers, emotions)
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    best_df = select_best_layers(summary_df)
    best_df.to_csv(best_path, index=False)
    print(f"Wrote {best_path}")

    if args.export_latex:
        from eval.steering_latex import export_all

        paths = export_all(args.output_dir)
        print("LaTeX fragments:", paths)


if __name__ == "__main__":
    main()
