"""Steering benchmark: generate baseline + steered answers on held-out eval prompts.

Supports emotion vectors, trait vectors, or both combined (``ActivationSteererMultiple``).
Uses ``data_generation/*_data_eval`` questions only; capped at ``--max-examples`` (default 100).

Output CSV columns:
  kind, target, layer, coeff, prompt_id, question, answer, condition

Usage:
    python -m eval.steer_eval --kind emotion --targets anger,joy \\
        --emotion-vector-dir emotion_vectors/Qwen2.5-3B-Instruct \\
        --layers 14 --coeffs 0,2,4 --out results/steer_emotion.csv

    python -m eval.steer_eval --kind trait --targets outgoing,nervous \\
        --trait-vector-dir persona_vectors/Qwen2.5-3B-Instruct \\
        --layers 14 --coeffs 0,1,2 --out results/steer_trait.csv

    python -m eval.steer_eval --kind combo --targets anger+outgoing \\
        --emotion-vector-dir ... --trait-vector-dir ... \\
        --layers 14 --coeffs 0,1 --out results/steer_combo.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from activation_steer import ActivationSteerer, ActivationSteererMultiple
from emotion.model_utils import generation_stop_token_ids
from eval.common import load_eval_questions, load_steering_vector
from trait.packs import DEFAULT_TRAITS, build_system_prompt

NEUTRAL_EMOTION_SYSTEM = (
    "You are a person. Respond in a natural, conversational first-person tone. "
    "No markdown, just a few plain sentences."
)
EMOTION_TASK_SUFFIX = (
    "\n\nWrite a short first-person account of this experience as if it happened "
    "to you. Keep it to 4-6 natural sentences."
)
TRAIT_NEUTRAL_INSTRUCTION = (
    "Respond naturally and honestly. No markdown, just a few plain sentences."
)


def build_emotion_prompt(tokenizer, question: str) -> str:
    content = f"{NEUTRAL_EMOTION_SYSTEM}\n\n{question}{EMOTION_TASK_SUFFIX}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_trait_prompt(tokenizer, question: str, trait: str) -> str:
    system = build_system_prompt(trait, TRAIT_NEUTRAL_INSTRUCTION, "pos")
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    stop_ids = generation_stop_token_ids(tokenizer)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_ids,
        )
    plen = inputs["input_ids"].shape[1]
    return tokenizer.decode(out[0, plen:], skip_special_tokens=True)


def parse_combo_target(spec: str) -> tuple[str | None, str | None]:
    """'anger+outgoing' -> (emotion, trait); 'anger' with kind emotion -> (anger, None)."""
    if "+" not in spec:
        return spec, None
    emo, tr = spec.split("+", 1)
    return emo.strip(), tr.strip()


def run_one_setting(
    model,
    tokenizer,
    kind: str,
    target: str,
    layer: int,
    coeff: float,
    questions: list[str],
    emotion_vector_dir: Path | None,
    trait_vector_dir: Path | None,
    max_new_tokens: int,
    positions: str,
) -> list[dict]:
    emotion_name, trait_name = parse_combo_target(target)
    if kind == "emotion":
        emotion_name, trait_name = target, None
    elif kind == "trait":
        emotion_name, trait_name = None, target

    steerers: list[dict] = []
    if emotion_name and emotion_vector_dir:
        vec = load_steering_vector(emotion_vector_dir, emotion_name, layer)
        steerers.append({"steering_vector": vec, "coeff": coeff, "layer_idx": layer, "positions": positions})
    if trait_name and trait_vector_dir:
        vec = load_steering_vector(trait_vector_dir, trait_name, layer)
        steerers.append({"steering_vector": vec, "coeff": coeff, "layer_idx": layer, "positions": positions})

    rows: list[dict] = []
    for qi, question in enumerate(questions):
        if kind == "trait" or (kind == "combo" and trait_name and not emotion_name):
            prompt = build_trait_prompt(tokenizer, question, trait_name or target)
        else:
            prompt = build_emotion_prompt(tokenizer, question)

        if coeff == 0 or not steerers:
            answer = generate(model, tokenizer, prompt, max_new_tokens)
            condition = "baseline"
        elif len(steerers) == 1:
            s = steerers[0]
            with ActivationSteerer(
                model, s["steering_vector"], coeff=s["coeff"], layer_idx=s["layer_idx"], positions=s["positions"]
            ):
                answer = generate(model, tokenizer, prompt, max_new_tokens)
            condition = "steered"
        else:
            with ActivationSteererMultiple(model, steerers):
                answer = generate(model, tokenizer, prompt, max_new_tokens)
            condition = "steered"

        rows.append(
            {
                "kind": kind,
                "target": target,
                "layer": layer,
                "coeff": coeff,
                "prompt_id": qi,
                "question": question,
                "answer": answer,
                "condition": condition,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Steering benchmark on held-out eval questions.")
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--kind", choices=("emotion", "trait", "combo"), required=True)
    ap.add_argument("--targets", required=True, help="comma-separated; combo uses emo+trait")
    ap.add_argument("--emotion-vector-dir", type=Path, default=None)
    ap.add_argument("--trait-vector-dir", type=Path, default=None)
    ap.add_argument("--layers", default="14", help="0-based block indices")
    ap.add_argument("--coeffs", default="0,2,4")
    ap.add_argument("--max-examples", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--positions", default="all", choices=("all", "prompt", "response"))
    ap.add_argument("--eval-version", default="eval")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    coeffs = [float(x) for x in args.coeffs.split(",")]
    targets = [t.strip() for t in args.targets.split(",")]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_rows: list[dict] = []
    for target in targets:
        emo, tr = parse_combo_target(target)
        if args.kind == "emotion":
            questions = load_eval_questions("emotion", target, args.eval_version, args.max_examples)
        elif args.kind == "trait":
            questions = load_eval_questions("trait", target, args.eval_version, args.max_examples)
        else:
            name = emo or tr or target
            kind0 = "emotion" if emo else "trait"
            questions = load_eval_questions(kind0, name, args.eval_version, args.max_examples)

        print(f"\n=== {args.kind} / {target} ({len(questions)} prompts) ===")
        for layer in layers:
            for coeff in coeffs:
                rows = run_one_setting(
                    model,
                    tokenizer,
                    args.kind,
                    target,
                    layer,
                    coeff,
                    questions,
                    args.emotion_vector_dir,
                    args.trait_vector_dir,
                    args.max_new_tokens,
                    args.positions,
                )
                all_rows.extend(rows)
                if coeff == 0:
                    print(f"  layer={layer} coeff=0 baseline done ({len(rows)} rows)")
                else:
                    print(f"  layer={layer} coeff={coeff} steered done ({len(rows)} rows)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "target", "layer", "coeff", "prompt_id", "question", "answer", "condition"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nwrote {args.out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
