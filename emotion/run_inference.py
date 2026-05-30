#!/usr/bin/env python3
"""Run local/HF inference for emotion pos/neg packs (no API judge).

Reads JSON under ``data_generation/emotion_data_{extract|eval}/`` (or
``datasets/emotion/``) and writes CSVs consumed by ``extract_vectors`` and
``run_pairwise_judge``:

  {output_dir}/{emotion}_pos.csv
  {output_dir}/{emotion}_neg.csv

Resume: re-run without ``--overwrite``; existing CSVs are skipped.

Example:
  export HF_TOKEN=hf_...
  python -m emotion.run_inference \\
      --model unsloth/Llama-3.2-1B-Instruct \\
      --version extract \\
      --output_dir eval_emotion/Llama-3.2-1B-Instruct
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from emotion.model_utils import generation_stop_token_ids, load_model, load_vllm_model
from emotion.packs import build_conversations, discover_emotions, load_pack

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def messages_for(system: str, user: str, chat_style: str) -> list[dict]:
    if chat_style == "user_only":
        return [{"role": "user", "content": f"{system}\n\n{user}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def sample_hf(model, tokenizer, conversations, max_tokens=512, temperature=0.0):
    texts, answers = [], []
    stop_ids = generation_stop_token_ids(tokenizer)
    for i, messages in enumerate(tqdm(conversations, desc="generate")):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        gen_kw = dict(
            max_new_tokens=max_tokens,
            min_new_tokens=1,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_ids,
        )
        if temperature > 0:
            gen_kw["temperature"] = temperature
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kw)
        elapsed = time.perf_counter() - t0
        plen = inputs["input_ids"].shape[1]
        new_tokens = out.shape[1] - plen
        answers.append(tokenizer.decode(out[0, plen:], skip_special_tokens=True))
        if i == 0:
            eta_s = elapsed * len(conversations)
            print(
                f"  first prompt: {elapsed:.1f}s ({new_tokens} tokens, "
                f"{new_tokens / max(elapsed, 0.01):.1f} tok/s) — "
                f"~{eta_s / 60:.0f} min for {len(conversations)} prompts"
            )
    return texts, answers


def sample_vllm(llm, tokenizer, conversations, max_tokens=512, temperature=0.0):
    from vllm import SamplingParams

    stop = [tokenizer.eos_token]
    vocab = tokenizer.get_vocab()
    for tok_str in ("<end_of_turn>", "<|eot_id|>"):
        if tok_str in vocab:
            stop.append(tok_str)
    params = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=max_tokens,
        skip_special_tokens=True,
        stop=stop,
        min_tokens=1,
    )
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in conversations
    ]
    completions = llm.generate(texts, sampling_params=params, use_tqdm=True)
    answers = [c.outputs[0].text for c in completions]
    return texts, answers


def run_one_emotion(
    llm,
    tokenizer,
    emotion: str,
    instruction_type: str,
    version: str,
    emotion_data_dir: str | None,
    infer_backend: str,
    max_tokens: int,
    temperature: float,
    chat_style: str,
) -> pd.DataFrame:
    path, pack = load_pack(emotion, version, emotion_data_dir)
    spec = build_conversations(pack, instruction_type)
    conversations = [
        messages_for(sys, user, chat_style) for qid, user, sys, _pidx in spec
    ]
    if infer_backend == "hf":
        prompts, answers = sample_hf(llm, tokenizer, conversations, max_tokens, temperature)
    else:
        prompts, answers = sample_vllm(llm, tokenizer, conversations, max_tokens, temperature)

    return pd.DataFrame(
        {
            "emotion": emotion,
            "instruction_type": instruction_type,
            "question_id": [s[0] for s in spec],
            "persona_idx": [s[3] for s in spec],
            "question": [s[1] for s in spec],
            "prompt": prompts,
            "answer": answers,
            "data_version": version,
            "pack_path": str(path),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch emotion inference (local/HF, no judge).")
    parser.add_argument("--model", required=True, help="HF model id or local path")
    parser.add_argument(
        "--version",
        default="extract",
        choices=("extract", "eval"),
        help="Use data_generation/emotion_data_{version}/*.json",
    )
    parser.add_argument("--output_dir", required=True, help="Folder for {emotion}_{pos,neg}.csv")
    parser.add_argument("--emotion_data_dir", default=None, help="Override emotion JSON directory")
    parser.add_argument("--emotions", nargs="+", default=None, help="Subset (default: all packs found)")
    parser.add_argument("--infer_backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--dtype", default="float16", help="float16 | bfloat16 | float32 (hf backend)")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Cap on new tokens (4–6 sentences need ~150; Gemma must stop on <end_of_turn>)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--chat-style",
        choices=("system_user", "user_only"),
        default="system_user",
        help="Some models (e.g. Gemma chat) need user_only — fold system into user message",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chat_style = args.chat_style.replace("-", "_")

    try:
        emotions = discover_emotions(args.version, args.emotion_data_dir, args.emotions)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e

    pending = [
        (em, it)
        for em in emotions
        for it in ("pos", "neg")
        if args.overwrite or not (out / f"{em}_{it}.csv").is_file()
    ]

    print(f"Emotions ({len(emotions)}): {', '.join(emotions)}")
    print(f"Version: {args.version} | Backend: {args.infer_backend} | Model: {args.model}")

    if not pending:
        print("All CSVs exist (use --overwrite to regenerate). Nothing to do.")
        return

    print(f"Pending ({len(pending)}): {', '.join(f'{e}/{i}' for e, i in pending)}")
    print("Resume: re-run the same command; finished CSVs are skipped.")

    if args.infer_backend == "hf":
        llm, tokenizer = load_model(args.model, dtype=args.dtype)
    else:
        llm, tokenizer, lora_path = load_vllm_model(args.model)
        if lora_path:
            raise RuntimeError("LoRA + vLLM batch path not implemented; use --infer_backend hf")

    for emotion, it in pending:
        csv_path = out / f"{emotion}_{it}.csv"
        print(f"\n=== {emotion} / {it} ===")
        df = run_one_emotion(
            llm,
            tokenizer,
            emotion,
            it,
            args.version,
            args.emotion_data_dir,
            args.infer_backend,
            args.max_tokens,
            args.temperature,
            chat_style,
        )
        df.to_csv(csv_path, index=False)
        print(f"Saved {csv_path} ({len(df)} rows)")

    print(f"\nDone. Outputs in {out}")


if __name__ == "__main__":
    main()
