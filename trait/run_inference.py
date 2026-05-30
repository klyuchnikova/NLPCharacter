#!/usr/bin/env python3
"""Run local/HF inference for Big Five trait pos/neg packs (no API judge).

Reads JSON under ``data_generation/trait_data_{extract|eval}/`` and writes:

  {output_dir}/{trait}_pos.csv
  {output_dir}/{trait}_neg.csv

Same resume semantics as ``emotion.run_inference``.

Example:
  export HF_TOKEN=hf_...
  python -m trait.run_inference \\
      --model Qwen/Qwen2.5-3B-Instruct \\
      --version extract \\
      --output_dir eval_trait/Qwen2.5-3B-Instruct \\
      --infer_backend vllm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from emotion.run_inference import messages_for, sample_hf, sample_vllm
from emotion.model_utils import load_model, load_vllm_model
from trait.packs import build_conversations, discover_traits, load_pack


def run_one_trait(
    llm,
    tokenizer,
    trait: str,
    instruction_type: str,
    version: str,
    trait_data_dir: str | None,
    infer_backend: str,
    max_tokens: int,
    temperature: float,
    chat_style: str,
) -> pd.DataFrame:
    path, pack = load_pack(trait, version, trait_data_dir)
    spec = build_conversations(pack, trait, instruction_type)
    conversations = [
        messages_for(sys, user, chat_style) for qid, user, sys, _pidx in spec
    ]
    if infer_backend == "hf":
        prompts, answers = sample_hf(llm, tokenizer, conversations, max_tokens, temperature)
    else:
        prompts, answers = sample_vllm(llm, tokenizer, conversations, max_tokens, temperature)

    return pd.DataFrame(
        {
            "trait": trait,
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
    parser = argparse.ArgumentParser(description="Batch trait inference (local/HF, no judge).")
    parser.add_argument("--model", required=True, help="HF model id or local path")
    parser.add_argument(
        "--version",
        default="extract",
        choices=("extract", "eval"),
        help="Use data_generation/trait_data_{version}/*.json",
    )
    parser.add_argument("--output_dir", required=True, help="Folder for {trait}_{pos,neg}.csv")
    parser.add_argument("--trait_data_dir", default=None, help="Override trait JSON directory")
    parser.add_argument("--traits", nargs="+", default=None, help="Subset (default: all packs found)")
    parser.add_argument("--infer_backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--dtype", default="float16", help="float16 | bfloat16 | float32 (hf backend)")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Cap on new tokens per answer",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--chat-style",
        choices=("system_user", "user_only"),
        default="system_user",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chat_style = args.chat_style.replace("-", "_")

    try:
        traits = discover_traits(args.version, args.trait_data_dir, args.traits)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e

    pending = [
        (tr, it)
        for tr in traits
        for it in ("pos", "neg")
        if args.overwrite or not (out / f"{tr}_{it}.csv").is_file()
    ]

    print(f"Traits ({len(traits)}): {', '.join(traits)}")
    print(f"Version: {args.version} | Backend: {args.infer_backend} | Model: {args.model}")

    if not pending:
        print("All CSVs exist (use --overwrite to regenerate). Nothing to do.")
        return

    print(f"Pending ({len(pending)}): {', '.join(f'{t}/{i}' for t, i in pending)}")
    print("Resume: re-run the same command; finished CSVs are skipped.")

    if args.infer_backend == "hf":
        llm, tokenizer = load_model(args.model, dtype=args.dtype)
    else:
        llm, tokenizer, lora_path = load_vllm_model(args.model)
        if lora_path:
            raise RuntimeError("LoRA + vLLM batch path not implemented; use --infer_backend hf")

    for trait, it in pending:
        csv_path = out / f"{trait}_{it}.csv"
        print(f"\n=== {trait} / {it} ===")
        df = run_one_trait(
            llm,
            tokenizer,
            trait,
            it,
            args.version,
            args.trait_data_dir,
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
