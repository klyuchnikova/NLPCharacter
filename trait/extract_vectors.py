"""Extract trait steering vectors from generated pos/neg responses.

Mirrors ``emotion.extract_vectors`` but reads ``eval_trait/`` CSVs and writes
``persona_vectors/{model}/{trait}_*_diff.pt``.

Traits: ``(mean(pos) - mean(neg)) / 2`` because neg is the antonym pole.
Emotions (see ``emotion.extract_vectors``): full diff, neg = neutral instruction.

Usage:
    python -m trait.extract_vectors \\
        --model_name Qwen/Qwen2.5-3B-Instruct \\
        --data-dir eval_trait/Qwen2.5-3B-Instruct \\
        --save-dir persona_vectors/Qwen2.5-3B-Instruct \\
        --trait all
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.common import trait_diff
from emotion.pairwise_judge import _join_key
from generate_vec import get_hidden_p_and_r
from trait.packs import discover_traits

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_kept_keys(judge_csv: Path, trait: str, threshold: float) -> set[str]:
    kept: set[str] = set()
    for row in _load_csv(judge_csv):
        if row.get("trait") != trait:
            continue
        try:
            score = float(row["score"])
        except (ValueError, TypeError):
            continue
        if score >= threshold:
            kept.add(row["key"])
    return kept


def build_filtered_pairs(data_dir: Path, trait: str, kept_keys: set[str] | None):
    pos = {_join_key(r["question_id"]): r for r in _load_csv(data_dir / f"{trait}_pos.csv")}
    neg = {_join_key(r["question_id"]): r for r in _load_csv(data_dir / f"{trait}_neg.csv")}
    keys = [k for k in pos if k in neg]
    if kept_keys is not None:
        keys = [k for k in keys if k in kept_keys]
    return (
        keys,
        [pos[k]["prompt"] for k in keys],
        [pos[k]["answer"] for k in keys],
        [neg[k]["prompt"] for k in keys],
        [neg[k]["answer"] for k in keys],
    )


def save_trait_vector(model, tokenizer, data_dir, trait, kept_keys, save_dir):
    keys, pp, pr, np_, nr = build_filtered_pairs(data_dir, trait, kept_keys)
    if not keys:
        print(f"[{trait}] no pairs — skipping")
        return
    pos_pa, pos_pl, pos_ra = get_hidden_p_and_r(model, tokenizer, pp, pr)
    neg_pa, neg_pl, neg_ra = get_hidden_p_and_r(model, tokenizer, np_, nr)
    n_layers = len(pos_ra)

    os.makedirs(save_dir, exist_ok=True)
    torch.save(trait_diff(pos_pa, neg_pa, n_layers), f"{save_dir}/{trait}_prompt_avg_diff.pt")
    torch.save(trait_diff(pos_ra, neg_ra, n_layers), f"{save_dir}/{trait}_response_avg_diff.pt")
    torch.save(trait_diff(pos_pl, neg_pl, n_layers), f"{save_dir}/{trait}_prompt_last_diff.pt")
    print(f"[{trait}] saved vectors from {len(keys)} pairs -> {save_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract trait steering vectors from pos/neg CSVs.")
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--trait", default="all", help="one trait name or 'all'")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--version", default="extract", help="for discovering traits when --trait all")
    ap.add_argument("--judge-scores", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=60.0)
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    if args.trait == "all":
        traits = discover_traits(args.version, None, None)
    else:
        traits = [args.trait]

    for trait in traits:
        pos_csv = args.data_dir / f"{trait}_pos.csv"
        if not pos_csv.is_file():
            print(f"[{trait}] missing {pos_csv} — skipping")
            continue
        kept = (
            load_kept_keys(args.judge_scores, trait, args.threshold)
            if args.judge_scores
            else None
        )
        save_trait_vector(model, tokenizer, args.data_dir, trait, kept, args.save_dir)


if __name__ == "__main__":
    main()
