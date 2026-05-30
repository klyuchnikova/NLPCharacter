#!/usr/bin/env python3
"""Cross-space cosine similarity between emotion and trait steering vectors.

Loads ``emotion_vectors/`` and ``persona_vectors/`` ``*_response_avg_diff.pt``
files, picks one transformer layer, and writes a collision matrix (emotions × traits).

Example:
    python analysis/compare_vector_spaces.py \\
        --emotion-dir emotion_vectors/Qwen2.5-3B-Instruct \\
        --trait-dir persona_vectors/Qwen2.5-3B-Instruct \\
        --layer -1 \\
        --out results/emotion_trait_collision.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_layer_vector(path: Path, layer: int) -> np.ndarray | None:
    try:
        t = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        t = torch.load(path, map_location="cpu")
    if not isinstance(t, torch.Tensor):
        return None
    if t.dim() == 1:
        return t.numpy().astype(np.float64)
    if t.dim() == 2:
        idx = layer if layer >= 0 else t.shape[0] + layer
        return t[idx].numpy().astype(np.float64)
    return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    ap = argparse.ArgumentParser(description="Emotion × trait vector collision matrix.")
    ap.add_argument("--emotion-dir", type=Path, required=True)
    ap.add_argument("--trait-dir", type=Path, required=True)
    ap.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Layer index into [n_layers+1, hidden] tensors (-1 = last layer)",
    )
    ap.add_argument(
        "--vector-type",
        default="response_avg",
        choices=("response_avg", "prompt_avg", "prompt_last"),
    )
    ap.add_argument("--out", type=Path, default=Path("results/emotion_trait_collision.csv"))
    args = ap.parse_args()

    suffix = f"_{args.vector_type}_diff.pt"
    emotion_paths = sorted(args.emotion_dir.glob(f"*{suffix}"))
    trait_paths = sorted(args.trait_dir.glob(f"*{suffix}"))

    if not emotion_paths:
        raise SystemExit(f"No emotion vectors matching *{suffix} in {args.emotion_dir}")
    if not trait_paths:
        raise SystemExit(f"No trait vectors matching *{suffix} in {args.trait_dir}")

    emotions = [p.name[: -len(suffix)] for p in emotion_paths]
    traits = [p.name[: -len(suffix)] for p in trait_paths]

    emo_vecs = {
        name: load_layer_vector(path, args.layer)
        for name, path in zip(emotions, emotion_paths)
    }
    trait_vecs = {
        name: load_layer_vector(path, args.layer)
        for name, path in zip(traits, trait_paths)
    }

    rows = []
    for en, ev in emo_vecs.items():
        if ev is None:
            continue
        for tn, tv in trait_vecs.items():
            if tv is None:
                continue
            rows.append({"emotion": en, "trait": tn, "cosine": cosine(ev, tv)})

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="emotion", columns="trait", values="cosine")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(args.out)
    print(f"Wrote {args.out} ({len(emotions)} emotions × {len(traits)} traits, layer={args.layer})")

    if not pivot.empty:
        flat = pivot.stack()
        top = flat.abs().sort_values(ascending=False).head(10)
        print("\nTop |cosine| pairs:")
        for (emo, tr), val in top.items():
            print(f"  {emo:>8} × {tr:<16}  {val:+.3f}")


if __name__ == "__main__":
    main()
