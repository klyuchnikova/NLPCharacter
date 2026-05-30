"""Shared helpers for steering eval and LLM judges."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def parse_score(text: str) -> float | None:
    if not text:
        return None
    for token in re.findall(r"\d+", text):
        value = int(token)
        if 0 <= value <= 100:
            return float(value)
    return None


def make_openai_client():
    from openai import AsyncOpenAI

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY or OPENROUTER_API_KEY not set")
    base = os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENROUTER_BASE
    return AsyncOpenAI(base_url=base, api_key=api_key)


def judge_model() -> str:
    return os.environ.get("JUDGE_MODEL", "meta-llama/llama-3.3-70b-instruct")


def load_pack_json(kind: str, name: str, version: str = "eval") -> dict:
    subdir = "emotion_data" if kind == "emotion" else "trait_data"
    path = REPO_ROOT / "data_generation" / f"{subdir}_{version}" / f"{name.lower()}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_eval_questions(
    kind: str, name: str, version: str = "eval", max_examples: int = 100
) -> list[str]:
    """Unique held-out scenario strings, capped at ``max_examples``."""
    pack = load_pack_json(kind, name, version)
    return pack["questions"][:max_examples]


def load_steering_vector(
    vector_dir: Path, name: str, layer: int, vector_type: str = "response_avg"
) -> torch.Tensor:
    """Load 1-D steering vector at transformer block ``layer`` (0-based).

    Saved tensors are ``[num_layers+1, hidden]``; index ``layer + 1`` matches
    ``emotion/steer_eval.py`` and extraction code.
    """
    path = vector_dir / f"{name}_{vector_type}_diff.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        t = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        t = torch.load(path, map_location="cpu")
    if t.dim() == 1:
        return t.float()
    return t[layer + 1].float()


def trait_diff(pos_layers, neg_layers, n_layers: int, halve: bool = True) -> torch.Tensor:
    """Contrast vector; traits divide by 2 (pos vs antonym neg), emotions do not."""
    scale = 0.5 if halve else 1.0
    return torch.stack(
        [
            scale * (pos_layers[l].mean(0).float() - neg_layers[l].mean(0).float())
            for l in range(n_layers)
        ],
        dim=0,
    )
