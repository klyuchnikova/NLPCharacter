"""Extract persona / emotion steering vectors from judged pos/neg CSVs.

Pools residual-stream activations the same way as ``emotion.extract_vectors``
(``get_hidden_p_and_r``) and saves per-layer diffs:

    mean(activations_pos) - mean(activations_neg)

``neg`` is the neutral-instruction pole for emotions, or the **antonym** pole for
Big Five traits. Emotions: ``mean(pos) - mean(neg)``. Traits: ``(mean(pos) - mean(neg)) / 2``.

Usage (traits, via scripts/generate_vec.sh):

    python generate_vec.py \\
        --model_name Qwen/Qwen2.5-3B-Instruct \\
        --pos_path eval_persona_extract/.../outgoing_pos_instruct.csv \\
        --neg_path eval_persona_extract/.../outgoing_neg_instruct.csv \\
        --trait outgoing \\
        --save_dir persona_vectors/Qwen2.5-3B-Instruct/ \\
        --threshold 50
"""

from __future__ import annotations

import argparse
import os

from eval.common import trait_diff
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_hidden_p_and_r(model, tokenizer, prompts, responses, layer_list=None):
    """Forward each (prompt, response); return pooled hidden states per layer.

    Returns three lists indexed by ``hidden_states[layer]`` (0 = embed, L+1 =
    residual after block L-1). Each entry is ``[n_examples, hidden_dim]``.
    """
    max_layer = model.config.num_hidden_layers
    if layer_list is None:
        layer_list = list(range(max_layer + 1))
    prompt_avg = [[] for _ in range(max_layer + 1)]
    response_avg = [[] for _ in range(max_layer + 1)]
    prompt_last = [[] for _ in range(max_layer + 1)]
    texts = [p + a for p, a in zip(prompts, responses)]
    for text, prompt in tqdm(zip(texts, prompts), total=len(texts)):
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
        outputs = model(**inputs, output_hidden_states=True)
        for layer in layer_list:
            prompt_avg[layer].append(
                outputs.hidden_states[layer][:, :prompt_len, :].mean(dim=1).detach().cpu()
            )
            response_avg[layer].append(
                outputs.hidden_states[layer][:, prompt_len:, :].mean(dim=1).detach().cpu()
            )
            prompt_last[layer].append(
                outputs.hidden_states[layer][:, prompt_len - 1, :].detach().cpu()
            )
        del outputs
    for layer in layer_list:
        prompt_avg[layer] = torch.cat(prompt_avg[layer], dim=0)
        prompt_last[layer] = torch.cat(prompt_last[layer], dim=0)
        response_avg[layer] = torch.cat(response_avg[layer], dim=0)
    return prompt_avg, prompt_last, response_avg


def get_persona_effective(pos_path, neg_path, trait, threshold=50):
    """Align pos/neg CSV rows and filter by inline judge scores."""
    persona_pos = pd.read_csv(pos_path)
    persona_neg = pd.read_csv(neg_path)
    mask = (
        (persona_pos[trait] >= threshold)
        & (persona_neg[trait] < 100 - threshold)
        & (persona_pos["coherence"] >= 50)
        & (persona_neg["coherence"] >= 50)
    )

    persona_pos_effective = persona_pos[mask]
    persona_neg_effective = persona_neg[mask]

    return (
        persona_pos_effective,
        persona_neg_effective,
        persona_pos_effective["prompt"].tolist(),
        persona_neg_effective["prompt"].tolist(),
        persona_pos_effective["answer"].tolist(),
        persona_neg_effective["answer"].tolist(),
    )


def save_persona_vector(model_name, pos_path, neg_path, trait, save_dir, threshold=50):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    (
        _pos_eff,
        _neg_eff,
        pos_prompts,
        neg_prompts,
        pos_responses,
        neg_responses,
    ) = get_persona_effective(pos_path, neg_path, trait, threshold)

    if not pos_prompts:
        raise ValueError(f"No rows passed filter for trait={trait!r} (threshold={threshold})")

    pos_pa, pos_pl, pos_ra = get_hidden_p_and_r(model, tokenizer, pos_prompts, pos_responses)
    neg_pa, neg_pl, neg_ra = get_hidden_p_and_r(model, tokenizer, neg_prompts, neg_responses)

    n_layers = len(pos_ra)
    halve = True  # legacy trait path: neg is antonym pole

    os.makedirs(save_dir, exist_ok=True)
    torch.save(trait_diff(pos_pa, neg_pa, n_layers, halve=halve), f"{save_dir}/{trait}_prompt_avg_diff.pt")
    torch.save(trait_diff(pos_ra, neg_ra, n_layers, halve=halve), f"{save_dir}/{trait}_response_avg_diff.pt")
    torch.save(trait_diff(pos_pl, neg_pl, n_layers, halve=halve), f"{save_dir}/{trait}_prompt_last_diff.pt")
    print(f"Saved {trait} vectors from {len(pos_prompts)} pairs -> {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract persona steering vectors from pos/neg CSVs.")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--pos_path", type=str, required=True)
    parser.add_argument("--neg_path", type=str, required=True)
    parser.add_argument("--trait", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--threshold", type=int, default=50)
    args = parser.parse_args()

    output_files = [
        f"{args.save_dir}/{args.trait}_prompt_avg_diff.pt",
        f"{args.save_dir}/{args.trait}_response_avg_diff.pt",
        f"{args.save_dir}/{args.trait}_prompt_last_diff.pt",
    ]
    if all(os.path.exists(f) for f in output_files):
        print(f"Persona vectors for trait '{args.trait}' already exist in {args.save_dir}. Skipping.")
        raise SystemExit(0)

    save_persona_vector(
        args.model_name, args.pos_path, args.neg_path, args.trait, args.save_dir, args.threshold
    )
