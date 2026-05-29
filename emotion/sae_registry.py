"""Fixed SAE profiles for the emotion pipeline (SAELens + Qwen-Scope).

We intentionally support only a small set of backbone + SAE pairs so the pipeline
stays reproducible. Inference model, activation extraction, and SAE must share
the same backbone (no cross-model SAE like old Qwen→Gemma).

Usage:
    from emotion.sae_registry import get_profile, probe_layers

    profile = get_profile("qwen3.5-2b-base")
    for layer in probe_layers(profile):
        print(profile.hf_model, layer, profile.sae_release_or_repo)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SAEProfile:
    """One controllable (model, SAE suite) pairing."""

    key: str
    hf_model: str  # model used for inference + extract_vectors + sae_contrastive
    backend: Literal["saelens", "qwen_scope"]
    num_blocks: int  # transformer blocks (hook layer index 0 .. num_blocks-1)

    # SAELens (Gemma Scope 2)
    saelens_release: str | None = None  # e.g. gemma-scope-2-4b-it-resid_post
    saelens_id_template: str | None = None  # layer_{layer}_width_{width}_l0_{l0}
    saelens_width: str = "16k"  # 16k | 64k | 256k
    saelens_l0: str = "medium"  # small | medium | large

    # Qwen-Scope (.pt per layer in one HF repo)
    qwen_sae_repo: str | None = None  # e.g. Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100
    qwen_top_k: int = 100

    # Which block indices to probe (start / mid / end). Gemma resid_post subset
    # only has SAEs at these depths — do not pass arbitrary layers for saelens.
    probe_block_layers: tuple[int, ...] = ()

    notes: str = ""


# --- Gemma 3 IT: Gemma Scope 2 via SAELens (resid_post subset, 25/50/85%) ---
# Layer indices follow Gemma Scope 2 anchor depths per size (resid_post folder).
# Width/l0 defaults: 16k + medium (swap to 64k/medium for richer features).

_PROFILES: dict[str, SAEProfile] = {
    "gemma-3-1b-it": SAEProfile(
        key="gemma-3-1b-it",
        hf_model="google/gemma-3-1b-it",
        backend="saelens",
        num_blocks=26,
        saelens_release="gemma-scope-2-1b-it-resid_post",
        saelens_id_template="layer_{layer}_width_{width}_l0_{l0}",
        probe_block_layers=(6, 13, 22),  # ~25%, 50%, 85% of 26
        notes="Gemma Scope 2 resid_post; use nearest listed layer_* id if load fails.",
    ),
    "gemma-3-4b-it": SAEProfile(
        key="gemma-3-4b-it",
        hf_model="google/gemma-3-4b-it",
        backend="saelens",
        num_blocks=34,
        saelens_release="gemma-scope-2-4b-it-resid_post",
        saelens_id_template="layer_{layer}_width_{width}_l0_{l0}",
        probe_block_layers=(8, 17, 29),  # ~25%, 50%, 85% of 34
    ),
    "gemma-3-27b-it": SAEProfile(
        key="gemma-3-27b-it",
        hf_model="google/gemma-3-27b-it",
        backend="saelens",
        num_blocks=62,
        saelens_release="gemma-scope-2-27b-it-resid_post",
        saelens_id_template="layer_{layer}_width_{width}_l0_{l0}",
        probe_block_layers=(15, 31, 53),
    ),
    # --- Qwen 3.5: Qwen-Scope (.pt dicts); SAE on base, OK on instruct checkpoints ---
    "qwen3.5-2b-base": SAEProfile(
        key="qwen3.5-2b-base",
        hf_model="Qwen/Qwen3.5-2B",  # or Instruct for generation; SAE from base
        backend="qwen_scope",
        num_blocks=24,
        qwen_sae_repo="Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100",
        qwen_top_k=100,
        probe_block_layers=(6, 12, 20),
        notes="Qwen-Scope: layer{L}.sae.pt inside repo; L0=100 top-k.",
    ),
    "qwen3.5-9b-base": SAEProfile(
        key="qwen3.5-9b-base",
        hf_model="Qwen/Qwen3.5-9B",
        backend="qwen_scope",
        num_blocks=32,
        qwen_sae_repo="Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100",
        qwen_top_k=100,
        probe_block_layers=(8, 16, 27),
    ),
    "qwen3.5-27b": SAEProfile(
        key="qwen3.5-27b",
        hf_model="Qwen/Qwen3.5-27B-Instruct",  # only backbone with instruct-trained SAE
        backend="qwen_scope",
        num_blocks=64,
        qwen_sae_repo="Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100",  # verify exact repo name on HF
        qwen_top_k=100,
        probe_block_layers=(16, 32, 54),
        notes="Qwen-Scope trained on Instruct variant for 27B (not base).",
    ),
}


def list_profiles() -> list[str]:
    return sorted(_PROFILES)


def get_profile(key: str) -> SAEProfile:
    k = key.lower().replace("_", "-")
    aliases = {
        "gemma-3-1b": "gemma-3-1b-it",
        "qwen3.5-2b": "qwen3.5-2b-base",
        "qwen3.5-9b": "qwen3.5-9b-base",
    }
    k = aliases.get(k, k)
    if k not in _PROFILES:
        raise KeyError(f"Unknown SAE profile {key!r}. Choose from: {list_profiles()}")
    return _PROFILES[k]


def probe_layers(profile: SAEProfile, layers: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Return block indices to run SAE + steering sweeps on."""
    if layers:
        for L in layers:
            if not 0 <= L < profile.num_blocks:
                raise ValueError(f"Layer {L} out of range 0..{profile.num_blocks - 1} for {profile.key}")
        return layers
    return profile.probe_block_layers


def saelens_sae_id(profile: SAEProfile, block_layer: int) -> str:
    if profile.backend != "saelens" or not profile.saelens_id_template:
        raise ValueError(f"Profile {profile.key} is not SAELens-backed")
    return profile.saelens_id_template.format(
        layer=block_layer,
        width=profile.saelens_width,
        l0=profile.saelens_l0,
    )


def qwen_sae_filename(block_layer: int) -> str:
    return f"layer{block_layer}.sae.pt"
