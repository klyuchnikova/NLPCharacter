"""Load local or Hugging Face causal LMs for emotion inference."""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _pick_latest_checkpoint(model_path: str) -> str:
    ckpts = [
        (int(m.group(1)), p)
        for p in Path(model_path).iterdir()
        if (m := _CHECKPOINT_RE.fullmatch(p.name)) and p.is_dir()
    ]
    return str(max(ckpts, key=lambda x: x[0])[1]) if ckpts else model_path


def _is_lora(path: str) -> bool:
    return Path(path, "adapter_config.json").exists()


def _load_tokenizer(path_or_id: str):
    tok = AutoTokenizer.from_pretrained(path_or_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    return tok


def generation_stop_token_ids(tokenizer) -> list[int]:
    """EOS ids for ``model.generate`` — Gemma chat stops on ``<end_of_turn>``, not ``<eos>``."""
    ids = [tokenizer.eos_token_id]
    for tok_str in ("<end_of_turn>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None) and tid not in ids:
            ids.append(tid)
    return ids


def _log_model_device(model) -> None:
    try:
        dev = next(model.parameters()).device
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
        print(f"Model device: {dev} (cuda available: {torch.cuda.is_available()}, CUDA_VISIBLE_DEVICES={cvd})")
        if not torch.cuda.is_available():
            print(
                "ERROR: PyTorch cannot use the GPU. Common fixes:\n"
                "  1) conda activate  (needs torch+cu*, not base anaconda)\n"
                "  2) CUDA_VISIBLE_DEVICES=0  (this machine has one GPU at index 0)\n"
                "  3) nvidia-smi  — confirm the GPU is free"
            )
        elif str(dev) == "cpu":
            print("Warning: model on CPU but CUDA is available — check CUDA_VISIBLE_DEVICES.")
    except StopIteration:
        pass


def _resolve_dtype(name: str) -> torch.dtype:
    name = name.lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unknown dtype: {name}")


def _load_and_merge_lora(lora_path: str, dtype, device_map):
    from peft import PeftConfig, PeftModel

    cfg = PeftConfig.from_pretrained(lora_path)
    base = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name_or_path,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
        token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
    )
    return PeftModel.from_pretrained(base, lora_path).merge_and_unload()


def load_model(model_path: str, dtype: str | torch.dtype = "float16"):
    """Load a HF Hub id or local checkpoint for transformers generate()."""
    if isinstance(dtype, str):
        dtype = _resolve_dtype(dtype)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    load_kw = dict(
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        token=token,
    )

    if not os.path.exists(model_path):
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw)
        tok = _load_tokenizer(model_path)
        _log_model_device(model)
        return model, tok

    resolved = _pick_latest_checkpoint(model_path)
    print(f"loading {resolved}")
    if _is_lora(resolved):
        model = _load_and_merge_lora(resolved, dtype, "auto")
        tok = _load_tokenizer(model.config._name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(resolved, **load_kw)
        tok = _load_tokenizer(resolved)
    _log_model_device(model)
    return model, tok


def _gpu_capability() -> tuple[int, int] | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_capability(0)
    return None


def _vllm_dtype() -> str:
    """V100 (cap 7.0) cannot run bf16; vLLM defaults to bf16 for Qwen."""
    if env := os.environ.get("VLLM_DTYPE"):
        return env
    cap = _gpu_capability()
    if cap and cap[0] < 8:
        return "float16"
    return "auto"


def _vllm_enforce_eager() -> bool:
    """Triton/cudagraph paths in vLLM 0.6.x abort on Volta/Turing (V100, T4)."""
    env = os.environ.get("VLLM_ENFORCE_EAGER", "").lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    cap = _gpu_capability()
    return bool(cap and cap[0] < 8)


def _patch_vllm_tokenizer_compat() -> None:
    """vLLM 0.6.x reads ``all_special_tokens_extended``; transformers 5.x removed it."""
    try:
        import vllm.transformers_utils.tokenizer as vllm_tok
    except ImportError:
        return
    if getattr(vllm_tok, "_persona_tokenizer_patched", False):
        return

    orig = vllm_tok.get_cached_tokenizer

    def get_cached_tokenizer(tokenizer):
        if not hasattr(tokenizer, "all_special_tokens_extended"):
            tokenizer.all_special_tokens_extended = list(
                getattr(tokenizer, "all_special_tokens", [])
            )
        return orig(tokenizer)

    vllm_tok.get_cached_tokenizer = get_cached_tokenizer
    vllm_tok._persona_tokenizer_patched = True


def load_vllm_model(model_path: str):
    """Optional fast backend; requires vllm installed."""
    _patch_vllm_tokenizer_compat()
    from vllm import LLM

    max_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "8192"))
    dtype = _vllm_dtype()
    enforce_eager = _vllm_enforce_eager()
    cap = _gpu_capability()
    llm_kw = dict(
        trust_remote_code=True,
        enable_prefix_caching=not enforce_eager,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_num_seqs=int(os.environ.get("VLLM_MAX_NUM_SEQS", "16" if enforce_eager else "32")),
        gpu_memory_utilization=float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9")),
        max_model_len=max_len,
        dtype=dtype,
        enforce_eager=enforce_eager,
    )
    if cap:
        print(
            f"vLLM GPU cap={cap}, dtype={dtype}, enforce_eager={enforce_eager} "
            f"(Volta/Turing needs eager — Triton mma kernels are Ampere+ only)"
        )

    if not os.path.exists(model_path):
        llm = LLM(model=model_path, **llm_kw)
        tok = llm.get_tokenizer()
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "left"
        return llm, tok, None

    resolved = _pick_latest_checkpoint(model_path)
    print(f"loading {resolved}")
    is_lora = _is_lora(resolved)
    if is_lora:
        from peft import PeftConfig

        base_path = PeftConfig.from_pretrained(resolved).base_model_name_or_path
        lora_path = resolved
    else:
        base_path = resolved
        lora_path = None

    llm = LLM(model=base_path, **llm_kw)
    tok = llm.get_tokenizer()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    return llm, tok, lora_path
