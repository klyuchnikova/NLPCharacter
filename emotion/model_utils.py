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


def _log_model_device(model) -> None:
    try:
        dev = next(model.parameters()).device
        print(f"Model device: {dev} (cuda available: {torch.cuda.is_available()})")
        if str(dev) == "cpu" and torch.cuda.is_available():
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
        torch_dtype=dtype,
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

    if not os.path.exists(model_path):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            token=token,
        )
        tok = _load_tokenizer(model_path)
        _log_model_device(model)
        return model, tok

    resolved = _pick_latest_checkpoint(model_path)
    print(f"loading {resolved}")
    if _is_lora(resolved):
        model = _load_and_merge_lora(resolved, dtype, "auto")
        tok = _load_tokenizer(model.config._name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            resolved,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            token=token,
        )
        tok = _load_tokenizer(resolved)
    _log_model_device(model)
    return model, tok


def load_vllm_model(model_path: str):
    """Optional fast backend; requires vllm installed."""
    from vllm import LLM

    max_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "8192"))

    if not os.path.exists(model_path):
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            enable_prefix_caching=True,
            tensor_parallel_size=max(1, torch.cuda.device_count()),
            max_num_seqs=32,
            gpu_memory_utilization=0.9,
            max_model_len=max_len,
        )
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

    llm = LLM(
        model=base_path,
        trust_remote_code=True,
        enable_prefix_caching=True,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_num_seqs=32,
        gpu_memory_utilization=0.9,
        max_model_len=max_len,
    )
    tok = llm.get_tokenizer()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    return llm, tok, lora_path
