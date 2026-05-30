#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="dl_inference"
PYTHON_VERSION="3.12.4"

# Official package indexes
PYPI_URL="https://pypi.org/simple"
"https://download.pytorch.org/whl/cu126"="https://download.pytorch.org/whl/cu126"

echo "=================================================="
echo "Creating clean conda env: dl_inference"
echo "Python: ${PYTHON_VERSION}"
echo "=================================================="

# Optional: remove old env if you want a clean recreation
# conda env remove -n "dl_inference" -y || true

conda create -n "dl_inference" python="${PYTHON_VERSION}" pip -y

# Activate conda env inside script
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "dl_inference"

echo "=================================================="
echo "Python / pip info"
echo "=================================================="
which python
python --version
which pip
pip --version

echo "=================================================="
echo "Force pip to use official PyPI for this env"
echo "=================================================="

# This makes pip in THIS env prefer official PyPI.
# It avoids defaulting to https://pypi.yandex-team.ru/simple/
pip config set global.index-url "https://pypi.org/simple"

# If you want to be extra explicit, also unset extra indexes if present:
pip config unset global.extra-index-url || true

python -m pip install --upgrade pip setuptools wheel

echo "=================================================="
echo "Install PyTorch with CUDA 12.6 wheels"
echo "=================================================="

# Pick a stable PyTorch CUDA 12.6 line.
# If this exact version is unavailable in your setup, remove the == pins.
python -m pip install \
  torch torchvision torchaudio \
  --index-url "https://download.pytorch.org/whl/cu126"

echo "=================================================="
echo "Install core inference/data packages"
echo "=================================================="

# numpy<2 prevents pandas/matplotlib/scipy compiled-extension crashes.
python -m pip install \
  --index-url "https://pypi.org/simple" \
  "numpy<2" \
  pandas \
  scipy \
  matplotlib \
  seaborn \
  scikit-learn \
  tqdm \
  pyyaml \
  ipykernel \
  jupyter \
  safetensors \
  accelerate \
  sentencepiece \
  protobuf \
  "transformers>=4.51" \
  huggingface-hub

echo "=================================================="
echo "Install vLLM + V100 deps (xformers; no FlashAttention on Volta)"
echo "=================================================="

python -m pip install \
  --index-url "https://pypi.org/simple" \
  vllm

# V100 needs xformers backend; pin to match vLLM 0.6.x when possible.
python -m pip install \
  --index-url "https://download.pytorch.org/whl/cu121" \
  "xformers==0.0.28.post3" || true

echo "Note: vLLM 0.6.x + transformers 5.x need a runtime tokenizer shim"
echo "      (see emotion/model_utils._patch_vllm_tokenizer_compat)."
echo "      V100: vLLM uses float16 automatically (no bf16 on cap 7.0)."

echo "=================================================="
echo "Register Jupyter kernel"
echo "=================================================="

python -m ipykernel install --user --name "dl_inference" --display-name "Python (dl_inference)"

echo "=================================================="
echo "Sanity check"
echo "=================================================="

python - << 'PY'
import sys
import numpy as np
import pandas as pd
import torch
import transformers

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU 0:", torch.cuda.get_device_name(0))

print("Transformers:", transformers.__version__)

try:
    import vllm
    print("vLLM:", vllm.__version__)
except Exception as e:
    print("vLLM import failed:", repr(e))
    raise

# Check whether gemma3 config is recognized by installed transformers.
from transformers import AutoConfig
try:
    # This may require internet/HF access.
    cfg = AutoConfig.from_pretrained("google/gemma-3-1b-it")
    print("Gemma3 config recognized:", cfg.model_type)
except Exception as e:
    print("Gemma3 config test failed. This may be HF/network/auth related.")
    print(repr(e))
PY

echo "=================================================="
echo "DONE"
echo ""
echo "Activate with:"
echo "  conda activate dl_inference"
echo ""
echo "Run your script with:"
echo "  INFER_BACKEND=vllm ./scripts/run_emotion_inference_all.sh"
echo "=================================================="
