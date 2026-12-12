"""Building the model variants and measuring their size on disk.

Implemented so far, per docs/SPEC.md:
1. torch-fp32: PyTorch, 32-bit floats.
2. torch-int8: PyTorch with dynamic 8-bit quantisation of the Linear layers.

Still to come: the two ONNX Runtime variants.
"""

from __future__ import annotations

import os
import tempfile
import warnings

import torch
from torch import nn

MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

TORCH_VARIANTS = ("torch-fp32", "torch-int8")


def load_tokenizer(name: str = MODEL_NAME):
    """Load the tokenizer. It is cached under HF_HOME (hf_cache/ by default)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def load_fp32_model(name: str = MODEL_NAME) -> nn.Module:
    """Load the 32-bit classifier in evaluation mode (no dropout)."""
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(name)
    return model.eval()


def quantize_int8(model: nn.Module) -> nn.Module:
    """Return a copy of ``model`` with every nn.Linear dynamically quantised to INT8.

    The original model is left unchanged. torch.ao.quantization is deprecated in
    recent PyTorch releases but still works; its deprecation warnings are
    silenced here so they do not swamp the script output.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")
        from torch.ao.quantization import quantize_dynamic

        quantized = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False)
    return quantized.eval()


def build_variant(name: str, fp32_model: nn.Module) -> nn.Module:
    """Return the variant called ``name``, built from the FP32 model."""
    if name == "torch-fp32":
        return fp32_model
    if name == "torch-int8":
        return quantize_int8(fp32_model)
    raise ValueError(f"unknown variant {name!r}; expected one of {TORCH_VARIANTS}")


def size_on_disk_bytes(model: nn.Module) -> int:
    """Save the model's state dict to a temporary file and return its size in bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state_dict.pt")
        torch.save(model.state_dict(), path)
        return os.path.getsize(path)
