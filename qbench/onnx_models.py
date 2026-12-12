"""The two ONNX Runtime variants: export, INT8 quantisation, sessions and checks.

Per docs/SPEC.md:
3. onnx-fp32: ONNX Runtime, 32-bit, from torch.onnx.export with dynamic batch
   and sequence dimensions.
4. onnx-int8: ONNX Runtime with dynamic 8-bit quantisation
   (onnxruntime.quantization.quantize_dynamic, QInt8 weights), with ONNX
   Runtime's default choice of operations, which includes the word embeddings.
5. onnx-int8-matmul: the same, but only the MatMuls (the Linear layers) are
   quantised, so it matches torch-int8.

Sessions always use the CPU execution provider.
"""

from __future__ import annotations

import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from qbench import REPO_ROOT

# Git-ignored folder for the exported models (see .gitignore).
ONNX_DIR = REPO_ROOT / "onnx_models"
FP32_FILENAME = "model-fp32.onnx"
INT8_FILENAME = "model-int8.onnx"
INT8_MATMUL_FILENAME = "model-int8-matmul.onnx"

ONNX_VARIANTS = ("onnx-fp32", "onnx-int8", "onnx-int8-matmul")
ONNX_FILES = {
    "onnx-fp32": FP32_FILENAME,
    "onnx-int8": INT8_FILENAME,
    "onnx-int8-matmul": INT8_MATMUL_FILENAME,
}

# op_types_to_quantize for onnx-int8-matmul: only the Linear layers, like PyTorch INT8.
MATMUL_ONLY = ("MatMul",)

# Opset 18 is the lowest opset the default (dynamo-based) exporter targets, and
# is fully supported by ONNX Runtime 1.32 and its quantiser.
DEFAULT_OPSET = 18
INPUT_NAMES = ("input_ids", "attention_mask")
OUTPUT_NAME = "logits"
CPU_PROVIDER = "CPUExecutionProvider"

# Required agreement between the ONNX FP32 and PyTorch FP32 logits.
FP32_TOLERANCE = 1e-3


class _LogitsOnly(nn.Module):
    """Wrap a Hugging Face classifier so it takes positional tensors and returns only logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx(model: nn.Module, path: str | Path, opset: int = DEFAULT_OPSET) -> Path:
    """Export the FP32 classifier to a single .onnx file with dynamic batch and sequence axes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Example inputs only fix dtypes; batch 2 and length 16 are made dynamic below.
    # Batch 2 rather than 1 stops the tracer treating the batch size as a constant.
    input_ids = torch.ones((2, 16), dtype=torch.long)
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    batch = torch.export.Dim("batch")
    sequence = torch.export.Dim("sequence", max=4096)
    with warnings.catch_warnings():
        # Both inputs share the same Dim objects on purpose, which this warns about.
        warnings.filterwarnings("ignore", message=".*shares the same shape constraints.*")
        torch.onnx.export(
            _LogitsOnly(model).eval(),
            (input_ids, attention_mask),
            str(path),
            input_names=list(INPUT_NAMES),
            output_names=[OUTPUT_NAME],
            dynamic_shapes={
                "input_ids": {0: batch, 1: sequence},
                "attention_mask": {0: batch, 1: sequence},
            },
            opset_version=opset,
            dynamo=True,
            # Keep the weights inside the .onnx file (the model is far below 2 GB),
            # so each variant is one file and its size on disk is that file's size.
            external_data=False,
            # The progress messages include emoji that a Windows cp1252 console cannot print.
            verbose=False,
        )
    return path


def preprocess_for_quantization(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Run ONNX Runtime's recommended pre-processing before quantisation.

    quant_pre_process does symbolic shape inference, graph optimisation (for
    example fusing the operations of each LayerNorm and GELU into single
    nodes) and ONNX shape inference. The result is still a 32-bit model.

    auto_merge=True is needed: on the graph from the dynamo exporter, symbolic
    shape inference otherwise stops with "Incomplete symbolic shape inference".
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(str(fp32_path), str(out_path), auto_merge=True)
    return out_path


def quantize_onnx_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    op_types: Sequence[str] | None = None,
    preprocess: bool = True,
) -> Path:
    """Dynamically quantise the weights of an ONNX model to signed 8-bit integers.

    ``op_types=None`` keeps ONNX Runtime's default, which quantises every
    supported operation, including the word-embedding lookup (Gather).
    ``op_types=MATMUL_ONLY`` quantises only the MatMuls with weights, i.e.
    the Linear layers, matching PyTorch's quantize_dynamic on nn.Linear.
    With ``preprocess`` (the default), the model is first pre-processed as
    ONNX Runtime's documentation recommends; the intermediate file is
    deleted afterwards.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(fp32_path)
        if preprocess:
            source = preprocess_for_quantization(source, Path(tmp) / "preprocessed.onnx")
        quantize_dynamic(
            str(source),
            str(int8_path),
            op_types_to_quantize=list(op_types) if op_types is not None else None,
            weight_type=QuantType.QInt8,
        )
    return int8_path


def onnx_size_on_disk_bytes(path: str | Path) -> int:
    """Size of an .onnx file plus its external-data file, if it has one."""
    path = Path(path)
    size = path.stat().st_size
    external = path.with_name(path.name + ".data")
    if external.exists():
        size += external.stat().st_size
    return size


def make_session(path: str | Path, threads: int | None = None):
    """Create an ONNX Runtime inference session on the CPU execution provider.

    ``threads`` sets the intra-op thread count; None keeps ONNX Runtime's default.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=[CPU_PROVIDER])
    if session.get_providers() != [CPU_PROVIDER]:
        raise RuntimeError(f"expected only {CPU_PROVIDER}, got {session.get_providers()}")
    return session


@dataclass(frozen=True)
class _Output:
    logits: torch.Tensor


class OnnxClassifier:
    """Call an ONNX Runtime session like a Hugging Face model: ``model(**encodings).logits``.

    This lets qbench.evaluate.predict run every variant through the same code.
    """

    def __init__(self, session):
        self.session = session

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> _Output:
        # The tokenizer also returns token_type_ids. DistilBERT has no segment
        # embeddings, so the PyTorch model ignores them and the exported graph
        # has no such input: they are accepted here and ignored the same way.
        feeds = {
            "input_ids": input_ids.numpy().astype(np.int64, copy=False),
            "attention_mask": attention_mask.numpy().astype(np.int64, copy=False),
        }
        (logits,) = self.session.run([OUTPUT_NAME], feeds)
        return _Output(logits=torch.from_numpy(logits))


def logits_of(model, encodings: Mapping[str, torch.Tensor]) -> np.ndarray:
    """Logits of a PyTorch model or OnnxClassifier on ``encodings``, as a NumPy array."""
    with torch.inference_mode():
        out = model(input_ids=encodings["input_ids"], attention_mask=encodings["attention_mask"])
    return out.logits.detach().numpy()


def max_abs_logit_diff(model_a, model_b, encodings: Mapping[str, torch.Tensor]) -> float:
    """Largest absolute difference between the logits of two models on the same inputs."""
    a = logits_of(model_a, encodings)
    b = logits_of(model_b, encodings)
    if a.shape != b.shape:
        raise ValueError(f"logit shapes differ: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b)))


class OnnxMismatchError(RuntimeError):
    """The ONNX FP32 model's logits differ from PyTorch's by more than the tolerance."""


def check_fp32_match(
    torch_model: nn.Module,
    onnx_path: str | Path,
    encodings: Mapping[str, torch.Tensor],
    tolerance: float = FP32_TOLERANCE,
) -> float:
    """Return the max absolute logit difference; raise OnnxMismatchError if it is not below ``tolerance``."""
    diff = max_abs_logit_diff(torch_model, OnnxClassifier(make_session(onnx_path)), encodings)
    if not diff < tolerance:  # also catches NaN
        raise OnnxMismatchError(
            f"ONNX FP32 logits differ from PyTorch FP32 by {diff:.3g}, "
            f"which is not below the tolerance {tolerance:g}"
        )
    return diff
