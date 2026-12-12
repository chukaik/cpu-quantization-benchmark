"""Export the FP32 model to ONNX, build the INT8 ONNX model, and check FP32 correctness.

Usage (from the repository root):
    python scripts/export_onnx.py

Writes onnx_models/model-fp32.onnx and onnx_models/model-int8.onnx (git-ignored),
then compares ONNX FP32 with PyTorch FP32 logits on the first 50 SST-2 validation
sentences. Exits with status 1 if the maximum absolute difference is not below
1e-3 (docs/SPEC.md, "Correctness check").
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qbench.data import load_sst2_validation, tokenize  # noqa: E402
from qbench.models import MODEL_NAME, load_fp32_model, load_tokenizer  # noqa: E402
from qbench.onnx_models import (  # noqa: E402
    DEFAULT_OPSET,
    FP32_FILENAME,
    FP32_TOLERANCE,
    INT8_FILENAME,
    ONNX_DIR,
    OnnxClassifier,
    OnnxMismatchError,
    check_fp32_match,
    export_onnx,
    make_session,
    max_abs_logit_diff,
    onnx_size_on_disk_bytes,
    quantize_onnx_int8,
)

N_CHECK_SENTENCES = 50


def _rel(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    args = parser.parse_args(argv)

    fp32_path = args.out_dir / FP32_FILENAME
    int8_path = args.out_dir / INT8_FILENAME
    model = load_fp32_model()

    start = time.perf_counter()
    export_onnx(model, fp32_path, opset=args.opset)
    print(f"exported {MODEL_NAME} (opset {args.opset}) in {time.perf_counter() - start:.1f} s")
    print(f"  {_rel(fp32_path)}  {onnx_size_on_disk_bytes(fp32_path) / 1e6:6.1f} MB")

    start = time.perf_counter()
    quantize_onnx_int8(fp32_path, int8_path)
    print(f"quantised to INT8 in {time.perf_counter() - start:.1f} s")
    print(f"  {_rel(int8_path)}  {onnx_size_on_disk_bytes(int8_path) / 1e6:6.1f} MB")

    # Correctness check on the first 50 validation sentences, padded to 128 tokens.
    examples = load_sst2_validation()
    encodings = tokenize(load_tokenizer(), examples.sentences[:N_CHECK_SENTENCES])
    print(f"correctness check on {N_CHECK_SENTENCES} validation sentences:")
    try:
        diff = check_fp32_match(model, fp32_path, encodings, tolerance=FP32_TOLERANCE)
    except OnnxMismatchError as err:
        print(f"  FAILED: {err}", file=sys.stderr)
        return 1
    print(f"  onnx-fp32 vs torch-fp32: max |logit difference| = {diff:.2e}  (< {FP32_TOLERANCE:g}: OK)")

    # For information only: INT8 is expected to differ more, so it has no threshold.
    int8_diff = max_abs_logit_diff(model, OnnxClassifier(make_session(int8_path)), encodings)
    print(f"  onnx-int8 vs torch-fp32: max |logit difference| = {int8_diff:.2e}  (information only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
