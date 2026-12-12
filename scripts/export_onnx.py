"""Export the FP32 model to ONNX, build the two INT8 ONNX models, and check FP32 correctness.

Usage (from the repository root):
    python scripts/export_onnx.py

Writes to onnx_models/ (git-ignored):
    model-fp32.onnx         onnx-fp32
    model-int8.onnx         onnx-int8: ONNX Runtime's default operations (includes embeddings)
    model-int8-matmul.onnx  onnx-int8-matmul: MatMuls (Linear layers) only, like torch-int8

Both INT8 models are pre-processed first, as ONNX Runtime recommends
(--no-preprocess skips this, for comparison).

Then compares ONNX FP32 with PyTorch FP32 logits on the first 50 SST-2
validation sentences, and exits with status 1 if the maximum absolute
difference is not below 1e-3 (docs/SPEC.md, "Correctness check"). The INT8
differences are reported for information only.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from qbench.data import load_sst2_validation, tokenize  # noqa: E402
from qbench.models import MODEL_NAME, load_fp32_model, load_tokenizer  # noqa: E402
from qbench.onnx_models import (  # noqa: E402
    DEFAULT_OPSET,
    FP32_TOLERANCE,
    MATMUL_ONLY,
    ONNX_DIR,
    ONNX_FILES,
    OnnxClassifier,
    OnnxMismatchError,
    check_fp32_match,
    export_onnx,
    logits_of,
    make_session,
    onnx_size_on_disk_bytes,
    quantize_onnx_int8,
)

N_CHECK_SENTENCES = 50
INT8_OP_TYPES = {"onnx-int8": None, "onnx-int8-matmul": MATMUL_ONLY}


def _rel(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="quantise the raw export, skipping ONNX Runtime's pre-processing",
    )
    args = parser.parse_args(argv)
    paths = {name: args.out_dir / filename for name, filename in ONNX_FILES.items()}
    model = load_fp32_model()

    start = time.perf_counter()
    export_onnx(model, paths["onnx-fp32"], opset=args.opset)
    print(f"exported {MODEL_NAME} (opset {args.opset}) in {time.perf_counter() - start:.1f} s")
    print(f"  {_rel(paths['onnx-fp32'])}  {onnx_size_on_disk_bytes(paths['onnx-fp32']) / 1e6:6.1f} MB")

    preprocess = not args.no_preprocess
    for name, op_types in INT8_OP_TYPES.items():
        start = time.perf_counter()
        quantize_onnx_int8(paths["onnx-fp32"], paths[name], op_types=op_types, preprocess=preprocess)
        ops = "default operations" if op_types is None else "+".join(op_types) + " only"
        print(
            f"{name}: {ops}, {'with' if preprocess else 'without'} pre-processing, "
            f"{time.perf_counter() - start:.1f} s"
        )
        print(f"  {_rel(paths[name])}  {onnx_size_on_disk_bytes(paths[name]) / 1e6:6.1f} MB")

    # Correctness check on the first 50 validation sentences, padded to 128 tokens.
    examples = load_sst2_validation()
    sentences = examples.sentences[:N_CHECK_SENTENCES]
    encodings = tokenize(load_tokenizer(), sentences)
    print(f"correctness check on {N_CHECK_SENTENCES} validation sentences:")
    try:
        diff = check_fp32_match(model, paths["onnx-fp32"], encodings, tolerance=FP32_TOLERANCE)
    except OnnxMismatchError as err:
        print(f"  FAILED: {err}", file=sys.stderr)
        return 1
    print(f"  onnx-fp32 vs torch-fp32: max |logit difference| = {diff:.2e}  (< {FP32_TOLERANCE:g}: OK)")

    # For information only: INT8 is expected to differ more, so it has no threshold.
    fp32_logits = logits_of(model, encodings)
    fp32_labels = fp32_logits.argmax(-1)
    for name in INT8_OP_TYPES:
        int8_logits = logits_of(OnnxClassifier(make_session(paths[name])), encodings)
        per_sentence = np.abs(int8_logits - fp32_logits).max(-1)
        worst = int(per_sentence.argmax())
        int8_labels = int8_logits.argmax(-1)
        flips = int((int8_labels != fp32_labels).sum())
        print(
            f"  {name} vs torch-fp32: max |logit difference| = {per_sentence[worst]:.2e} "
            f"(information only); labels differ on {flips}/{N_CHECK_SENTENCES} sentences"
        )
        print(
            f"    largest difference on sentence {worst}: FP32 logits {np.round(fp32_logits[worst], 3)} "
            f"-> label {fp32_labels[worst]}; INT8 logits {np.round(int8_logits[worst], 3)} "
            f"-> label {int8_labels[worst]}; gold label {examples.labels[worst]}"
        )
        print(f"    {sentences[worst]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
