"""Accuracy and size on disk of each variant on the SST-2 validation set.

Usage (from the repository root):
    python scripts/export_onnx.py      # once, to build the two ONNX models
    python scripts/eval_accuracy.py    # all four variants

    python scripts/eval_accuracy.py --variants torch-fp32 onnx-fp32

Prints one line per variant and writes results/accuracy.csv.

Size on disk: for the PyTorch variants, the saved state dict; for the ONNX
variants, the .onnx file (plus its external-data file, if any).
ONNX Runtime sessions use the CPU execution provider.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from qbench.data import load_sst2_validation, tokenize  # noqa: E402
from qbench.evaluate import accuracy, predict  # noqa: E402
from qbench.models import (  # noqa: E402
    MODEL_NAME,
    TORCH_VARIANTS,
    build_variant,
    load_fp32_model,
    load_tokenizer,
    size_on_disk_bytes,
)
from qbench.onnx_models import (  # noqa: E402
    FP32_FILENAME,
    INT8_FILENAME,
    ONNX_DIR,
    ONNX_VARIANTS,
    OnnxClassifier,
    make_session,
    onnx_size_on_disk_bytes,
)

ALL_VARIANTS = TORCH_VARIANTS + ONNX_VARIANTS
ONNX_FILES = {"onnx-fp32": FP32_FILENAME, "onnx-int8": INT8_FILENAME}


def load_variant(name: str, fp32: torch.nn.Module | None, onnx_dir: Path):
    """Return (model, size on disk in bytes) for the variant called ``name``."""
    if name in TORCH_VARIANTS:
        model = build_variant(name, fp32)
        return model, size_on_disk_bytes(model)
    path = onnx_dir / ONNX_FILES[name]
    if not path.exists():
        sys.exit(f"{path} not found: run scripts/export_onnx.py first")
    return OnnxClassifier(make_session(path)), onnx_size_on_disk_bytes(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=list(ALL_VARIANTS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "accuracy.csv")
    args = parser.parse_args(argv)

    examples = load_sst2_validation()
    encodings = tokenize(load_tokenizer(), examples.sentences)
    needs_torch = any(name in TORCH_VARIANTS for name in args.variants)
    fp32 = load_fp32_model() if needs_torch else None
    print(f"{MODEL_NAME}: {len(examples.labels)} sentences, {torch.get_num_threads()} PyTorch threads")

    rows = []
    for name in args.variants:
        model, size = load_variant(name, fp32, args.onnx_dir)
        start = time.perf_counter()
        preds = predict(model, encodings, batch_size=args.batch_size)
        elapsed = time.perf_counter() - start
        acc = accuracy(preds, examples.labels)
        correct = sum(p == y for p, y in zip(preds, examples.labels))
        rows.append(
            {
                "variant": name,
                "accuracy": round(acc, 4),
                "correct": correct,
                "total": len(examples.labels),
                "size_bytes": size,
                "size_mb": round(size / 1e6, 1),
            }
        )
        print(
            f"{name:<12} accuracy {acc:.4f} ({correct}/{len(examples.labels)})  "
            f"size {size / 1e6:6.1f} MB  ({elapsed:.1f} s)"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out}")


if __name__ == "__main__":
    main()
