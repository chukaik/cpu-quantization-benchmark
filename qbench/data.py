"""Loading and tokenising the SST-2 validation set.

Per docs/SPEC.md: the 872 labelled sentences from the GLUE SST-2 validation
split, padded and truncated to 128 tokens so every run sees the same shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_LENGTH = 128
DATASET_NAME = "nyu-mll/glue"
DATASET_CONFIG = "sst2"
EXPECTED_SIZE = 872


@dataclass(frozen=True)
class Examples:
    sentences: list[str]
    labels: list[int]  # 0 = negative, 1 = positive


def load_sst2_validation() -> Examples:
    """Load the SST-2 validation split. It is cached under HF_HOME (hf_cache/ by default)."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split="validation")
    examples = Examples(sentences=list(ds["sentence"]), labels=[int(x) for x in ds["label"]])
    if len(examples.labels) != EXPECTED_SIZE:
        raise RuntimeError(f"expected {EXPECTED_SIZE} sentences, got {len(examples.labels)}")
    return examples


def tokenize(tokenizer, sentences: list[str], max_length: int = MAX_LENGTH):
    """Tokenise to PyTorch tensors, padded and truncated to exactly ``max_length`` tokens."""
    return tokenizer(
        sentences,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
