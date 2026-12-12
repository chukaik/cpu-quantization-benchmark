"""Batched prediction and accuracy."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import nn


def predict(model: nn.Module, encodings: Mapping[str, torch.Tensor], batch_size: int = 32) -> list[int]:
    """Return the predicted class (argmax of the logits) for every row of ``encodings``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    n = encodings["input_ids"].shape[0]
    preds: list[int] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = {k: v[start : start + batch_size] for k, v in encodings.items()}
            logits = model(**batch).logits
            preds.extend(logits.argmax(dim=-1).tolist())
    return preds


def accuracy(predictions: Sequence[int], labels: Sequence[int]) -> float:
    """Fraction of predictions equal to their label."""
    if len(predictions) != len(labels):
        raise ValueError(f"{len(predictions)} predictions but {len(labels)} labels")
    if len(labels) == 0:
        raise ValueError("need at least one example")
    correct = sum(int(p) == int(y) for p, y in zip(predictions, labels))
    return correct / len(labels)
