import pytest
import torch
from torch import nn

from qbench.models import build_variant, quantize_int8, size_on_disk_bytes


def test_int8_logits_have_same_shape(tiny_distilbert, tiny_batch):
    q = quantize_int8(tiny_distilbert)
    with torch.inference_mode():
        fp32 = tiny_distilbert(**tiny_batch).logits
        int8 = q(**tiny_batch).logits
    assert fp32.shape == int8.shape == (4, 2)
    assert torch.isfinite(int8).all()


def test_int8_replaces_every_linear_and_leaves_original_alone(tiny_distilbert):
    n_linear = sum(isinstance(m, nn.Linear) for m in tiny_distilbert.modules())
    q = quantize_int8(tiny_distilbert)
    # The copy has no float Linear layers left; the original keeps all of them.
    assert not any(type(m) is nn.Linear for m in q.modules())
    assert sum(type(m) is nn.Linear for m in tiny_distilbert.modules()) == n_linear


def test_int8_is_smaller_on_disk(tiny_distilbert):
    fp32_size = size_on_disk_bytes(tiny_distilbert)
    int8_size = size_on_disk_bytes(quantize_int8(tiny_distilbert))
    assert 0 < int8_size < fp32_size


def test_size_on_disk_counts_parameters():
    # 1000 float32 weights + 1 bias = 4004 bytes of data, plus a little file overhead.
    size = size_on_disk_bytes(nn.Linear(1000, 1))
    assert 4004 <= size < 4004 + 4096


def test_build_variant(tiny_distilbert):
    assert build_variant("torch-fp32", tiny_distilbert) is tiny_distilbert
    assert build_variant("torch-int8", tiny_distilbert) is not tiny_distilbert
    with pytest.raises(ValueError):
        build_variant("onnx-fp32", tiny_distilbert)
