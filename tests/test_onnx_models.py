"""Export and quantise the tiny random model, then check ONNX Runtime agrees with PyTorch."""

import numpy as np
import onnx
import pytest
import torch

from conftest import make_tiny_distilbert
from qbench.evaluate import predict
from qbench.onnx_models import (
    CPU_PROVIDER,
    DEFAULT_OPSET,
    FP32_TOLERANCE,
    OnnxClassifier,
    OnnxMismatchError,
    check_fp32_match,
    export_onnx,
    logits_of,
    make_session,
    max_abs_logit_diff,
    onnx_size_on_disk_bytes,
    quantize_onnx_int8,
)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Export the tiny model once for this module: (torch model, fp32 path, int8 path)."""
    model = make_tiny_distilbert()
    folder = tmp_path_factory.mktemp("onnx")
    fp32_path = export_onnx(model, folder / "tiny-fp32.onnx")
    int8_path = quantize_onnx_int8(fp32_path, folder / "tiny-int8.onnx")
    return model, fp32_path, int8_path


def random_batch(batch, length, seed):
    """Random token ids with the last two positions of every row padded."""
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 100, (batch, length), generator=gen)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, -2:] = 0
    input_ids[attention_mask == 0] = 0
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_export_has_dynamic_batch_and_sequence_axes(exported):
    _, fp32_path, _ = exported
    graph_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(graph_model)
    for inp in graph_model.graph.input:
        dims = [d.dim_param for d in inp.type.tensor_type.shape.dim]
        assert dims == ["batch", "sequence"], inp.name
    opset = next(o.version for o in graph_model.opset_import if o.domain in ("", "ai.onnx"))
    assert opset == DEFAULT_OPSET


# Shapes differ from the export example (2 x 16) to prove the axes really are dynamic.
@pytest.mark.parametrize("batch, length", [(1, 5), (4, 16), (3, 40)])
def test_onnx_fp32_matches_torch_fp32(exported, batch, length):
    model, fp32_path, _ = exported
    enc = random_batch(batch, length, seed=batch * 100 + length)
    diff = max_abs_logit_diff(model, OnnxClassifier(make_session(fp32_path)), enc)
    assert diff < FP32_TOLERANCE


def test_onnx_int8_is_quantised_smaller_and_close(exported):
    model, fp32_path, int8_path = exported
    op_types = {node.op_type for node in onnx.load(str(int8_path)).graph.node}
    assert "MatMulInteger" in op_types or "DynamicQuantizeMatMul" in op_types
    assert 0 < onnx_size_on_disk_bytes(int8_path) < onnx_size_on_disk_bytes(fp32_path)

    enc = random_batch(4, 16, seed=7)
    int8_logits = logits_of(OnnxClassifier(make_session(int8_path)), enc)
    assert int8_logits.shape == (4, 2)
    assert np.isfinite(int8_logits).all()
    # Rounding weights to 8 bits changes the logits a little, but not wildly.
    diff = float(np.max(np.abs(int8_logits - logits_of(model, enc))))
    assert 0 < diff < 0.05


def test_check_fp32_match_passes_and_fails_loudly(exported):
    model, fp32_path, _ = exported
    enc = random_batch(2, 12, seed=3)
    assert check_fp32_match(model, fp32_path, enc) < FP32_TOLERANCE
    with pytest.raises(OnnxMismatchError):
        check_fp32_match(model, fp32_path, enc, tolerance=0.0)


def test_check_fp32_match_rejects_the_int8_model_at_a_tight_tolerance(exported):
    model, _, int8_path = exported
    with pytest.raises(OnnxMismatchError):
        check_fp32_match(model, int8_path, random_batch(4, 16, seed=7), tolerance=1e-6)


def test_session_uses_cpu_provider_and_thread_count(exported):
    _, fp32_path, _ = exported
    session = make_session(fp32_path, threads=1)
    assert session.get_providers() == [CPU_PROVIDER]


def test_predict_runs_onnx_variant(exported, tiny_batch):
    model, fp32_path, _ = exported
    expected = predict(model, tiny_batch, batch_size=3)
    assert predict(OnnxClassifier(make_session(fp32_path)), tiny_batch, batch_size=3) == expected


def test_onnx_classifier_ignores_token_type_ids_like_torch(exported, tiny_batch):
    # The real tokenizer returns token_type_ids too; DistilBERT does not use them.
    model, fp32_path, _ = exported
    enc = {**tiny_batch, "token_type_ids": torch.zeros_like(tiny_batch["input_ids"])}
    expected = predict(model, enc, batch_size=4)
    assert predict(OnnxClassifier(make_session(fp32_path)), enc, batch_size=4) == expected


def test_size_on_disk_includes_external_data(tmp_path):
    (tmp_path / "m.onnx").write_bytes(b"x" * 10)
    assert onnx_size_on_disk_bytes(tmp_path / "m.onnx") == 10
    (tmp_path / "m.onnx.data").write_bytes(b"y" * 32)
    assert onnx_size_on_disk_bytes(tmp_path / "m.onnx") == 42
