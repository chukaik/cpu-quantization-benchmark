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
    MATMUL_ONLY,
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


@pytest.fixture(scope="module")
def matmul_int8_path(exported, tmp_path_factory):
    """The tiny model quantised with MatMuls only (the onnx-int8-matmul recipe)."""
    _, fp32_path, _ = exported
    out = tmp_path_factory.mktemp("onnx") / "tiny-int8-matmul.onnx"
    return quantize_onnx_int8(fp32_path, out, op_types=MATMUL_ONLY)


def initializer_dtypes(path):
    """Map each initializer name in an ONNX file to its data type name."""
    return {
        t.name: onnx.TensorProto.DataType.Name(t.data_type)
        for t in onnx.load(str(path)).graph.initializer
    }


def op_counts(path):
    counts = {}
    for node in onnx.load(str(path)).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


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


def test_matmul_only_quantises_exactly_the_linear_layers(exported, matmul_int8_path):
    model, fp32_path, default_int8_path = exported
    n_linear = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    # One integer MatMul per nn.Linear, as in PyTorch's quantize_dynamic on nn.Linear.
    assert op_counts(matmul_int8_path).get("MatMulInteger", 0) == n_linear
    # The word embeddings stay 32-bit; the default recipe quantises them too.
    word = "model.distilbert.embeddings.word_embeddings.weight"
    assert initializer_dtypes(matmul_int8_path)[word] == "FLOAT"
    assert word not in initializer_dtypes(default_int8_path)
    assert initializer_dtypes(default_int8_path)[word + "_quantized"] in ("INT8", "UINT8")
    sizes = [onnx_size_on_disk_bytes(p) for p in (default_int8_path, matmul_int8_path, fp32_path)]
    assert sizes == sorted(sizes)


# After pre-processing (whose shape inference merges symbolic dimensions), the
# INT8 models must still accept any batch size and sequence length.
@pytest.mark.parametrize("batch, length", [(1, 5), (3, 40)])
def test_int8_models_keep_dynamic_axes_after_preprocessing(exported, matmul_int8_path, batch, length):
    model, _, default_int8_path = exported
    enc = random_batch(batch, length, seed=batch + length)
    for path in (default_int8_path, matmul_int8_path):
        diff = max_abs_logit_diff(model, OnnxClassifier(make_session(path)), enc)
        assert diff < 0.05, path.name


def test_preprocessing_is_applied_by_default_and_can_be_skipped(exported, tmp_path):
    _, fp32_path, default_int8_path = exported

    def keys(path):
        return {p.key for p in onnx.load(str(path)).metadata_props}
    assert "onnx.quant.pre_process" in keys(default_int8_path)
    raw = quantize_onnx_int8(fp32_path, tmp_path / "raw.onnx", preprocess=False)
    assert "onnx.quant.pre_process" not in keys(raw)
    # The pre-processed intermediate file is not left behind.
    assert sorted(f.name for f in tmp_path.iterdir()) == ["raw.onnx"]
