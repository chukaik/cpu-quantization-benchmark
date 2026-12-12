# CPU quantisation benchmark

> Work in progress. No results yet. Every number in this README will be produced by one script (see [Reproducing](#reproducing)).

## Overview

A CPU benchmark of 8-bit dynamic quantisation on a DistilBERT sentiment classifier, comparing PyTorch and ONNX Runtime. The full plan is in [docs/SPEC.md](docs/SPEC.md).

## Question

How much faster and smaller does a transformer text classifier become on a laptop CPU with 8-bit dynamic quantisation, and what accuracy does it lose?

## Method

_To be written._ Five variants of `distilbert-base-uncased-finetuned-sst-2-english`, evaluated on the 872-sentence SST-2 validation set:

| Variant | What it is |
|---|---|
| `torch-fp32` | PyTorch, 32-bit floats |
| `torch-int8` | PyTorch, dynamic INT8 on the Linear layers |
| `onnx-fp32` | ONNX Runtime, 32-bit, exported with `torch.onnx.export` |
| `onnx-int8` | ONNX Runtime, dynamic INT8 with its default operations (Linear layers and word embeddings) |
| `onnx-int8-matmul` | ONNX Runtime, dynamic INT8 on the Linear layers only, matching `torch-int8` |

Model size is the size of the weights on disk. The tokenizer, which every variant needs as well, adds about 0.7 MB.

## Results

_No results yet._

## Reproducing

Windows, Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

Accuracy and size on disk of all five variants (writes `results/accuracy.csv`):

```powershell
.\.venv\Scripts\python.exe scripts\export_onnx.py     # builds the ONNX models in onnx_models/ and checks them
.\.venv\Scripts\python.exe scripts\eval_accuracy.py
```

The model and dataset are cached in `hf_cache/`, and the ONNX models in `onnx_models/`; neither is committed. The timing script is still to be written.

## Limitations

_To be completed._

- PyTorch INT8 uses `torch.ao.quantization.quantize_dynamic`, which is deprecated in recent PyTorch releases (its successor is the separate torchao library). It still works in the pinned PyTorch 2.15, and its deprecation warnings are silenced.

## References

- Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
- Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", 2019.
- ONNX Runtime documentation, "Quantize ONNX models": https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
