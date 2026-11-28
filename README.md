# CPU quantisation benchmark

> Work in progress. No results yet. Every number in this README will be produced by one script (see [Reproducing](#reproducing)).

## Overview

A CPU benchmark of 8-bit dynamic quantisation on a DistilBERT sentiment classifier, comparing PyTorch and ONNX Runtime. The full plan is in [docs/SPEC.md](docs/SPEC.md).

## Question

How much faster and smaller does a transformer text classifier become on a laptop CPU with 8-bit dynamic quantisation, and what accuracy does it lose?

## Method

_To be written._ Four variants (PyTorch FP32, PyTorch dynamic INT8, ONNX Runtime FP32, ONNX Runtime dynamic INT8) of `distilbert-base-uncased-finetuned-sst-2-english`, evaluated on the 872-sentence SST-2 validation set.

## Results

_No results yet._

## Reproducing

Windows, Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

The model and dataset are cached in `hf_cache/`, which is not committed. The benchmark script is still to be written.

## Limitations

_To be written._

## References

- Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
- Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", 2019.
- ONNX Runtime documentation, "Quantize ONNX models": https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
