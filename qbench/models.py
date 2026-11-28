"""Building the four model variants (not yet implemented).

Planned contents, per docs/SPEC.md:
1. PyTorch FP32.
2. PyTorch with dynamic INT8 quantisation of the Linear layers.
3. ONNX Runtime FP32, exported with dynamic batch and sequence dimensions.
4. ONNX Runtime with dynamic INT8 quantisation.
"""

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
