"""qbench: CPU benchmark of 8-bit dynamic quantisation on DistilBERT."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Keep the Hugging Face model and dataset cache inside the project, in a
# folder that is git-ignored. This must run before transformers or datasets is
# imported. An HF_HOME set by the user takes precedence.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "hf_cache"))

__version__ = "0.1.0"
