"""Shim: iq4_ggml.py moved to tools/alexct_quant/iq4_ggml.py (Claude Duet, 2026-12-13), the model-agnostic quantizer
core shared by the vLLM builder and the llama.cpp writer. This module is that module (same object), so existing
`import iq4_ggml` lines, private names included, keep working."""

import importlib
import sys
from pathlib import Path

_core = Path(__file__).resolve().parents[2]          # tools/
if not (_core / "alexct_quant" / "iq4_ggml.py").is_file():
    raise ImportError(f"iq4_ggml moved to tools/alexct_quant/; not found under {_core} (run from a repo checkout)")
if str(_core) not in sys.path:
    sys.path.insert(0, str(_core))
sys.modules[__name__] = importlib.import_module("alexct_quant.iq4_ggml")
