# SPDX-License-Identifier: Apache-2.0
"""Lab (AS1) Humming hooks, installed from the vllm.utils.humming facade before Humming's first use.

1. Stable JIT cache keys (2026-11-21). Humming keys each compiled kernel (~/.humming/cache/<md5>) on a signature with
   the compiler flags (incl. ``-I<venv>/.../humming/include``) and {absolute .cuh path: mtime}. Both change with every
   new virtualenv (the AS1 deploy watcher builds one per fork merge), so every deploy recompiled every kernel. Fix: hash
   header *contents* (relative paths) and replace install paths by fixed tokens before hashing. Any change to a header,
   the kernel code, the flags or NVRTC/NVCC still gives a new key. Opt out: LAB_HUMMING_STABLE_CACHE=0.
2. Codebook weights (2026-11-22). vllm/lab_humming_include/ holds override copies of humming/datatype/{dtypes,
   dequant,dequant_single}.cuh adding Iq4nlType (exact llama.cpp IQ4_NL levels) and Iq4nl7Type (levels / 2, 7-bit),
   both UInt4 layout with table dequant (__byte_perm, llama.cpp get_int_from_table_16 pattern); prepended to the NVRTC
   include path; Python dtypes "iq4nl" / "iq4nl7" registered. Compressed-tensors checkpoints mark such layers with
   weights.observer "lab_iq4nl" / "lab_iq4nl7" (tools/as1/q_rtn.py rule bits "lut" / "lut7").
3. IQ4_XS header scales (Alex_C.T 2026-12-13): scale dtype "alexct_iq4xs_hdr", see _lab_humming_iq4xs.py.
"""

import dataclasses
import functools
import glob
import hashlib
import os
import types

_installed = False
LAB_INC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lab_humming_include")


def _register_codebook_dtypes() -> None:
    """Python dtypes for the lab codebook weight types (C++ classes in lab_humming_include/humming/datatype/dtypes.cuh):
    "iq4nl" = exact llama.cpp IQ4_NL levels (Iq4nlType), "iq4nl7" = levels / 2 rounded to 7 bits (Iq4nl7Type)."""
    import humming.dtypes as hd

    if getattr(hd, "iq4nl", None) is not None:
        return

    def make(name, cpp, uid):
        @dataclasses.dataclass(kw_only=True, repr=False)
        class LutType(hd.IntegerType):
            __hash__ = hd.DataType.__hash__

            def to_str(self):
                return name

            def to_cpp_str(self):
                return cpp

            def id(self):
                return uid

        return LutType(is_signed=False, num_bits=4)

    books = {"iq4nl": make("iq4nl", "Iq4nlType", int(3 * 1e7 + 4 * 1e4 + 8)),
             "iq4nl7": make("iq4nl7", "Iq4nl7Type", int(3 * 1e7 + 4 * 1e4 + 7))}

    @dataclasses.dataclass(kw_only=True, repr=False)
    class AlexCTBin1(hd.IntegerType):  # Alex_C.T 1-bit sign-binary (+-1) weights, C++ AlexCT_Bin1Type
        __hash__ = hd.DataType.__hash__

        def to_str(self):
            return "alexct_bin1"

        def to_cpp_str(self):
            return "AlexCT_Bin1Type"

        def id(self):
            return int(3 * 1e7 + 1 * 1e4 + 1)

    books["alexct_bin1"] = AlexCTBin1(is_signed=False, num_bits=1)
    for k, v in books.items():
        setattr(hd, k, v)
    for cls in (hd.DataType, hd.IntegerType):
        orig = cls.__dict__["from_str"].__func__

        def from_str(c, s, _orig=orig):
            if isinstance(s, str) and s.lower() in books:
                return books[s.lower()]
            return _orig(c, s)

        cls.from_str = classmethod(from_str)


def _force_float_scales_for_codebooks() -> None:
    """Alex_C.T (2026-12-12, Humming 0.1.20): LayerConfig defaults INT8/INT4-activation group-scale layers to
    use_int_weight_scale (int16 scales vs layer max / 1024, int32 accumulation) - sized for |w| <= 8. Codebook levels
    reach 127, so iq4nl / iq4nl7 layers keep float group scales (per-group int32 -> float promotion)."""
    try:
        from humming.config import config as hcfg
    except Exception:
        return
    cls = hcfg.LayerConfig
    if getattr(cls, "_alexct_codebook_scales", False) or "use_int_weight_scale" not in {
            f.name for f in dataclasses.fields(cls)}:
        return
    orig = cls.__post_init__

    def __post_init__(self, _orig=orig):
        if str(self.b_dtype).lower() in ("iq4nl", "iq4nl7") and self.use_int_weight_scale is None:
            self.use_int_weight_scale = False
        _orig(self)

    cls.__post_init__ = __post_init__
    cls._alexct_codebook_scales = True


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True
    try:
        import humming.jit.compiler as hc
    except Exception:  # humming missing or layout changed: keep upstream behaviour
        return
    comp = hc.Compiler
    inc = os.path.abspath(comp.humming_include_dir())
    has_lab = os.path.isdir(LAB_INC)
    if has_lab:
        comp.include_dirs = staticmethod(lambda: [LAB_INC, inc])
        _register_codebook_dtypes()
        _force_float_scales_for_codebooks()
        from vllm.utils import _lab_humming_iq4xs, _lab_humming_sm86

        _lab_humming_sm86.install()
        _lab_humming_iq4xs.install()
    if os.environ.get("LAB_HUMMING_STABLE_CACHE", "1") == "0":
        return

    @functools.lru_cache(maxsize=1)
    def _content_key() -> str:
        md5 = hashlib.md5()
        for tag, root in (("humming", inc), ("lab", LAB_INC if has_lab else None)):
            if root is None:
                continue
            for fn in sorted(glob.glob(os.path.join(root, "**", "*.cuh"), recursive=True)):
                md5.update((tag + ":" + os.path.relpath(fn, root)).encode())
                with open(fn, "rb") as f:
                    md5.update(f.read())
        return "cuh-content:" + md5.hexdigest()

    comp.cuh_last_update_time = staticmethod(_content_key)

    real = hc.jit_utils

    def _hash_to_hex(s: str) -> str:
        return real.hash_to_hex(s.replace(LAB_INC, "<lab-include>").replace(inc, "<humming-include>"))

    proxy = types.ModuleType(real.__name__)
    proxy.__dict__.update(real.__dict__)
    proxy.hash_to_hex = _hash_to_hex
    hc.jit_utils = proxy  # only compiler.py's compile() sees the normalising hash
