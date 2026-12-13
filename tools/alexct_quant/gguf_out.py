"""gguf_out.py (Claude Duet, 2026-12-13): write GPTQ results as llama.cpp-native IQ4_NL / IQ4_XS blocks.

Takes a source GGUF (any quantization, e.g. the imatrix IQ4_XS GGUF already in use), replaces the named expert
tensors with new blocks and copies everything else byte for byte: every metadata key (types kept), the alignment,
the tensor order and all other tensors. The result loads in llama.cpp like the source.

  ggml_blocks(result, 'IQ4_XS' | 'IQ4_NL') -> uint8 [E, N, row bytes] in ggml's block_iq4_xs / block_iq4_nl layout
  write_gguf(src, dst, {tensor name: Replacement}) streams the file; replacements are produced one tensor at a time

Expert tensors in a GGUF are 3-D: ne = [K, N, E] (numpy byte shape [E, N, row bytes]); a fused
blk.L.ffn_gate_up_exps holds each expert's gate rows first, then its up rows (llama-graph.cpp build_moe_ffn).
tests/test_gguf_out.py checks the blocks against ggml's own dequantize_row_iq4_xs / _iq4_nl (C, compiled there)."""

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import iq4_ggml as g

BLOCK_BYTES = {"IQ4_NL": (18, 32), "IQ4_XS": (136, 256)}


def ggml_blocks(result, qtype):
    """gptq.Result (ggml-nl for IQ4_NL, ggml-xs for IQ4_XS; or any chooser written in fp16 for IQ4_NL) -> blocks."""
    import torch
    E, N, K = result.idx.shape
    idx = result.idx.reshape(E * N, K).long()
    if qtype == "IQ4_XS":
        if result.ls is None:
            raise ValueError("IQ4_XS needs the ggml-xs chooser (super-block d + 6-bit sub-scales)")
        q = {"idx": idx, "dh": result.dh.reshape(E * N, -1), "ls": result.ls.reshape(E * N, K // 256, 8)}
        out = g.pack_iq4_xs(q)
    elif qtype == "IQ4_NL":
        dh = result.dh if result.dh is not None and result.dh.shape[-1] == K // 32 else None
        if dh is None:
            s16 = result.scale.to(torch.float16)
            if not torch.equal(s16.float(), result.scale):
                raise ValueError("IQ4_NL stores an fp16 scale per 32: quantize with scale format fp16 (own/ggml-nl)")
            dh = s16
        out = g.pack_iq4_nl({"idx": idx, "dh": dh.reshape(E * N, -1)})
    else:
        raise ValueError(qtype)
    return out.numpy().reshape(E, N, -1)


@dataclass
class Replacement:
    qtype: str                                  # IQ4_NL | IQ4_XS
    produce: Callable[[], np.ndarray]           # -> uint8 [E, N, row bytes]


def _logical_shape(byte_shape, qtype):
    bpb, wpb = BLOCK_BYTES[qtype]
    *lead, rb = byte_shape
    if rb % bpb:
        raise ValueError(f"row of {rb} bytes is not whole {qtype} blocks")
    return [*lead, rb // bpb * wpb]


def write_gguf(src, dst, replace, extra_kv=None, progress=print):
    """Copy src to dst with the tensors in `replace` swapped. extra_kv: {key: str} provenance strings to add.
    Every replacement must keep the source tensor's logical shape; its type may change (e.g. Q4_K -> IQ4_XS)."""
    import gguf

    reader = gguf.GGUFReader(str(src))
    names = {t.name for t in reader.tensors}
    missing = set(replace) - names
    if missing:
        raise KeyError(f"not in the source GGUF: {sorted(missing)[:5]}")
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    tmp = f"{dst}.partial"
    writer = gguf.GGUFWriter(tmp, arch=arch, endianess=reader.endianess)
    align = reader.fields.get(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = align.contents()
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)
    for k, v in (extra_kv or {}).items():
        if k in reader.fields:
            raise KeyError(f"{k} already in the source GGUF")
        writer.add_string(k, v)
    plan = []
    for t in reader.tensors:
        if t.name in replace:
            r = replace[t.name]
            qt = gguf.GGMLQuantizationType[r.qtype]
            ne = [int(x) for x in t.shape]                       # GGUF order: ne0 = row length
            bpb, wpb = BLOCK_BYTES[r.qtype]
            byte_shape = (*reversed(ne[1:]), ne[0] // wpb * bpb)
            nbytes = int(np.prod(byte_shape))
            writer.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8), nbytes, qt)
            plan.append((t, r, byte_shape))
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            plan.append((t, None, None))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t, r, byte_shape in plan:
        if r is None:
            writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
            continue
        data = np.ascontiguousarray(r.produce(), dtype=np.uint8)
        if data.shape != tuple(byte_shape):
            data = data.reshape(byte_shape)
        if _logical_shape(data.shape, r.qtype) != _logical_shape(byte_shape, r.qtype):
            raise ValueError(f"{t.name}: shape {data.shape} != {byte_shape}")
        writer.write_tensor_data(data)
        if progress:
            progress(f"{t.name}: {r.qtype} written ({data.nbytes / 2**20:.1f} MiB, was {t.tensor_type.name})")
    writer.close()
    os.replace(tmp, dst)


def expert_tensor_names(reader_names, layer):
    """{'gate_up': name} for a fused GGUF, else {'gate': ..., 'up': ..., 'down': ...} (whichever exist)."""
    out = {}
    for key, suffix in (("gate_up", "ffn_gate_up_exps"), ("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"),
                        ("down", "ffn_down_exps")):
        name = f"blk.{layer}.{suffix}.weight"
        if name in reader_names:
            out[key] = name
    return out
