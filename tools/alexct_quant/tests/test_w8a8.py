#!/usr/bin/env python3
"""test_w8a8.py (Claude Duet for Alex_C.T, 2026-12-14): CPU checks of the SmoothQuant W8A8 math the runtime uses
(vllm/model_executor/layers/quantization/utils/alexct_w8a8_math.py, loaded by path: no vLLM import, no GPU).

  1 selection: VLLM_ALEXCT_W8A8 group / alias / -removal / mtp / layer-range / regex rules on real Qwen4, Qwen3.8 and
               vision prefixes; HC mixers, router, gates, GDN b/a, lm_head never selected
  2 identity:  (x / s)(W s)^T == x W^T before rounding; smoothing never changes a BF16 result by more than rounding
  3 benefit:   with a few loud activation channels, smoothed W8A8 error < plain W8A8 error (alpha 0.5)
  4 rounding:  weight / activation codes are within half a step of the stored scale, zero rows are safe, the int8
               GEMM reference is exact
  5 TP:        column-parallel (per-rank s from local rows) and row-parallel (amax slice) shards add up to the TP1
               result; update_amax per rank + merge == one full-K pass
  6 files:     save / load / merge round trip; suffix lookup across wrapper names; outlier report

usage: python tools/alexct_quant/tests/test_w8a8.py   (or pytest)"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "alexct_w8a8_math", REPO / "vllm/model_executor/layers/quantization/utils/alexct_w8a8_math.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["alexct_w8a8_math"] = m
_spec.loader.exec_module(m)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tests_shared import correlated_x  # noqa: E402

LM = "language_model.model.layers"
QWEN4 = {
    f"{LM}.3.self_attn.qkv_proj": "qsa_qkv",
    f"{LM}.3.self_attn.indexer.index_qk_proj": "qsa_qkv",
    f"{LM}.3.self_attn.o_proj": "qsa_o",
    f"{LM}.0.linear_attn.in_proj_qkvz": "gdn_in",
    f"{LM}.0.linear_attn.out_proj": "gdn_out",
    f"{LM}.0.linear_attn.in_proj_ba": None,
    f"{LM}.5.mlp.shared_expert.gate_up_proj": "shared_gate_up",
    f"{LM}.5.mlp.shared_expert.down_proj": "shared_down",
    f"{LM}.5.mlp.shared_expert_gate": None,
    f"{LM}.5.mlp.gate": None,
    f"{LM}.5.ple.kv_proj": "ple",
    f"{LM}.5.attn_hyper_connection.input_mix_weight_down": None,
    "language_model.lm_head": None,
    "visual.blocks.0.attn.qkv": "vision_attn",
    "visual.blocks.11.attn.proj": "vision_attn",
    "visual.blocks.2.mlp.linear_fc1": "vision_mlp",
    "visual.merger.linear_fc2": "vision_merger",
    "visual.deepstack_merger_list.1.linear_fc1": "vision_merger",
    "mtp.layers.0.self_attn.qkv_proj": None,         # MTP off unless "mtp" is in the list
    "mtp.fc_hidden": None,
}


def sel(groups, **kw):
    return m.W8A8Selection.from_strings(groups, **kw)


def test_selection():
    s = sel("all")
    for prefix, want in QWEN4.items():
        assert s.group_of(prefix) == want, (prefix, s.group_of(prefix), want)
    assert sel("1").groups == s.groups and sel("on").groups == s.groups
    assert not sel("").enabled and not sel("0").enabled and not sel("off").enabled
    # dense Qwen3.8 MLP, same rules
    assert s.group_of("model.layers.7.mlp.gate_up_proj") == "dense_mlp"
    assert s.group_of("model.layers.7.mlp.down_proj") == "dense_mlp"
    # aliases and removals
    s = sel("attn,-gdn_out")
    assert s.group_of(f"{LM}.0.linear_attn.in_proj_qkvz") == "gdn_in"
    assert s.group_of(f"{LM}.0.linear_attn.out_proj") is None
    assert s.group_of(f"{LM}.5.ple.kv_proj") is None
    s = sel("all,-qsa_indexer")                       # unfused indexer stays BF16, fused qkv still W8A8
    assert s.group_of(f"{LM}.3.self_attn.indexer.index_qk_proj") is None
    assert s.group_of(f"{LM}.3.self_attn.qkv_proj") == "qsa_qkv"
    s = sel("vision")
    assert s.group_of("visual.blocks.0.attn.qkv") == "vision_attn"
    assert s.group_of(f"{LM}.3.self_attn.o_proj") is None
    # MTP opt-in
    s = sel("all,mtp")
    assert s.group_of("mtp.layers.0.self_attn.qkv_proj") == "qsa_qkv"
    assert s.group_of("mtp.layers.0.mlp.shared_expert.down_proj") == "shared_down"
    assert sel("mtp_fc,mtp").group_of("mtp.fc_hidden") == "mtp_fc"
    # layer ranges filter decoder layers only
    s = sel("all", layers="0-3,10")
    assert s.group_of(f"{LM}.3.self_attn.o_proj") == "qsa_o"
    assert s.group_of(f"{LM}.10.self_attn.o_proj") == "qsa_o"
    assert s.group_of(f"{LM}.4.self_attn.o_proj") is None
    assert s.group_of(f"{LM}.11.self_attn.o_proj") is None
    assert s.group_of("visual.blocks.20.attn.qkv") == "vision_attn"   # visual.blocks.N is not .layers.N
    # regex / exclude escape hatches
    s = sel("", regex=r"\.o_proj$")
    assert s.enabled and s.group_of(f"{LM}.3.self_attn.o_proj") == "regex"
    assert sel("all", exclude=r"\.ple\.").group_of(f"{LM}.5.ple.kv_proj") is None
    # the never-list beats a user regex
    assert sel("", regex="gate").group_of(f"{LM}.5.mlp.gate") is None
    # unknown names fail loudly
    try:
        sel("all,qkv")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown group accepted")
    # alpha
    s = sel("all", alpha="0.6,ple=0.8,vision=0.4")
    assert s.alpha_for("qsa_o") == 0.6 and s.alpha_for("ple") == 0.8 and s.alpha_for("vision_mlp") == 0.4
    assert sel("all").alpha_for("ple") == 0.5
    # environment form
    env = {"VLLM_ALEXCT_W8A8": "shared", "VLLM_ALEXCT_W8A8_LAYERS": "0-1", "VLLM_ALEXCT_W8A8_ALPHA": "0.7"}
    s = m.selection_from_env(env)
    assert s.group_of(f"{LM}.1.mlp.shared_expert.down_proj") == "shared_down"
    assert s.group_of(f"{LM}.2.mlp.shared_expert.down_proj") is None and s.alpha == 0.7


def _loud_case(T=256, N=192, K=512, seed=0):
    x = correlated_x(T, K, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    w = torch.randn(N, K, generator=gen) * 0.02
    return x, w


def test_identity():
    x, w = _loud_case()
    s = m.smoothing_factors(x.abs().amax(0), w, 0.5)
    exact = x.double() @ w.double().t()
    smoothed = (x.double() / s.double()) @ (w.double() * s.double()).t()
    assert torch.allclose(exact, smoothed, rtol=1e-10, atol=1e-10)
    # degenerate channels keep s = 1
    amax = x.abs().amax(0)
    amax[:5] = 0
    w2 = w.clone()
    w2[:, 5:9] = 0
    s2 = m.smoothing_factors(amax, w2, 0.5)
    assert torch.all(s2[:9] == 1)
    assert torch.equal(m.smoothing_factors(amax, w, 0.0)[10:], (1 / w.abs().amax(0))[10:].clamp(1e-5, 1e5))
    for bad in (-0.1, 1.5):
        try:
            m.smoothing_factors(amax, w, bad)
        except ValueError:
            continue
        raise AssertionError("alpha out of range accepted")


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def test_smoothing_helps_outliers():
    x, w = _loud_case(seed=3)
    xh = correlated_x(256, 512, 3, sample_seed=1)            # held-out tokens, same distribution
    ref = xh.double() @ w.double().t()
    plain = _rel(m.w8a8_linear_ref(xh, w, None, 0.5), ref)
    amax = x.abs().amax(0)
    errs = {a: _rel(m.w8a8_linear_ref(xh, w, amax, a), ref) for a in (0.3, 0.5, 0.7)}
    print(f"  W8A8 rel error: plain {plain:.5f}  smoothed " + "  ".join(f"a={a}: {e:.5f}" for a, e in errs.items()))
    assert errs[0.5] < 0.8 * plain, (plain, errs)


def test_rounding():
    gen = torch.Generator().manual_seed(5)
    w = torch.randn(37, 129, generator=gen) * 0.03
    w[4] = 0                                                   # all-zero row
    s = torch.exp(0.5 * torch.randn(129, generator=gen))
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        codes, scale = m.quantize_rows_int8(w.to(torch.bfloat16), s, scale_dtype=dtype, chunk_rows=8)
        assert codes.dtype == torch.int8 and scale.shape == (37, 1) and scale.dtype == dtype
        assert int(codes.abs().max()) <= 127 and torch.all(codes[4] == 0)
        ws = w.to(torch.bfloat16).float() * s
        err = (codes.float() * scale.float() - ws).abs()
        assert torch.all(err <= 0.5 * scale.float() + 1e-7)
    # chunking does not change anything
    a = m.quantize_rows_int8(w, s, chunk_rows=5)
    b = m.quantize_rows_int8(w, s, chunk_rows=4096)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    # activations
    x = torch.randn(9, 129, generator=gen) * 3
    x[2] = 0
    inv = s.reciprocal()
    q, sc = m.smooth_quant_int8_ref(x.to(torch.bfloat16), inv)
    xs = x.to(torch.bfloat16).float() * inv
    assert torch.all(q[2] == 0) and float(sc[2]) == 0
    assert torch.all((q.float() * sc - xs).abs() <= 0.5 * sc + 1e-6)
    assert torch.all(q.abs().amax(1)[[0, 1, 3]] == 127)
    # int8 GEMM reference is exact against integer math
    wc, ws_ = m.quantize_rows_int8(w, s)
    out = m.int8_gemm_ref(q, sc, wc, ws_, torch.float64)
    manual = (q.double() @ wc.double().t()) * sc.double() * ws_.double().t()
    assert torch.allclose(out, manual, rtol=1e-12, atol=0)


def test_tensor_parallel():
    x, w = _loud_case(T=64, N=96, K=256, seed=7)
    amax = x.abs().amax(0)
    full = m.w8a8_linear_ref(x, w, amax, 0.5)
    tp = 2
    # column parallel: each rank owns N/tp rows, reads all K, its own s from its rows
    parts = [m.w8a8_linear_ref(x, w[r * 48:(r + 1) * 48], amax, 0.5) for r in range(tp)]
    col = torch.cat(parts, dim=1)
    ref = x.double() @ w.double().t()
    print(f"  TP2 column-parallel rel error {_rel(col, ref):.5f}  (TP1 {_rel(full, ref):.5f})")
    assert _rel(col, ref) < 1.2 * _rel(full, ref) + 1e-4
    # row parallel: each rank owns K/tp input channels, its amax slice; partial sums add up
    kl = 128
    row = sum(m.w8a8_linear_ref(x[:, r * kl:(r + 1) * kl], w[:, r * kl:(r + 1) * kl],
                                m.shard_amax(amax, 256, kl, r), 0.5).double() for r in range(tp))
    print(f"  TP2 row-parallel rel error {_rel(row, ref):.5f}")
    assert _rel(row, ref) < 1.5 * _rel(full, ref) + 1e-4
    assert torch.equal(m.shard_amax(amax, 256, 256, 1), amax)
    try:
        m.shard_amax(amax, 512, 256, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("size mismatch accepted")
    # recorders: row-parallel ranks fill their slice, column ranks the whole buffer; merge == one pass
    bufs = [torch.zeros(256) for _ in range(tp)]
    for r in range(tp):
        for chunk in x.split(16):
            assert m.update_amax(bufs[r], chunk[:, r * kl:(r + 1) * kl], r) == 16
    merged = m.merge_amax([{"l": b} for b in bufs])["l"]
    assert torch.equal(merged, amax)
    col_buf = torch.zeros(256)
    m.update_amax(col_buf, x.view(4, 16, 256), 1)
    assert torch.equal(col_buf, amax)


def test_files():
    gen = torch.Generator().manual_seed(9)
    a = {f"model.layers.{i}.self_attn.o_proj": torch.rand(64, generator=gen) for i in range(3)}
    b = {k: torch.rand(64, generator=gen) for k in a}
    b["visual.blocks.0.attn.qkv"] = torch.rand(32, generator=gen)
    merged = m.merge_amax([a, b])
    for k in a:
        assert torch.equal(merged[k], torch.maximum(a[k], b[k]))
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/c.safetensors"
        m.save_calib(p, merged, model="tiny", tokens={"x": 3})
        back, meta = m.load_calib(p)
        assert meta["format"] == m.CALIB_FORMAT and meta["model"] == '"tiny"'
        assert set(back) == set(merged) and all(torch.equal(back[k], merged[k]) for k in back)
        from safetensors.torch import save_file
        save_file({"x": torch.zeros(1)}, f"{d}/bad.safetensors")
        try:
            m.load_calib(f"{d}/bad.safetensors")
        except ValueError:
            pass
        else:
            raise AssertionError("foreign file accepted")
    # served under a different wrapper than calibrated, both ways
    t = m.lookup_amax(merged, "language_model.model.layers.1.self_attn.o_proj")
    assert t is merged["model.layers.1.self_attn.o_proj"]
    assert m.lookup_amax({"language_model.visual.blocks.0.attn.qkv": t}, "visual.blocks.0.attn.qkv") is t
    assert m.lookup_amax(merged, "model.layers.11.self_attn.o_proj") is None   # no prefix-number confusion
    r = m.outlier_report(torch.tensor([0.0, 1.0, 1.0, 1.0, 50.0]))
    assert r["ratio"] == 50.0 and r["zero_channels"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
