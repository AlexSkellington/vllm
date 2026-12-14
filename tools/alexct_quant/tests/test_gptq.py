#!/usr/bin/env python3
"""test_gptq.py (Claude Duet, 2026-12-13): CPU checks of alexct_quant's GPTQ-on-codebook.

  1 reduction: with a diagonal H, GPTQ == direct search, bit for bit, for every chooser and scale format
  2 sources:   direct search == the quantizers it claims to be (builder 'own', llama.cpp IQ4_NL / IQ4_XS port)
  3 benefit:   with correlated inputs GPTQ lowers ||X W^T - X W_hat^T|| against the direct search (same scales rule,
               importance = per-channel mean x^2 of the same tokens, i.e. the imatrix)
  4 batching:  experts batched together == one at a time; HessianAccumulator.add == explicit X^T X per expert
  5 in place:  inverse_cholesky (one in-place buffer) == the out-of-place chain, values and layout, incl. a damping
               retry; on CUDA (if present) also on the GPU, with peak memory <= 2 matrices + slack

usage: python tools/alexct_quant/tests/test_gptq.py   (or pytest)"""

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))
from alexct_quant import gptq, iq4  # noqa: E402
from alexct_quant import iq4_ggml as g  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tests_shared import correlated_x, weights  # noqa: E402

CHOOSERS = [("own", "bf16"), ("own", "fp32"), ("own", "fp16"), ("ggml-nl", "bf16"), ("ggml-nl", "fp16"),
            ("ggml-xs", "bf16"), ("ggml-xs", "xs")]


def same(a, b):
    return a is None and b is None or torch.equal(a, b)


def test_diagonal_reduction():
    E, N, K = 3, 24, 512
    W = weights(E, N, K, 1)
    gen = torch.Generator().manual_seed(2)
    imp = torch.exp(2 * torch.randn(E, K, generator=gen)).float()
    imp[0, :7] = 0                                         # zero importance entries
    H = torch.diag_embed(imp.double() * 1000)
    for name, fmt in CHOOSERS:
        ch = iq4.make_chooser(name, fmt)
        rg = gptq.gptq_quantize(W, H, ch, imp=imp, blocksize=256)
        rd = gptq.quantize_direct(W, imp, ch)
        ok = torch.equal(rg.idx, rd.idx) and torch.equal(rg.scale, rd.scale) and same(rg.dh, rd.dh) and same(rg.ls, rd.ls)
        assert ok, (name, fmt)
    print("1 reduction: diagonal H -> GPTQ == direct search, bit-exact for", len(CHOOSERS), "chooser/format pairs")


def test_sources():
    sys.path.insert(0, str(TOOLS / "as1" / "qwen4_builder"))
    import qwen4_iq4nl_ct as ct
    E, N, K = 2, 16, 512
    W = weights(E, N, K, 3)
    imp = torch.exp(torch.randn(E, K)).float()
    own = ct.make_iq4nl_quantizer(torch, 7, 2)
    for e in range(E):
        codes, sc = own(W[e], 4, 32, imp[e])
        r = gptq.quantize_direct(W[e:e + 1], imp[e], iq4.make_chooser("own", "bf16"))
        assert torch.equal(r.idx[0].long(), codes.long() + 8) and torch.equal(r.scale[0], sc.float()), "own"
        q = g.quantize_iq4_nl(W[e], imp[e])
        r = gptq.quantize_direct(W[e:e + 1], imp[e], iq4.make_chooser("ggml-nl", "fp16"))
        assert torch.equal(r.idx[0].long(), q["idx"]) and torch.equal(r.dh[0], q["dh"]), "ggml-nl"
        assert torch.equal(g.pack_iq4_nl({"idx": r.idx[0].long(), "dh": r.dh[0]}), g.pack_iq4_nl(q))
        q = g.quantize_iq4_xs(W[e], imp[e])
        r = gptq.quantize_direct(W[e:e + 1], imp[e], iq4.make_chooser("ggml-xs", "xs"))
        assert torch.equal(r.idx[0].long(), q["idx"]) and torch.equal(r.dh[0], q["dh"]), "ggml-xs"
        assert torch.equal(r.ls[0].view(N, -1, 8), q["ls"]) and torch.equal(r.scale[0], q["scale"]), "ggml-xs ls"
    print("2 sources: direct own == builder make_iq4nl_quantizer; ggml-nl / ggml-xs == llama.cpp port (bytes too)")


def test_gptq_beats_direct():
    E, N, T = 2, 64, 4096
    for K in (512, 2048):
        W = weights(E, N, K, 5)
        acc = gptq.HessianAccumulator(E, K)
        hold = gptq.HessianAccumulator(E, K)
        for e in range(E):
            acc.add_dense(e, correlated_x(T, K, 10 + e))
            hold.add_dense(e, correlated_x(T, K, 10 + e, sample_seed=1))
        imp = acc.importance()
        for name, fmt in (("own", "bf16"), ("ggml-nl", "fp16"), ("ggml-xs", "xs")):
            ch = iq4.make_chooser(name, fmt)
            rd = gptq.quantize_direct(W, imp, ch)
            rg = gptq.gptq_quantize(W, acc.H, ch, damp=0.01, blocksize=256)
            ed, eg = gptq.output_error(W, rd, acc.H), gptq.output_error(W, rg, acc.H)
            hd, hg = gptq.output_error(W, rd, hold.H), gptq.output_error(W, rg, hold.H)
            ratio, hratio = (eg / ed).tolist(), (hg / hd).tolist()
            assert all(r < 0.9 for r in ratio + hratio), (K, name, ratio, hratio)
            print(f"3 benefit K={K} {name:7s}: output error GPTQ / direct = "
                  + ", ".join(f"{r:.3f}" for r in ratio) + "; held-out tokens " + ", ".join(f"{r:.3f}" for r in hratio))


def test_batching_and_accumulator():
    E, N, K, T = 4, 16, 256, 600
    W = weights(E, N, K, 7)
    x = correlated_x(T, K, 8)
    gen = torch.Generator().manual_seed(9)
    ids = torch.stack([torch.randperm(E, generator=gen)[:2] for _ in range(T)])
    acc = gptq.HessianAccumulator(E, K, dtype=torch.float64)
    acc.add(x, ids)
    for e in range(E):
        xe = x[(ids == e).any(-1)].double()
        assert torch.allclose(acc.H[e], xe.t() @ xe, rtol=1e-12, atol=1e-9) and acc.count[e] == xe.shape[0]
    ch = iq4.make_chooser("ggml-xs", "xs")
    rb = gptq.gptq_quantize(W, acc.H, ch)
    for e in range(E):
        r1 = gptq.gptq_quantize(W[e:e + 1], acc.H[e:e + 1], ch)
        assert torch.equal(r1.idx[0], rb.idx[e]) and torch.equal(r1.scale[0], rb.scale[e]), e
    acc.count[1] = 3
    r = gptq.quantize_experts(W, acc.H, acc.count, ch, min_tokens=64, fallback_imp=acc.importance(), batch=2)
    assert r.stats["fallback"].tolist() == [False, True, False, False]
    rd = gptq.quantize_direct(W[1:2], acc.importance()[1:2], ch)
    assert torch.equal(r.idx[1], rd.idx[0]) and torch.equal(r.idx[0], rb.idx[0])
    print("4 batching: batched == per expert; accumulator == X^T X; fallback below min_tokens == direct search")


def _chain(H, damp, dtype=torch.float64, retries=6):
    """The plain out-of-place chain inverse_cholesky must reproduce bit for bit."""
    E, K, _ = H.shape
    used = torch.full((E,), float(damp), dtype=dtype, device=H.device)
    mean = None
    for _ in range(retries):
        Hd = H.to(dtype=dtype, copy=True)
        dd = torch.diagonal(Hd, dim1=-2, dim2=-1)
        if mean is None:
            mean = dd.mean(-1).clamp(min=torch.finfo(dtype).tiny)
        dd += (used * mean).unsqueeze(-1)
        L, info = torch.linalg.cholesky_ex(Hd)
        bad = info != 0
        if not bad.any():
            U, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
            bad = info != 0
            if not bad.any():
                return U, used
        used = torch.where(bad, used * 10, used)
    raise RuntimeError


def test_inplace_cholesky():
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    gen = torch.Generator().manual_seed(5)
    X = correlated_x(4 * 600, 384, 5).reshape(4, 600, 384)
    H = (X.transpose(1, 2) @ X).float()
    H[1, :, 3] = H[1, 3, :] = 0                              # unseen channel
    Q, _ = torch.linalg.qr(torch.randn(384, 384, generator=gen, dtype=torch.float64))
    ev = torch.ones(384, dtype=torch.float64)
    ev[:5] = -0.05                                          # indefinite: damping 0.01 fails, 0.1 passes
    H[2] = (Q * ev) @ Q.t()
    for dev in devs:
        Hd = H.to(dev)
        U0, u0 = _chain(Hd, 0.01)
        U1, u1 = gptq.inverse_cholesky(Hd, 0.01)
        assert torch.equal(U0, U1) and torch.equal(u0, u1) and U0.stride() == U1.stride(), dev
        assert u1[2] > 0.01
        U2, _ = gptq.inverse_cholesky(H, 0.01, device=dev)    # H on the CPU, solve on dev
        assert torch.equal(U1, U2), dev
    if torch.cuda.is_available():
        K = 4096
        Xg = torch.randn(2 * K, K, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
        Hg = (Xg.t() @ Xg).unsqueeze(0).cpu()
        del Xg
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        gptq.inverse_cholesky(Hg, 0.01, device="cuda")
        peak = (torch.cuda.max_memory_allocated() - base) / (K * K * 8)
        assert peak < 2.2, f"peak {peak:.2f} fp64 matrices"
        print(f"5 in place: CUDA peak {peak:.2f} fp64 [K, K] matrices (K={K})")
    print("5 in place: inverse_cholesky == out-of-place chain, bit-exact, on", ", ".join(devs))


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    test_diagonal_reduction()
    test_sources()
    test_batching_and_accumulator()
    test_gptq_beats_direct()
    test_inplace_cholesky()
    print("ALL GPTQ TESTS PASSED")
