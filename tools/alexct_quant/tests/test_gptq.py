#!/usr/bin/env python3
"""test_gptq.py (Claude Duet, 2026-12-13): CPU checks of alexct_quant's GPTQ-on-codebook.

  1 reduction: with a diagonal H, GPTQ == direct search, bit for bit, for every chooser and scale format
  2 sources:   direct search == the quantizers it claims to be (builder 'own', llama.cpp IQ4_NL / IQ4_XS port)
  3 benefit:   with correlated inputs GPTQ lowers ||X W^T - X W_hat^T|| against the direct search (same scales rule,
               importance = per-channel mean x^2 of the same tokens, i.e. the imatrix)
  4 batching:  experts batched together == one at a time; HessianAccumulator.add == explicit X^T X per expert

usage: python tools/alexct_quant/tests/test_gptq.py   (or pytest)"""

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))
from alexct_quant import gptq, iq4  # noqa: E402
from alexct_quant import iq4_ggml as g  # noqa: E402

CHOOSERS = [("own", "bf16"), ("own", "fp32"), ("own", "fp16"), ("ggml-nl", "bf16"), ("ggml-nl", "fp16"),
            ("ggml-xs", "bf16"), ("ggml-xs", "xs")]


def weights(E, N, K, seed):
    gen = torch.Generator().manual_seed(seed)
    w = torch.distributions.StudentT(4.0).sample((E, N, K)) * 0.02
    w *= torch.exp(0.4 * torch.randn(E, N, 1, generator=gen))
    return w.float()


def correlated_x(T, K, seed, rank=32, sample_seed=None):
    """Activations with strong channel correlation, a few loud channels, heavy tails. seed fixes the distribution,
    sample_seed the draw (a held-out set = same seed, another sample_seed)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, K, generator=gen) / rank ** 0.5
    loud = torch.randperm(K, generator=gen)[:K // 64]
    chan = torch.exp(0.5 * torch.randn(1, K, generator=gen))
    gs = torch.Generator().manual_seed(seed if sample_seed is None else 1000003 * sample_seed + seed)
    z = torch.distributions.StudentT(5.0).sample((T, rank)) if sample_seed is not None else torch.randn(T, rank, generator=gs)
    x = z @ a + 0.3 * torch.randn(T, K, generator=gs)
    x[:, loud] *= 8
    return x * chan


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


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    test_diagonal_reduction()
    test_sources()
    test_batching_and_accumulator()
    test_gptq_beats_direct()
    print("ALL GPTQ TESTS PASSED")
