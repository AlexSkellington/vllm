#!/usr/bin/env python3
"""test_smoothquant.py (Claude Duet for Alex_C.T, 2026-12-14): CPU checks of alexct_quant.smoothquant.

  1 math:      smoothing is exact in float (x/s)(W s)^T == x W^T; alpha None = ones; degenerate channels keep 1;
               fold_into_norm makes a (1+w) RMSNorm emit x/s
  2 search:    on loud-channel activations the chosen alpha beats no smoothing for W8A8 and W4A8 g32
  3 sites:     q/k/v reading one tensor are one site (by data, not by name), its router is listed in also_feeds;
               site mode gives them one s, linear mode one s each
  4 reservoir: deterministic for a seed, exact below the cap, uniform enough above it
  5 plumbing:  family_of names (HF + vLLM + MTP), save_plan/load_plan round trip, fake_quant restores the modules

usage: python tools/alexct_quant/tests/test_smoothquant.py   (or pytest)"""

import sys
import tempfile
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))
from alexct_quant import smoothquant as sq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tests_shared import correlated_x, weights  # noqa: E402


def test_math():
    x, w = correlated_x(64, 128, 1), weights(1, 32, 128, 2)[0]
    s = sq.smoothing_factors(x.abs().amax(0), w.abs().amax(0), 0.5)
    torch.testing.assert_close((x.double() / s.double()) @ (w.double() * s.double()).t(), x.double() @ w.double().t())
    assert torch.equal(sq.smoothing_factors(x.abs().amax(0), w.abs().amax(0), None), torch.ones(128))
    a = x.abs().amax(0)
    a[3] = 0
    wc = w.abs().amax(0)
    wc[5] = float("nan")
    s = sq.smoothing_factors(a, wc, 0.7)
    assert s[3] == 1 and s[5] == 1 and torch.isfinite(s).all()
    nw = torch.randn(128) * 0.1
    folded = sq.fold_into_norm(nw, s, offset=1.0)
    torch.testing.assert_close(x * (1 + folded), x * (1 + nw) / s)


def test_alpha_search_beats_plain():
    for fmt in (sq.WeightFormat(8), sq.WeightFormat(4, 32)):
        x, w = correlated_x(2048, 256, 3), weights(1, 96, 256, 4)[0]
        lin = torch.nn.Linear(256, 96, bias=False)
        lin.weight.data.copy_(w)
        root = torch.nn.Module()
        root.mlp = torch.nn.Module()
        root.mlp.down_proj = lin
        plan, rec = sq.collect_and_choose(root, lambda r, x=x: r.mlp.down_proj(x), fmt=fmt, prefix="layers.0.")
        f = rec["families"]["dense_down"]
        assert f["rel_err"] <= f["rel_err_plain"], (fmt, f)
        if fmt.bits == 8:                       # loud channels: W8A8 must gain; W4A8 may keep alpha None
            assert f["alpha"] is not None and f["rel_err"] < f["rel_err_plain"], f
        if f["alpha"] is None:
            continue
        held = correlated_x(1024, 256, 3, sample_seed=1)
        ref = held.double() @ w.double().t()
        errs = []
        for p in ({}, plan):
            with sq.fake_quant(root, {"layers.0.mlp.down_proj"}, p, fmt, prefix="layers.0."):
                errs.append(float((root.mlp.down_proj(held).double() - ref).pow(2).sum()))
        assert errs[1] < errs[0], (fmt, errs)       # held-out tokens agree with the calibration choice


class Attn(torch.nn.Module):
    def __init__(self, k=128):
        super().__init__()
        self.self_attn = torch.nn.Module()
        for n, o in (("q_proj", 64), ("k_proj", 32), ("v_proj", 32), ("o_proj", k)):
            setattr(self.self_attn, n, torch.nn.Linear(k if n != "o_proj" else 64, o, bias=False))
        self.router = torch.nn.Linear(k, 8, bias=False)

    def forward(self, x):
        a = self.self_attn
        _ = self.router(x)
        return a.o_proj(a.q_proj(x) * torch.sigmoid(a.k_proj(x)).repeat(1, 2) + a.v_proj(x).repeat(1, 2))


def test_sites_and_modes():
    torch.manual_seed(0)
    m = Attn()
    xs = [correlated_x(256, 128, 5, sample_seed=i) for i in range(3)]
    with sq.Collector(m, prefix="L.", cap=512) as c:
        for x in xs:
            m(x)
    sites = {s.name: s for s in c.sites()}
    assert set(sites) == {"L.self_attn.q_proj", "L.self_attn.o_proj"}, sites.keys()
    qkv = sites["L.self_attn.q_proj"]
    assert qkv.consumers == ["L.self_attn.q_proj", "L.self_attn.k_proj", "L.self_attn.v_proj"]
    assert qkv.also_feeds == ["L.router"] and qkv.stats.count == 768
    assert torch.equal(qkv.stats.amax, torch.stack([x.abs().amax(0) for x in xs]).amax(0))
    plan_s, rec = sq.choose(sq.evaluate_sites(c.sites(), mode="site"), mode="site")
    if rec["families"]["qsa_qkv"]["alpha"] is not None:
        assert torch.equal(plan_s["L.self_attn.q_proj"], plan_s["L.self_attn.v_proj"])
    with sq.Collector(m, prefix="L.", cap=512) as c:
        for x in xs:
            m(x)
    plan_l, _ = sq.choose(sq.evaluate_sites(c.sites(), mode="linear"), mode="linear",
                          fixed={"qsa_qkv": 0.5, "qsa_o": 0.5})
    assert not torch.equal(plan_l["L.self_attn.q_proj"], plan_l["L.self_attn.k_proj"])


def test_reservoir():
    xs = [torch.randn(100, 16, generator=torch.Generator().manual_seed(i)) for i in range(20)]
    a, b = sq.ActStats(16, cap=300, seed=7), sq.ActStats(16, cap=300, seed=7)
    for x in xs:
        a.add(x)
        b.add(x)
    assert torch.equal(a.samples, b.samples) and a.count == 2000 and a.samples.shape == (300, 16)
    small = sq.ActStats(16, cap=300)
    small.add(xs[0])
    small.add(xs[1])
    assert torch.equal(small.samples, torch.cat(xs[:2]))
    # each token kept with probability cap/n: tag tokens by batch, expect ~15 per batch
    tag = sq.ActStats(1, cap=300, seed=3)
    for i in range(20):
        tag.add(torch.full((100, 1), float(i)))
    counts = torch.bincount(tag.samples.flatten().long(), minlength=20)
    assert counts.sum() == 300 and counts.min() >= 4 and counts.max() <= 30, counts


def test_plumbing():
    cases = {
        "model.language_model.layers.3.linear_attn.in_proj_qkvz": "gdn_in",
        "model.layers.3.linear_attn.in_proj_ba": "gdn_in",
        "model.layers.3.linear_attn.out_proj": "gdn_out",
        "model.layers.7.self_attn.qkv_proj": "qsa_qkv",
        "model.layers.7.self_attn.o_proj": "qsa_o",
        "model.layers.7.self_attn.indexer.wk": "qsa_indexer",
        "model.layers.1.mlp.shared_expert.gate_up_proj": "shared_gate_up",
        "model.layers.1.mlp.shared_expert.down_proj": "shared_down",
        "model.layers.1.attn_hyper_connection.input_mix_weight_down": "hc_down",
        "model.layers.1.mlp_hyper_connection.input_mix_weight_up": "hc_up",
        "model.layers.2.ple.kv_proj": "ple",
        "lm_head": "head",
        "mtp.layers.0.self_attn.o_proj": "mtp.qsa_o",
        "model.mtp.fc": "mtp_fc",
        "model.layers.1.mlp.gate": None,
        "model.layers.1.mlp.shared_expert_gate": None,
        "model.layers.1.mlp.experts.0.down_proj": None,
    }
    for name, fam in cases.items():
        assert sq.family_of(name) == fam, (name, sq.family_of(name), fam)
    plan = {"a.b": torch.rand(8), "c": torch.rand(4)}
    rec = {"format": sq.PLAN_FORMAT, "families": {"x": {"alpha": 0.5}}}
    with tempfile.TemporaryDirectory() as d:
        sq.save_plan(Path(d) / "p.safetensors", plan, rec)
        p2, r2 = sq.load_plan(Path(d) / "p.safetensors")
    assert r2 == rec and all(torch.equal(plan[k], p2[k]) for k in plan)
    assert torch.equal(sq.lookup(plan, "model.a.b"), plan["a.b"])
    lin = torch.nn.Linear(8, 4)
    root = torch.nn.Sequential(lin)
    f = lin.forward
    with sq.fake_quant(root, {"0"}) as n:
        assert n == 1 and lin.forward is not f
    assert lin.forward == f


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
