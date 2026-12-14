#!/usr/bin/env python3
"""test_qwen4_smooth.py (Claude Duet for Alex_C.T, 2026-12-14): CPU test of qwen4_smooth.py on the tiny random Qwen4
fixture of test_qwen4_gptq.py, against transformers' own Qwen4ExpTextModel.

  python tools/as1/qwen4_builder/test_qwen4_smooth.py

1. identity: the driver's float layer-by-layer forward matches the full HF model before the final mixer;
2. families: every AS1 Ask 8 family that the tiny model has is found (if this fails, the HF module names differ from
   smoothquant.FAMILIES: the message lists the unclassified linears to add);
3. statistics: hooks on the full HF model and the driver give the same scales for the same fixed alphas;
4. search: each family's chosen alpha is no worse than plain W8A8 on its objective, and on held-out tokens the whole
   model with fake W8A8 on every smoothed family has >= 10 % lower final hidden error with the plan than without.
   The random fixture has no activation outliers (max/median channel amax 1.4-2.4), where smoothing only reshuffles
   rounding noise (+-6 % end to end either way), so the fixture's RMSNorm weights get LLM-like outlier channels:
   1/32 of the channels of every norm at (1 + w) = 10.
5. the plan file round-trips and names match the checkpoint's.
"""

import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import qwen4_smooth as qs  # noqa: E402
import test_qwen4_gptq as fx  # noqa: E402
from alexct_quant import smoothquant as sq  # noqa: E402

EXPECTED = {"gdn_in", "gdn_out", "qsa_qkv", "qsa_o", "shared_gate_up", "shared_down", "hc_down", "hc_up", "ple"}
PREFIX = "model.language_model."


def add_outliers(snap, model, gain=9.0, frac=1 / 32, seed=0):
    """Loud channels in every 1-D norm weight, in the model and in the snapshot's shards."""
    from safetensors.torch import load_file, save_file
    g = torch.Generator().manual_seed(seed)
    changed = {}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1 and "norm" in n and n.endswith("weight"):
                p[torch.randperm(p.numel(), generator=g)[:max(1, int(p.numel() * frac))]] = gain
                changed[PREFIX + n] = p.detach().clone()
    for f in snap.glob("*.safetensors"):
        sd = load_file(f)
        save_file({k: changed[k].to(v.dtype) if k in changed else v for k, v in sd.items()}, f)
    assert changed


def run(snap, d, tokfile, **kw):
    args = Namespace(snapshot=snap, out=d / "plan.safetensors", receipts=d / "plan.json", calib_file=[tokfile],
                     tokenizer=None, calib_tokens=32 * 128, seq_len=128, batch_seqs=4, families="all", fix=None,
                     alpha_step=0.1, wbits=8, group_size=-1, mode="site", objective="block", cap=1024, head=True,
                     device="cpu", threads=4,
                     save_final=d / "final.pt")
    vars(args).update(kw)
    plan, rec = qs.calibrate(args)
    return plan, rec, torch.load(args.save_final)


def main():
    torch.set_num_threads(4)
    tc = fx.tiny_config()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        snap = d / "snap"
        snap.mkdir()
        model = fx.make_snapshot(snap, tc)
        add_outliers(snap, model)
        toks = np.random.default_rng(1).integers(2, tc.vocab_size, size=32 * 128)
        np.save(d / "tokens.npy", toks)
        ids = torch.from_numpy(toks).view(32, 128)
        ref = fx.reference_hidden(model, ids)

        plan, rec, h = run(snap, d, d / "tokens.npy")
        err = float((h - ref).abs().max() / ref.abs().max())
        print(f"1 identity: max rel diff vs transformers {err:.2e}")
        assert err < 1e-5, err

        found = {f.removeprefix("mtp.") for f in rec["families"]}
        print(f"2 families: {sorted(found)}; unclassified {rec['unclassified_linears'][:10]}")
        assert found >= EXPECTED, (sorted(EXPECTED - found), rec["unclassified_linears"])
        assert not rec["unclassified_linears"], rec["unclassified_linears"]

        fixed = [f"{f}=0.5" for f in rec["families"]]
        plan_d, _, _ = run(snap, d, d / "tokens.npy", fix=fixed, out=d / "fixed.safetensors", receipts=None)
        with sq.Collector(model, prefix=PREFIX, cap=1024) as c, torch.no_grad():
            for b in range(0, 32, 4):
                model(input_ids=ids[b:b + 4])
        plan_f, _ = sq.choose(sq.evaluate_sites(c.sites(), [None, 0.5]), "site",
                              {f: 0.5 for f in rec["families"]})
        assert set(plan_f) == set(plan_d), sorted(set(plan_f) ^ set(plan_d))
        worst = max(float(((plan_f[k] - plan_d[k]) / plan_d[k]).abs().max()) for k in plan_d)
        print(f"3 statistics: full-model hooks vs layer-by-layer driver, {len(plan_d)} linears, "
              f"max rel diff {worst:.1e}")
        assert worst < 1e-4, worst

        for fam, r in rec["families"].items():
            assert r["objective"] == "block" and r["rel_err"] <= r["rel_err_plain"] * (1 + 1e-9), (fam, r)
        names = {n for s in rec["sites"] for n in s["consumers"]}
        held = torch.from_numpy(np.random.default_rng(7).integers(2, tc.vocab_size, size=8 * 128)).view(8, 128)
        ref2 = fx.reference_hidden(model, held)
        errs = {}
        for label, p in (("plain", {}), ("smooth", plan)):
            with sq.fake_quant(model, names, p, prefix=PREFIX) as n:
                assert n == len(names)
                h2 = fx.reference_hidden(model, held)
            errs[label] = float((h2 - ref2).norm() / ref2.norm())
        print(f"4 search: held-out final hidden rel. error, W8A8 on {len(names)} linears: plain {errs['plain']:.4f}, "
              f"smoothed {errs['smooth']:.4f}")
        assert errs["smooth"] <= errs["plain"] * 0.9, errs

        p2, r2 = sq.load_plan(d / "plan.safetensors")
        st = fx.q.SafeTensorsMap(snap)
        assert set(p2) == set(plan) and all(torch.equal(p2[k], plan[k]) for k in plan)
        assert all(k + ".weight" in st.where for k in plan), [k for k in plan if k + ".weight" not in st.where][:5]
        assert r2["families"].keys() == rec["families"].keys()
        print("5 plan file: round trip, names match the checkpoint")
    print("ALL SMOOTHQUANT QWEN4 TESTS PASSED")


if __name__ == "__main__":
    main()
