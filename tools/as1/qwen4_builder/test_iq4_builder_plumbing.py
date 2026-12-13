#!/usr/bin/env python3
"""test_iq4_builder_plumbing.py (Claude Duet, 2026-12-13): no-data check of the qwen4_iq4nl_ct.py --quantizer ggml-*
path: imatrix row reads, the importance rules, and that codes + BF16 scales (and --scales fp32: bit-exact fp32
scales) equal what the --from-gguf import makes from llama.cpp's own C output for the same weights.

usage: test_iq4_builder_plumbing.py LLAMA_CPP_DIR
Writes a synthetic importance GGUF with the pinned file's layout (40 layers x 3 expert projections x 256 experts,
183 unobserved rows, 2532 records, 5 fields) to a temp dir; skips the builder's SHA-256 pin for it only."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_iq4nl_ct as ct  # noqa: E402
import test_iq4_ggml_exact as tx  # noqa: E402

base = ct.base


def write_imatrix(path, rng):
    import gguf
    w = gguf.GGUFWriter(str(path), arch="imatrix")
    w.add_type("imatrix")
    w.add_uint32("imatrix.chunk_count", 100)
    w.add_uint32("imatrix.chunk_size", 512)
    w.add_array("imatrix.datasets", ["parity/imatrix_corpus.txt"])
    rows = {}
    zero = set()
    keys = [(l, p) for l in range(base.LAYERS) for p in base.IMATRIX_NAME]
    while len(zero) < 183:
        zero.add((*keys[rng.integers(len(keys))], int(rng.integers(base.EXPERTS))))
    n_rec = 0
    for layer, proj in keys:
        k = base.INTERMEDIATE if proj == "down_proj" else base.HIDDEN
        counts = rng.integers(1, 5000, base.EXPERTS).astype(np.float32)
        sums = (rng.lognormal(-2, 2, (base.EXPERTS, k)) * counts[:, None]).astype(np.float32)
        sums[rng.random((base.EXPERTS, k)) < 0.02] = 0                  # zero entries in observed experts
        for (l2, p2, e) in zero:
            if (l2, p2) == (layer, proj):
                counts[e] = 0
                sums[e] = 0
        name = base.CalibratedStats.base(layer, proj)
        w.add_tensor(name + ".in_sum2", sums)                            # ne0 = k, ne1 = experts
        w.add_tensor(name + ".counts", counts.reshape(base.EXPERTS, 1))
        rows[(layer, proj)] = (sums, counts)
        n_rec += 2
    while n_rec < 2532:                                                  # the pinned file's other records
        w.add_tensor(f"blk.x.dummy{n_rec}.in_sum2", np.ones(4, np.float32))
        n_rec += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return rows


def decode_c(blocks, n, k):
    """The --from-gguf decode (install_gguf / probe gguf_decode): bytes -> (indices, fp32 scale per 32)."""
    b = blocks.reshape(n, -1, 136)
    d = np.ascontiguousarray(b[..., :2]).view("<f2")[..., 0].astype(np.float32)
    sh = np.ascontiguousarray(b[..., 2:4]).view("<u2")[..., 0]
    g = np.arange(8)
    ls = ((b[..., 4:8][..., g // 2] >> (4 * (g % 2))) & 15) | (((sh[..., None] >> (2 * g)) & 3) << 4)
    sc = (d[..., None] * (ls.astype(np.int16) - 32)).reshape(n, -1)
    nib = b[..., 8:].reshape(n, -1, 16)
    ix = np.concatenate((nib & 15, nib >> 4), axis=-1).reshape(n, k)
    return torch.from_numpy(ix.astype(np.int64)), torch.from_numpy(np.ascontiguousarray(sc, dtype=np.float32))


def variants(stats, rows):
    """Every --quantizer x --gain on one observed and one unobserved expert: shapes, error and gain sanity, and that
    --layer-mode routes by layer."""
    fails = 0
    grid = torch.tensor(ct.KV_IQ4NL, dtype=torch.float32)
    (layer, proj), (sums, counts) = next(iter(rows.items()))
    k = sums.shape[1]
    e_obs = int(np.nonzero(counts > 0)[0][0])
    unobs = [(l, p, int(e)) for (l, p), (s_, c) in rows.items() for e in np.nonzero(c == 0)[0]][:1]
    torch.manual_seed(0)
    x = (torch.distributions.StudentT(4).sample((512, k)) * 0.02).to(torch.bfloat16)
    res = {}
    for quantizer in ct.QUANTIZERS:
        for gain in ct.GAINS:
            args = SimpleNamespace(quantizer=quantizer, fma=False, src_round="none", imp_zero="keep", steps=7,
                                   refit=2, gain=gain, imp_unobserved="mean", layer_mode=None)
            ct.install_importance(args)
            quant = ct.make_quantizer(args, torch)
            vals = stats.importance(layer, proj, e_obs, k)
            imp = torch.tensor(vals, dtype=torch.float32)
            c, sc = quant(x, 4, ct.GS, imp)
            assert c.dtype == torch.int8 and sc.dtype == torch.bfloat16 and sc.shape == (512, k // 32)
            xf = x.float()
            w_hat = (grid[c.long() + 8].view(512, -1, 32) * sc.float().unsqueeze(-1)).view(512, k)
            err = float((imp * (w_hat - xf) ** 2).sum() / (imp * xf * xf).sum())
            g = float((imp * xf * w_hat).sum() / (imp * xf * xf).sum())
            res[(quantizer, gain)] = (err, g)
            # unobserved expert through the same hook (None -> --imp-unobserved)
            lu, pu, eu = unobs[0]
            assert stats.importance(lu, pu, eu, sums.shape[1] if pu == proj else (
                base.INTERMEDIATE if pu == "down_proj" else base.HIDDEN)) is None
            ku = base.INTERMEDIATE if pu == "down_proj" else base.HIDDEN
            cu, su = quant((torch.randn(64, ku) * 0.02).to(torch.bfloat16), 4, ct.GS, None)
            assert su.shape == (64, ku // 32)
            print(f"  {quantizer:10s} gain {gain:14s}: rel weighted err {err:.5f}, output gain {g:.5f}", flush=True)
    for (q_, gn), (err, g) in res.items():
        if gn != "lsq" and abs(g - 1) > 5e-4:
            print(f"GAIN NOT ~1 for {q_} {gn}: {g}")
            fails += 1
    if not res[("xs-scale32", "lsq")][0] < res[("ggml-xs", "lsq")][0]:
        print("xs-scale32 not closer than ggml-xs")
        fails += 1
    args = SimpleNamespace(quantizer="own", fma=False, src_round="none", imp_zero="keep", steps=7, refit=2,
                           gain="lsq", imp_unobserved="ones", layer_mode=[f"{layer}:ggml-xs"])
    ct.install_importance(args)
    quant = ct.make_quantizer(args, torch)
    imp = torch.tensor(stats.importance(layer, proj, e_obs, k), dtype=torch.float32)
    c, sc = quant(x, 4, ct.GS, imp)
    q = __import__("iq4_ggml").quantize_iq4_xs(x.float(), imp)
    if not (torch.equal(c.long() + 8, q["idx"]) and torch.equal(sc, q["scale"].to(torch.bfloat16))):
        print("--layer-mode did not route this layer to ggml-xs")
        fails += 1
    return fails


def main():
    llama = sys.argv[1]
    rng = np.random.default_rng(7)
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        lib = tx.build(llama, Path(tmp) / "q.so", None)
        imx = Path(tmp) / "imatrix.gguf"
        rows = write_imatrix(imx, rng)
        base.require_hash = lambda path, digest: None                    # synthetic file: no pin
        args = SimpleNamespace(quantizer="ggml-xs", fma=False, src_round="none", imp_zero="keep", gain="lsq", imp_unobserved="ones", layer_mode=None,
                               steps=7, refit=2)
        ct.install_importance(args)
        quant = ct.make_quantizer(args, torch)
        with base.calibration(imx) as stats:
            assert stats.zero_rows == 183
            picks = [(l, p, e) for (l, p), (s, c) in rows.items() for e in (0, 1, 2) + tuple(np.nonzero(c == 0)[0][:1])]
            picks = [picks[i] for i in rng.choice(len(picks), 40, replace=False)]
            for layer, proj, e in picks:
                sums, counts = rows[(layer, proj)]
                k = sums.shape[1]
                raw, n = ct.read_importance(stats, layer, proj, e, k)
                ok = np.array_equal(raw, sums[e]) and n == counts[e]
                for rule in ("keep", "floor"):
                    args.imp_zero = rule
                    vals = stats.importance(layer, proj, e, k)
                    if counts[e] == 0:
                        ok &= vals is None
                        continue
                    want = sums[e] / counts[e] if rule == "keep" else np.array(
                        ct.ORIG_IMPORTANCE(stats, layer, proj, e, k), np.float32)
                    ok &= np.array_equal(np.array(vals, np.float32), want.astype(np.float32))
                args.imp_zero = "keep"
                vals = stats.importance(layer, proj, e, k)
                imp = None if vals is None else torch.tensor(vals, dtype=torch.float32)
                n_out = base.HIDDEN if proj == "down_proj" else base.INTERMEDIATE
                x = (torch.randn(n_out, k) * 0.02).to(torch.bfloat16)
                codes, scales = quant(x, 4, ct.GS, imp)
                qw = np.ones(k, np.float32) if counts[e] == 0 else (sums[e] / counts[e]).astype(np.float32)
                cbytes = tx.c_quant(lib, "xs", x.float().numpy(), qw)
                ix, sc = decode_c(cbytes, n_out, k)
                same = torch.equal(codes, (ix - 8).to(torch.int8)) and torch.equal(
                    scales.view(torch.int16), sc.to(torch.bfloat16).view(torch.int16))
                args.scales = "fp32"
                codes32, scales32 = ct.make_quantizer(args, torch)(x, 4, ct.GS, imp)
                args.scales = "bf16"
                same &= torch.equal(codes32, codes) and torch.equal(scales32.view(torch.int32), sc.view(torch.int32))
                ok &= same
                fails += not ok
                print(f"layer {layer:2d} {proj:9s} expert {e:3d} count {int(counts[e]):4d}: "
                      f"{'ok' if ok else 'MISMATCH'}", flush=True)
            fails += variants(stats, rows)
    print("PLUMBING OK" if not fails else f"FAILED {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
