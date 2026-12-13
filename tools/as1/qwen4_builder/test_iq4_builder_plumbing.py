#!/usr/bin/env python3
"""test_iq4_builder_plumbing.py (Claude Duet, 2026-12-13): no-data check of the qwen4_iq4nl_ct.py --quantizer ggml-*
path: imatrix row reads, the importance rules, and that codes + BF16 scales equal what the --from-gguf import makes
from llama.cpp's own C output for the same weights.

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


def main():
    llama = sys.argv[1]
    rng = np.random.default_rng(7)
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        lib = tx.build(llama, Path(tmp) / "q.so", None)
        imx = Path(tmp) / "imatrix.gguf"
        rows = write_imatrix(imx, rng)
        base.require_hash = lambda path, digest: None                    # synthetic file: no pin
        args = SimpleNamespace(quantizer="ggml-xs", fma=False, src_round="none", imp_zero="keep",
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
                ok &= same
                fails += not ok
                print(f"layer {layer:2d} {proj:9s} expert {e:3d} count {int(counts[e]):4d}: "
                      f"{'ok' if ok else 'MISMATCH'}", flush=True)
    print("PLUMBING OK" if not fails else f"FAILED {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
