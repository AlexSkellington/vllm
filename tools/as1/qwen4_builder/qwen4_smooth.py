#!/usr/bin/env python3
"""qwen4_smooth.py (Claude Duet for Alex_C.T, 2026-12-14): SmoothQuant scales for the Qwen4 non-expert linears,
for Codex's offline all-integer CT export (AS1 Ask 8). Every matmul integer: weights W8A8 (or W4A8 with --wbits 4),
activations int8 per token.

The library is tools/alexct_quant/smoothquant.py (model-agnostic). This driver runs the float (BF16 weights, fp32
compute) Qwen4 forward one decoder layer at a time, reusing qwen4_gptq.py's layer builder and forward (the same code
whose identity against transformers test_qwen4_gptq.py checks), collects per-input statistics of every nn.Linear in
the layer, scores every alpha on that layer's calibration tokens, frees the layer, and at the end picks one alpha
per family (GDN in/out, QSA q/k/v/o and indexer, shared expert gate_up/down, HC up/down, PLE).

Routed experts are not touched (they stay W4A8 IQ4 through GPTQ). The LM head and MTP are not run here: the library
covers them (families head, mtp.*) when hooked on a model that runs them; see DUET-HANDOFF.md.

  python tools/as1/qwen4_builder/qwen4_smooth.py SNAPSHOT --calib-file wiki.txt --calib-file code.txt \
      --out smooth_w8a8.safetensors --receipts smooth_w8a8.json [--wbits 4 --group-size 32] [--mode linear]

Outputs: the plan (safetensors "<linear>.smooth" fp32 [K], names as in the checkpoint) with the receipts JSON in its
metadata, and the same receipts as a file. --mode site (default) gives one s per input tensor, so it can be folded
into the norm that produces it when nothing else reads that tensor (check "also_feeds" in the receipts); --mode
linear gives each linear its own s (divide in the activation quantizer instead).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))
import qwen4_gptq as qg  # noqa: E402
from alexct_quant import smoothquant as sq  # noqa: E402
from alexct_quant.runtime import SafeTensorsMap, determinism, log  # noqa: E402


@torch.no_grad()
def layer_forward(layer, h, ctx):
    """Float decoder layer (BF16 experts): qwen4_gptq's attention half, routed + gated shared expert, combine."""
    x, hyper, inj = qg.attention_half(layer, h, ctx)
    x2 = x.reshape(-1, x.shape[-1])
    _, topw, topi = layer.mlp.gate(x2)
    ex = layer.mlp.experts
    out = qg.routed(x2, topi, topw, ex.gate_up_proj, ex.down_proj, ex.act_fn) + qg.shared_expert(layer.mlp, x2)
    return qg.combine(hyper, inj, out.view(x.shape))


def parse_fixed(items):
    out = {}
    for it in items or []:
        fam, a = it.split("=")
        out[fam] = None if a == "none" else float(a)
    return out


def calibrate(args):
    tc = qg.text_config(args.snapshot)
    dev = qg._DEV = torch.device(args.device)
    if dev.type == "cuda":
        torch.set_default_device(dev)
    determinism()
    st = SafeTensorsMap(args.snapshot)
    ids = qg.tokens(args, tc)
    S, T = ids.shape
    fmt = sq.WeightFormat(args.wbits, args.group_size)
    alphas = sq.default_alphas(args.alpha_step)
    select = None if args.families == "all" else set(args.families.split(","))
    log(f"smoothquant: {S} x {T} tokens, {tc.num_hidden_layers} layers, {fmt.name}, mode {args.mode}, "
        f"{len(alphas)} alphas, reservoir {args.cap} tokens per input, device {dev}")
    emb = st.get(qg.EMBED, torch.float32)
    h = emb[ids].repeat(1, 1, tc.hc_count)
    del emb
    bs = args.batch_seqs
    ctxs = [qg.Context(tc, ids[b:b + bs].to(dev)) for b in range(0, S, bs)]
    sites, unclassified = [], []
    for L in range(tc.num_hidden_layers):
        t0 = time.time()
        layer = qg.build_layer(tc, L, st, dev)
        with sq.Collector(layer, prefix=qg.LAYER_PREFIX.format(L), select=select, cap=args.cap, seed=L) as c:
            h = torch.cat([layer_forward(layer, h[b:b + bs].to(dev), ctx).to(h.device)
                           for b, ctx in zip(range(0, S, bs), ctxs)])
        unclassified += c.unclassified()
        found = c.sites()
        sites += sq.evaluate_sites(found, alphas, fmt, args.mode, device=dev)
        del layer, c
        log(f"layer {L}: {len(found)} inputs, {sum(len(s.consumers) for s in found)} linears, "
            f"{time.time() - t0:.0f} s")
    plan, rec = sq.choose(sites, args.mode, parse_fixed(args.fix), fmt)
    rec["unclassified_linears"] = unclassified
    rec["run"] = {"snapshot": str(args.snapshot), "calib_files": [str(p) for p in args.calib_file],
                  "sequences": S, "seq_len": T, "cap": args.cap, "alphas": [sq.alpha_key(a) for a in alphas],
                  "families": args.families, "fixed": args.fix or [], "forward": "float (BF16 weights, fp32)",
                  "tool": "qwen4_smooth.py (Claude Duet for Alex_C.T)"}
    for fam, r in rec["families"].items():
        log(f"{fam:16s} alpha {sq.alpha_key(r['alpha']):>5s}  rel err {r['rel_err']:.3e}  plain "
            f"{r['rel_err_plain'] if r['rel_err_plain'] is None else format(r['rel_err_plain'], '.3e')}  "
            f"({r['linears']} linears)")
    if unclassified:
        log(f"unclassified linears (not smoothed): {unclassified[:8]}{' ...' if len(unclassified) > 8 else ''}")
    if args.out:
        sq.save_plan(args.out, plan, rec)
    if args.receipts:
        Path(args.receipts).write_text(json.dumps(rec, indent=1))
    if args.save_final is not None:
        torch.save(h.cpu(), args.save_final)
    return plan, rec


def add_args(p):
    p.add_argument("snapshot", type=Path)
    p.add_argument("--out", type=Path, help="plan .safetensors")
    p.add_argument("--receipts", type=Path, help="receipts .json")
    p.add_argument("--calib-file", action="append", required=True,
                   help="text (.txt) or token ids (.npy / .json); repeatable (wiki + code)")
    p.add_argument("--tokenizer", help="tokenizer dir (default: the snapshot)")
    p.add_argument("--calib-tokens", type=int, default=32 * 2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-seqs", type=int, default=2)
    p.add_argument("--families", default="all", help="comma list of families to smooth (default all)")
    p.add_argument("--fix", action="append", help="family=alpha (or none) instead of the search; repeatable")
    p.add_argument("--alpha-step", type=float, default=0.1, help="alpha grid 0..1 with this step, plus none")
    p.add_argument("--wbits", type=int, choices=(8, 4), default=8)
    p.add_argument("--group-size", type=int, default=-1, help="-1 = per output row (W8A8); 32/128 for W4A8")
    p.add_argument("--mode", choices=("site", "linear"), default="site")
    p.add_argument("--cap", type=int, default=2048, help="tokens kept per input to score alphas")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--save-final", type=Path, help=argparse.SUPPRESS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    calibrate(args)


if __name__ == "__main__":
    main()
