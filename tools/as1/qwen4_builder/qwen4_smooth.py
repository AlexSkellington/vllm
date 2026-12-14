#!/usr/bin/env python3
"""qwen4_smooth.py (Claude Duet for Alex_C.T, 2026-12-14): SmoothQuant scales for the Qwen4 non-expert linears,
for Codex's offline all-integer CT export (AS1 Ask 8). Every matmul integer: weights W8A8 (or W4A8 with --wbits 4),
activations int8 per token.

The library is tools/alexct_quant/smoothquant.py (model-agnostic). This driver runs the float (BF16 weights, fp32
compute) Qwen4 forward one decoder layer at a time, reusing qwen4_gptq.py's layer builder and forward (the same code
whose identity against transformers test_qwen4_gptq.py checks), collects per-input statistics of every nn.Linear in
the layer, scores every alpha on that layer's calibration tokens, frees the layer, and at the end picks one alpha
per family (GDN in/out, QSA q/k/v/o and indexer, shared expert gate_up/down, HC up/down, PLE). By default the alpha
is chosen on each decoder layer's output error with only that family fake-quantized (--objective block), because
the per-linear error does not see the gates after a linear (on the tiny fixture it picked alphas that made the
model worse end to end).

After the last layer it runs the final hyper-connection mixer (family hc_down / hc_up) and, when the checkpoint has
`lm_head.weight` and --head is on, the LM head (family head). Routed experts are not touched (they stay W4A8 IQ4
through GPTQ). MTP is not run: transformers' Qwen4 ignores the mtp.* weights; the library names them mtp.<family>
when hooked on a module that runs them.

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


def final_stage(tc, st, h, dev, args, select, alphas, fmt, block):
    """Final hyper-connection mixer and (optionally) the LM head on the last hidden state: their sites."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m
    pre = "model.language_model.hyper_connection_mixer."
    mixer = m.Qwen4ExpTextGatedResidual(tc, use_combine=False).to(dev).float().eval()
    mixer.load_state_dict({k: st.get(pre + k, torch.float32) for k in mixer.state_dict()})
    with sq.Collector(mixer, prefix=pre, select=select, cap=args.cap, seed=10_000) as c:
        out = torch.cat([mixer(h[b:b + args.batch_seqs].to(dev)) for b in range(0, h.shape[0], args.batch_seqs)])
    sites = sq.evaluate_sites(c.sites(), alphas, fmt, args.mode, device=dev)
    if block is not None:
        sq.block_errors(mixer, lambda: mixer(h[:args.batch_seqs].to(dev)), sites, alphas, fmt, args.mode, pre, block)
    if args.head and "lm_head.weight" in st.where:
        holder = torch.nn.Module()
        w = st.get("lm_head.weight", torch.float32)
        holder.lm_head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev)
        holder.lm_head.weight.data.copy_(w)
        del w
        with sq.Collector(holder, select=select, cap=args.cap, seed=10_001) as c:
            for b in range(0, out.shape[0], args.batch_seqs):
                holder.lm_head(out[b:b + args.batch_seqs])
        sites += sq.evaluate_sites(c.sites(), alphas, fmt, args.mode, device=dev)
    elif args.head:
        log("no lm_head.weight in the checkpoint: head not scored")
    return sites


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
    block = {} if args.objective == "block" else None
    for L in range(tc.num_hidden_layers):
        t0 = time.time()
        layer = qg.build_layer(tc, L, st, dev)
        prefix = qg.LAYER_PREFIX.format(L)
        h_eval = h[:bs].to(dev)
        with sq.Collector(layer, prefix=prefix, select=select, cap=args.cap, seed=L) as c:
            h = torch.cat([layer_forward(layer, h[b:b + bs].to(dev), ctx).to(h.device)
                           for b, ctx in zip(range(0, S, bs), ctxs)])
        unclassified += c.unclassified()
        found = c.sites()
        sites += sq.evaluate_sites(found, alphas, fmt, args.mode, device=dev)
        if block is not None:          # first batch of the layer's input as the evaluation batch
            sq.block_errors(layer, lambda m=layer, x=h_eval: layer_forward(m, x, ctxs[0]), found, alphas, fmt,
                            args.mode, prefix, block)
        del layer, c, h_eval
        log(f"layer {L}: {len(found)} inputs, {sum(len(s.consumers) for s in found)} linears, "
            f"{time.time() - t0:.0f} s")
    with torch.no_grad():
        sites += final_stage(tc, st, h, dev, args, select, alphas, fmt, block)
    plan, rec = sq.choose(sites, args.mode, parse_fixed(args.fix), fmt, block)
    rec["unclassified_linears"] = unclassified
    rec["run"] = {"snapshot": str(args.snapshot), "calib_files": [str(p) for p in args.calib_file],
                  "sequences": S, "seq_len": T, "cap": args.cap, "alphas": [sq.alpha_key(a) for a in alphas],
                  "families": args.families, "fixed": args.fix or [], "forward": "float (BF16 weights, fp32)",
                  "objective": args.objective,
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
    p.add_argument("--objective", choices=("block", "linear"), default="block",
                   help="pick each family's alpha by the decoder-layer output error with only that family quantized "
                        "(block, default; families x alphas extra layer forwards on --batch-seqs sequences) or by "
                        "the mean relative error of its linears (linear, cheap)")
    p.add_argument("--cap", type=int, default=2048, help="tokens kept per input to score alphas")
    p.add_argument("--head", action=argparse.BooleanOptionalAction, default=True,
                   help="score the LM head too (vocab x hidden; slow on CPU)")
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
