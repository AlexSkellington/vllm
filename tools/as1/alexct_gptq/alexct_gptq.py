#!/usr/bin/env python3
"""alexct_gptq.py (Alex_C.T lab / Claude Duet, 2026-12-14): sequential GPTQ of a production GGUF's IQ4 tensors.

The source GGUF is the recipe. Its IQ4_XS and IQ4_NL tensors are re-quantized with GPTQ on the IQ4_NL codebook
(tools/alexct_quant), layer by layer, from the Hugging Face checkpoint it was converted from; every other tensor is
copied byte for byte. Each GPTQ target sees inputs that went through the already quantized parts of the model
(earlier layers, earlier stages of its own layer).

  IQ4_XS tensors  ggml-xs chooser, scale format xs (super-block d + 6-bit sub-scales)
  IQ4_NL tensors  ggml-nl (default) or own (--quantizer gptq-own) chooser, fp16 scale per 32
  other tensors   unchanged; in the calibration forward they use the GGUF's own dequantized values
                  (--forward-others gguf, default) or the checkpoint's BF16 (bf16)
  layers outside --layers   forward with the GGUF's own tensors (or BF16), kept as they are in the output

Adapters (one per architecture family): qwen35.py = GGUF arch qwen35 / qwen35moe (Qwen3.8-27B, Qwen3.6-35B-A3B).
Qwen4 keeps its own driver (tools/as1/qwen4_builder/qwen4_gptq.py); both run on tools/alexct_quant/{gptq,moe,runtime}.

Subcommands
  calibrate SNAPSHOT --src-gguf IN.gguf --cache DIR ...   DIR/layer_LL.safetensors + .json receipt per layer
  gguf --cache DIR --src-gguf IN.gguf --out OUT.gguf       the source GGUF with the cached tensors swapped in
  info --cache DIR                                         summary of the receipts
  mem SNAPSHOT [--calib-tokens ...]                        expected peak GPU memory per layer, resident / streamed

Devices: --device cuda:N (resident), --stream or --max-gpu-gb X (low VRAM: hidden states and expert weights in
pinned CPU memory), --devices cuda:0,cuda:1 (expert batches / dense targets split over same-model GPUs). On one GPU
model the output is bit-identical across these (xdev_identity.py checks it)."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from alexct_quant import gguf_map, gptq, iq4, moe  # noqa: E402
from alexct_quant.runtime import (SafeTensorsMap, add_device_args, calib_tokens, determinism,  # noqa: E402
                                  layer_ranges, log, plan_from_args)

CHOICES = ("gptq-ggml-xs", "gptq-ggml-nl", "gptq-own")
ADAPTERS = {"qwen3_5_text": "qwen35", "qwen3_5_moe_text": "qwen35"}


def text_config(snapshot):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(snapshot, trust_remote_code=False)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    tc._attn_implementation = "eager"
    return tc


def adapter_for(snapshot, weights=True):
    import importlib
    tc = text_config(snapshot)
    name = ADAPTERS.get(tc.model_type)
    if name is None:
        raise SystemExit(f"no alexct_gptq adapter for model_type {tc.model_type} (have {sorted(ADAPTERS)})")
    return importlib.import_module(name).Adapter(tc, SafeTensorsMap(snapshot) if weights else None)


class Engine:
    """GPTQ calls for one layer: dense targets share one H; expert targets go through moe.quantize."""

    def __init__(self, args, plan, choosers, layer=None):
        self.args, self.plan, self.choosers, self.layer = args, plan, choosers, layer
        self.results, self.receipt = {}, {}

    def hessian(self, k):
        return torch.zeros(k, k, dtype=torch.float32, device=self.plan.primary)

    def park(self, H):
        """Low-VRAM: a finished Hessian waits in pinned CPU memory; the solve copies it back one fp64 copy at a time."""
        return self.plan.to_home(H) if self.plan.stream else H

    @staticmethod
    def add(H, x):
        xf = x.reshape(-1, x.shape[-1]).float()
        H.addmm_(xf.t(), xf)

    def note(self, k, v):
        self.receipt[k] = v

    def _record(self, t, r, seconds, extra=None):
        r.stats["seconds"] = seconds
        self.results[t.name] = r
        rec = {"qtype": t.qtype, "stage": t.stage, "variant": t.variant, "shape": list(r.idx.shape),
               "match_cosine": t.meta.get("match_cosine"), "seconds": round(seconds, 1),
               "gptq_loss_sum": float(np.nansum(r.stats["gptq_loss"].numpy())),
               "damp_raised": int((r.stats["damp"] > self.args.gptq_damp * 1.5).sum())}
        rec.update(extra or {})
        self.receipt.setdefault("targets", {})[t.name] = rec

    def dense(self, targets, H, get):
        """GPTQ each 2-D target with H (its columns permuted like the target's); the dequantized weights are
        written back into the HF weights, so the next stage sees them. Targets are split over the devices."""
        plan, a = self.plan, self.args

        def job(i, dev):
            t = targets[i]
            t0 = time.time()
            W = t.build(get).to(dev).unsqueeze(0)
            Hc = H if t.cols is None else H[torch.as_tensor(t.cols, device=H.device)][
                :, torch.as_tensor(t.cols, device=H.device)]
            Hc = Hc.unsqueeze(0).to(Hc.device if plan.stream else dev)
            r = gptq.gptq_quantize(W, Hc, self.choosers[t.qtype], damp=a.gptq_damp, blocksize=a.gptq_blocksize)
            dq = r.dequant()[0].to(plan.primary)
            r = moe._cpu_result(r)
            r.stats["damp"], r.stats["gptq_loss"] = r.stats["damp"].cpu(), r.stats["gptq_loss"].cpu()
            return r, dq, time.time() - t0

        keep = {n for t in targets for n, _ in t.parts}
        with plan.offloaded(self.layer, keep):          # --stream: the rest of the layer waits in CPU memory
            for t, (r, dq, sec) in zip(targets, plan.run_batches(len(targets), job)):
                t.scatter(dq, get)
                self._record(t, r, sec)

    def expert_receipt(self, routing):
        cnt = routing.count
        self.receipt["tokens"] = routing.n_tokens
        self.receipt["top_k"] = routing.top_k
        self.receipt["tokens_per_expert"] = {
            "min": int(cnt.min()), "median": float(cnt.float().median()), "max": int(cnt.max()),
            "zero": int((cnt == 0).sum()),
            "histogram_log2": np.bincount(np.floor(np.log2(cnt.numpy() + 1)).astype(int)).tolist()}

    def experts(self, targets, W, inputs, routing, k):
        """GPTQ of expert targets that are rows of one HF expert weight W [E, N, K] (home). Returns the weight with
        the targets' rows dequantized (other rows unchanged), at home."""
        for t in targets:
            if len(t.parts) != 1 or t.cols is not None:
                raise ValueError(f"{t.name}: expert targets must be rows of one weight")
        count, sumsq = moe.expert_stats(W.shape[0], k, inputs, routing, self.plan.primary)
        own = moe.importance(count, sumsq)
        fb = torch.where(count.unsqueeze(-1) > 0, own, torch.ones_like(own))
        min_tokens = k if self.args.min_expert_tokens is None else self.args.min_expert_tokens
        N = W.shape[1]
        parts = []
        for t in targets:
            rows = t.parts[0][1]
            same = len(rows) == N and np.array_equal(rows, np.arange(N))
            parts.append(moe.Part(t.name, None if same else torch.as_tensor(rows), self.choosers[t.qtype]))
        t0 = time.time()
        res, Wq = moe.quantize(self.plan, W, parts, inputs, count, fb, min_tokens=min_tokens,
                               damp=self.args.gptq_damp, blocksize=self.args.gptq_blocksize,
                               batch=self.args.expert_batch)
        sec = time.time() - t0
        for t in targets:
            r = res[t.name]
            r.stats["count"] = count
            self._record(t, r, sec, {"fallback_experts": int(r.stats["fallback"].sum())})
        return Wq


# ---------------------------------------------------------------------------------------------------- cache


def save_layer(cache, L, results, meta):
    from safetensors.torch import save_file
    out = {}
    for name, r in results.items():
        out[f"{name}.idx"] = (r.idx[..., 0::2] | (r.idx[..., 1::2] << 4)).contiguous()
        out[f"{name}.scale"] = r.scale
        for k in ("dh", "ls"):
            if getattr(r, k) is not None:
                out[f"{name}.{k}"] = getattr(r, k)
        if "fallback" in r.stats:
            out[f"{name}.fallback"] = r.stats["fallback"].to(torch.uint8)
            out[f"{name}.count"] = r.stats["count"]
    out = {k: v.cpu().clone() for k, v in out.items()}
    tmp = cache / f".layer_{L:02d}.safetensors"
    save_file(out, tmp, metadata={"meta": json.dumps(meta)})
    os.replace(tmp, cache / f"layer_{L:02d}.safetensors")
    (cache / f"layer_{L:02d}.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_layer(cache, L):
    """({GGUF tensor name: gptq.Result} on CPU, meta) for a cached layer, or None."""
    from safetensors import safe_open
    p = Path(cache) / f"layer_{L:02d}.safetensors"
    if not p.is_file():
        return None
    out = {}
    with safe_open(p, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["meta"])
        keys = set(f.keys())
        get = (lambda k: f.get_tensor(k) if k in keys else None)
        for name in meta["targets"]:
            packed = f.get_tensor(f"{name}.idx")
            idx = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
            out[name] = gptq.Result(idx, f.get_tensor(f"{name}.scale"), get(f"{name}.dh"), get(f"{name}.ls"))
    return out, meta


# ---------------------------------------------------------------------------------------------------- calibrate


def choosers_for(args):
    nl = "own" if args.quantizer == "gptq-own" else "ggml-nl"
    mk = lambda n, f: iq4.make_chooser(n, f, steps=args.steps, refit=args.refit, fma=args.fma)   # noqa: E731
    return {"IQ4_XS": mk("ggml-xs", "xs"), "IQ4_NL": mk(nl, "fp16")}


def prepare_layer(args, index, ad, L, layer, get, cached, quant):
    """Pick each GGUF tensor's layout, then set the forward weights: cached GPTQ results, the GGUF's own values
    (--forward-others gguf) or BF16. Returns the targets to GPTQ now and the layer's GGUF types."""
    names = index.layer_tensors(L)
    targets = {n: gguf_map.pick(index, c, get) for n, c in ad.candidates(L, names).items()}
    unmapped = sorted(n for n, q in names.items() if q in gguf_map.IQ4_TYPES and n not in targets)
    if unmapped:
        raise ValueError(f"layer {L}: IQ4 tensors without a known HF layout: {unmapped}")
    iq4_names = {n for n, t in targets.items() if t.qtype in gguf_map.IQ4_TYPES}
    if cached is not None and set(cached) != iq4_names:
        raise ValueError(f"layer {L}: cache holds {sorted(cached)}, the GGUF's IQ4 tensors are {sorted(iq4_names)}")
    active, others = [], {}
    for n, t in targets.items():
        if cached is not None and n in cached:
            t.scatter(cached[n].dequant()[0] if not t.experts else cached[n].dequant(), get)
        elif quant and n in iq4_names:
            active.append(t)
        elif args.forward_others == "gguf":
            try:
                w = index.full(n)
            except (NotImplementedError, ValueError, KeyError) as e:
                others[n] = f"bf16 ({type(e).__name__})"
                continue
            t.scatter(w, get)
            others[n] = "gguf"
        else:
            others[n] = "bf16"
    return targets, active, others


def calibrate(args):
    ad = adapter_for(args.snapshot)
    tc = ad.tc
    plan = plan_from_args(args, lambda s: ad.estimate_gib(args, s))
    P = plan.primary
    if P.type == "cuda":
        torch.set_default_device(P)          # transformers' layer code creates tensors without a device
    determinism()
    index = gguf_map.GGUFIndex(args.src_gguf)
    if index.arch not in ad.archs:
        raise ValueError(f"GGUF arch {index.arch} is not handled by this adapter")
    if index.n_layers < tc.num_hidden_layers:
        raise ValueError(f"GGUF has {index.n_layers} blocks, the checkpoint {tc.num_hidden_layers} layers")
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    choosers = choosers_for(args)
    layers = layer_ranges(args.layers, tc.num_hidden_layers)
    last = args.stop_after if args.stop_after is not None else max(layers, default=-1)
    if last < 0:
        raise ValueError("nothing to do: no --layers")
    ids = calib_tokens(args, tc.vocab_size)
    S, T = ids.shape
    src = Path(args.src_gguf)
    run_cfg = {k: v for k, v in vars(args).items() if k in (
        "quantizer", "gptq_damp", "gptq_blocksize", "min_expert_tokens", "seq_len", "steps", "refit", "fma",
        "forward_others")}
    run_cfg.update(sequences=S, calib_files=[str(p) for p in args.calib_file], src_gguf=src.name,
                   src_gguf_bytes=src.stat().st_size, tokens_sha=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    log(f"calibration: {S} x {T} tokens, layers 0..{last} ({len(layers)} GPTQ), {args.quantizer}, GGUF "
        f"{src.name} ({index.arch}), damp {args.gptq_damp}, blocksize {args.gptq_blocksize}, "
        f"{torch.get_num_threads()} threads, {plan.describe()}, estimated peak "
        f"{ad.estimate_gib(args, plan.stream)} GiB per GPU")
    state_file = cache / "state.pt"
    start, h = 0, None
    if args.resume and state_file.is_file():
        saved = torch.load(state_file, map_location="cpu")
        if saved["run"] != run_cfg:
            raise ValueError("cache was made with other settings; use a new --cache or drop --resume")
        start, h = saved["next_layer"], plan.to_home(saved["h"])
        log(f"resuming at layer {start}")
    if h is None:
        h = plan.to_home(ad.embedding(ids))
    ctxs = ad.contexts(ids, args.batch_seqs, P)
    for L in range(start, last + 1):
        t0 = time.time()
        plan.reset_peak()
        layer = ad.build_layer(L, torch.device("cpu") if plan.stream else P)
        ex = ad.place(layer, plan)
        get = ad.getter(layer, ex)
        quant = L in layers
        got = load_layer(cache, L) if quant else None
        cached, meta_c = got if got is not None else (None, None)
        if meta_c is not None and meta_c["run"]["quantizer"] != args.quantizer:
            raise ValueError(f"layer {L} cache is {meta_c['run']['quantizer']}, asked {args.quantizer}")
        targets, active, others = prepare_layer(args, index, ad, L, layer, get, cached, quant)
        eng = Engine(args, plan, choosers, layer)
        with torch.no_grad():
            h = ad.run_layer(eng, layer, ex, get, h, ctxs, active)
        del layer, ex
        if active:
            meta = {"layer": L, "run": run_cfg, "layer_type": ad.layer_type(L), **eng.receipt,
                    "forward_others": others, "seconds_total": round(time.time() - t0, 1),
                    "peak_gpu_gib": plan.peak_gib(), "devices": plan.describe()}
            save_layer(cache, L, eng.results, meta)
        err = {k: round(v, 4) for k, v in eng.receipt.items() if k.endswith("rel_error")}
        log(f"layer {L} ({ad.layer_type(L)}) done in {time.time() - t0:.0f} s: "
            + (f"GPTQ {len(active)} tensors" if active else ("cached" if cached else "forward only"))
            + (f", {err}" if err else "") + (f", peak GPU {plan.peak_gib()} GiB" if plan.cuda else ""))
        if args.resume and L < last:
            torch.save({"run": run_cfg, "next_layer": L + 1, "h": h.cpu()}, state_file.with_suffix(".tmp"))
            os.replace(state_file.with_suffix(".tmp"), state_file)
    if args.save_final is not None:
        torch.save(h.cpu(), args.save_final)
    if state_file.is_file():
        state_file.unlink()
    return h


# ---------------------------------------------------------------------------------------------------- outputs


def write_gguf(args):
    from alexct_quant import gguf_out
    index = gguf_map.GGUFIndex(args.src_gguf)
    replace = {}
    for p in sorted(Path(args.cache).glob("layer_*.json")):
        meta = json.loads(p.read_text())
        L = meta["layer"]
        if meta["run"]["src_gguf_bytes"] != Path(args.src_gguf).stat().st_size:
            raise ValueError(f"layer {L} was calibrated against another GGUF ({meta['run']['src_gguf']})")
        for name, rec in meta["targets"].items():
            if index.qtype(name) != rec["qtype"]:
                raise ValueError(f"{name}: GGUF has {index.qtype(name)}, cache {rec['qtype']}")

            def produce(L=L, name=name, q=rec["qtype"]):
                res, _ = load_layer(args.cache, L)
                return gguf_out.ggml_blocks(res[name], q)
            replace[name] = gguf_out.Replacement(rec["qtype"], produce)
    if not replace:
        raise ValueError("no cached layers")
    log(f"writing {len(replace)} GPTQ tensors into a copy of {args.src_gguf}")
    gguf_out.write_gguf(args.src_gguf, args.out, replace,
                        {"alexct.quant.gptq": "GPTQ on the IQ4_NL codebook (tools/alexct_quant, alexct_gptq.py), "
                         "cache " + Path(args.cache).name}, progress=log)


def info(args):
    for p in sorted(Path(args.cache).glob("layer_*.json")):
        m = json.loads(p.read_text())
        t = m.get("tokens_per_expert")
        fb = {n.split(".")[2]: v["fallback_experts"] for n, v in m["targets"].items() if "fallback_experts" in v}
        print(f"layer {m['layer']:2d} {m['layer_type']:17s} {len(m['targets'])} tensors "
              f"({', '.join(sorted({v['qtype'] for v in m['targets'].values()}))}), {m['seconds_total']} s"
              + (f"; tokens/expert min {t['min']} median {t['median']:.0f} zero {t['zero']}; fallback {fb}"
                 if t else "") + (f"; peak GPU {m['peak_gpu_gib']} GiB" if m.get("peak_gpu_gib") else ""))


def mem(args):
    ad = adapter_for(args.snapshot, weights=False)
    print(json.dumps({"resident_gib": ad.estimate_gib(args, False), "stream_gib": ad.estimate_gib(args, True)}))


# ---------------------------------------------------------------------------------------------------- CLI


def add_args(p):
    p.add_argument("--quantizer", choices=CHOICES, default="gptq-ggml-xs",
                   help="IQ4_XS tensors always use ggml-xs; this picks the IQ4_NL search (ggml-nl, or own)")
    p.add_argument("--gptq-damp", type=float, default=0.01)
    p.add_argument("--gptq-blocksize", type=int, default=256)
    p.add_argument("--calib-tokens", type=int, default=64 * 2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--calib-file", action="append", help="text (.txt), or token ids (.npy / .json); repeatable")
    p.add_argument("--tokenizer", help="tokenizer dir (default: the snapshot)")
    p.add_argument("--min-expert-tokens", type=int, default=None,
                   help="experts with fewer routed tokens use the direct search (default: K)")
    p.add_argument("--layers", default="all", help="layers to GPTQ, e.g. 0-4; later layers are not run")
    p.add_argument("--forward-others", choices=("gguf", "bf16"), default="gguf",
                   help="weights of non-GPTQ tensors in the forward: the GGUF's dequantized values, or BF16")
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--expert-batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--refit", type=int, default=2)
    p.add_argument("--fma", action="store_true")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    add_device_args(p)
    p.add_argument("--resume", action="store_true", help="checkpoint the hidden state after each layer; resume")
    p.add_argument("--check-error", action="store_true", help="log each layer's MLP / routed-output error")
    p.add_argument("--save-final", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("snapshot", type=Path)
    c.add_argument("--src-gguf", type=Path, required=True)
    c.add_argument("--cache", type=Path, required=True)
    add_args(c)
    g = sub.add_parser("gguf")
    g.add_argument("--cache", type=Path, required=True)
    g.add_argument("--src-gguf", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("info")
    i.add_argument("--cache", type=Path, required=True)
    m = sub.add_parser("mem")
    m.add_argument("snapshot", type=Path)
    for k, v in (("--calib-tokens", 64 * 2048), ("--seq-len", 2048), ("--batch-seqs", 4), ("--expert-batch", 16)):
        m.add_argument(k, type=int, default=v)
    args = p.parse_args(argv)
    if args.cmd == "calibrate":
        if not args.calib_file:
            raise SystemExit("--calib-file is required")
        torch.set_num_threads(args.threads)
        return calibrate(args)
    return {"gguf": write_gguf, "info": info, "mem": mem}[args.cmd](args)


if __name__ == "__main__":
    main()
