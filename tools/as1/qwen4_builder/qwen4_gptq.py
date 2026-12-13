#!/usr/bin/env python3
"""qwen4_gptq.py (Claude Duet, 2026-12-13): sequential GPTQ calibration of the Qwen4 routed experts on CPU, using the
model-agnostic core in tools/alexct_quant (GPTQ on the IQ4_NL codebook) and transformers' own Qwen4 decoder layer
(transformers.models.qwen4_exp, the reference forward; Qwen4Moe* subclasses it).

Pipeline (one decoder layer in memory at a time, fp32 on CPU):
  embed -> repeat over hc streams -> for each layer L:
    A  PLE (if any) -> attention hyper-connection -> GDN or QSA attention -> combine -> MLP hyper-connection mix
       = MoE input x [T, 2048]; router top-k per token (the model's own gate)
    B  H_gu[e] = sum x x^T over tokens routed to e; GPTQ gate_up [E, 1024, 2048] (gate and up share H)
    C  a = silu(x Wg_q^T) * (x Wu_q^T) with the *quantized* gate/up; H_down[e] = sum a a^T; GPTQ down [E, 2048, 512]
    D  routed output with the quantized experts + gated shared expert (BF16, untouched) -> combine -> next layer
  So every layer sees inputs that went through the already quantized earlier layers (sequential GPTQ).
  Experts with fewer than --min-expert-tokens (default K) routed tokens use the direct (diagonal) search: importance from
  --imatrix (the builder's pinned llama.cpp imatrix, as today) when given, else mean x^2 of the calibration tokens.

Subcommands
  calibrate SNAPSHOT --cache DIR ...   writes DIR/layer_LL.safetensors (+ .json receipt) per layer, resumable
  gguf --cache DIR --src-gguf IN --out OUT   llama.cpp GGUF with the cached experts (IQ4_XS for ggml-xs, else IQ4_NL)
  info --cache DIR                      summary of the cache (tokens per expert, fallbacks, loss)
The vLLM CT checkpoint: qwen4_iq4nl_ct.py --quantizer gptq-ggml-xs --gptq-cache DIR (runs calibrate first for missing
layers when given --gptq-snapshot-calibrate). See DUET-HANDOFF.md for the commands.

Scale format (--format) must match the target, because GPTQ propagates the error of the value that is served:
  bf16  CT observer alexct_iq4nl (4.5 bpw)                    own / ggml-nl / ggml-xs
  fp32  CT observer alexct_iq4xs (exact scale)                own / ggml-nl / ggml-xs
  fp16  GGUF IQ4_NL (and CT fp32, exactly)                    own / ggml-nl
  xs    GGUF IQ4_XS (and CT alexct_iq4xs, exactly)            ggml-xs
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # Alex_C.T: --device cuda:N = nvidia-smi index N (never a production card by accident)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1]
sys.path.insert(0, str(TOOLS))
from alexct_quant import gptq, iq4  # noqa: E402

LAYER_PREFIX = "model.language_model.layers.{}."
EMBED = "model.language_model.embed_tokens.weight"
CHOICES = ("gptq-own", "gptq-ggml-xs", "gptq-ggml-nl")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def layer_ranges(text, n):
    if text in (None, "", "all"):
        return list(range(n))
    if text == "none":
        return []
    out = []
    for r in text.split(","):
        lo, _, hi = r.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return sorted(set(out))


# ---------------------------------------------------------------------------------------------------- weights


class SafeTensorsMap:
    """Lazy reads from a sharded safetensors snapshot: whole tensors via safetensors, rows via numpy memmap."""

    DT = {"BF16": (np.uint16, torch.bfloat16), "F16": (np.float16, None), "F32": (np.float32, None),
          "I64": (np.int64, None), "I32": (np.int32, None)}

    def __init__(self, root):
        self.root = Path(root)
        index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.where = index["weight_map"]
        self._hdr = {}
        self._mm = {}

    def header(self, shard):
        if shard not in self._hdr:
            with open(self.root / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._hdr[shard] = (8 + n, json.loads(f.read(n)))
        return self._hdr[shard]

    def shape(self, name):
        return self.header(self.where[name])[1][name]["shape"]

    def get(self, name, dtype=torch.float32):
        from safetensors import safe_open
        with safe_open(self.root / self.where[name], framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
            return t.to(dtype) if dtype is not None and t.is_floating_point() else t

    def rows(self, name, idx):
        """Rows idx (sorted int64 numpy) of a 2-D tensor, as float32 torch [len(idx), cols]."""
        shard = self.where[name]
        base, hdr = self.header(shard)
        meta = hdr[name]
        npdt, tdt = self.DT[meta["dtype"]]
        if shard not in self._mm:
            self._mm[shard] = np.memmap(self.root / shard, dtype=np.uint8, mode="r")
        lo, hi = meta["data_offsets"]
        arr = self._mm[shard][base + lo:base + hi].view(npdt).reshape(meta["shape"])
        out = np.ascontiguousarray(arr[idx])
        t = torch.from_numpy(out.view(np.int16) if tdt is torch.bfloat16 else out)
        return (t.view(torch.bfloat16) if tdt is torch.bfloat16 else t).float()


_DEV = torch.device("cpu")   # Alex_C.T 2026-12-13: --device (cuda runs the layer forward, H and GPTQ on a GPU)


class ShardedRows(torch.nn.Module):
    """Stands in for the PLE n-gram nn.Embedding (~95 GiB in full): reads only the rows a forward asks for from the
    checkpoint shards '<prefix>.shard_{i}.weight' concatenated along dim 0 (transformers' Concatenate converter)."""

    def __init__(self, st, prefix):
        super().__init__()
        self.st = st
        names = sorted((n for n in st.where if n.startswith(prefix + ".shard_") and n.endswith(".weight")),
                       key=lambda n: int(n[len(prefix) + 7:-7]))
        if not names:
            raise KeyError(f"no shards for {prefix}")
        self.names = names
        sizes = [st.shape(n)[0] for n in names]
        self.starts = np.cumsum([0] + sizes)
        self.dim = st.shape(names[0])[1]
        self.weight = torch.empty(0)            # plain attribute: transformers reads .weight.device

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq.size and uniq[-1] >= self.starts[-1]:
            raise IndexError("n-gram id beyond the checkpoint table")
        out = torch.empty(uniq.size, self.dim, device="cpu")   # rows come from CPU memmaps
        shard = np.searchsorted(self.starts, uniq, side="right") - 1
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            out[torch.from_numpy(sel)] = self.st.rows(self.names[s], uniq[sel] - self.starts[s])
        return out[torch.from_numpy(inv)].view(*ids.shape, self.dim).to(_DEV)


def text_config(snapshot):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(snapshot, trust_remote_code=False)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    tc._attn_implementation = "eager"
    return tc


def build_layer(tc, L, st):
    """transformers' decoder layer L in fp32 with the snapshot's weights (PLE table replaced by ShardedRows)."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m
    with torch.device("meta"):
        layer = m.Qwen4ExpTextDecoderLayer(tc, L)
    prefix = LAYER_PREFIX.format(L)
    ple_prefix = prefix + "ple.ple_embedding.ngram_embedding"
    sd = {}
    for name in st.where:
        if not name.startswith(prefix) or name.startswith(ple_prefix + ".shard_"):
            continue
        sd[name[len(prefix):]] = st.get(name, None)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ShardedRows(st, ple_prefix)
    layer = layer.to_empty(device=_DEV).float()
    params = dict(layer.state_dict())
    computed = {k for k in params if k.startswith("ple.ple_embedding.") and k.split(".")[-1] in (
        "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")}
    missing = set(params) - set(sd) - computed
    extra = set(sd) - set(params)
    if missing or extra:
        raise KeyError(f"layer {L}: missing {sorted(missing)[:6]} unexpected {sorted(extra)[:6]}")
    for k, v in params.items():
        if k in sd:
            v.copy_(sd[k].to(v.dtype))
    if layer.ple is not None:                    # buffers: from the checkpoint if present, else recomputed exactly
        emb = layer.ple.ple_embedding
        for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            if "ple.ple_embedding." + k not in sd:
                ref = {"layer_multipliers": m._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size,
                                                                       emb.ple_layer_index, emb.seed),
                       "ngram_heads_vocab_sizes": torch.tensor(emb.head_vocab_sizes, dtype=torch.long),
                       "ngram_heads_offsets": torch.tensor(emb.head_offsets, dtype=torch.long)}[k]
                getattr(emb, k).copy_(ref)
    layer.eval()
    return layer


# ---------------------------------------------------------------------------------------------------- forward


class Context:
    """Per-batch inputs shared by every layer (mirrors Qwen4ExpTextModel.forward without cache or padding)."""

    def __init__(self, tc, ids):
        from transformers.masking_utils import create_compression_mask
        from transformers.models.qwen4_exp import modeling_qwen4_exp as m
        self.ids = ids
        B, T = ids.shape
        dummy = torch.empty(B, T, 1)
        self.mask = create_compression_mask(config=tc, inputs_embeds=dummy, attention_mask=None, cache=None)
        rot = m.Qwen4ExpTextRotaryEmbedding(config=tc)
        pos = torch.arange(T).view(1, 1, -1).expand(3, B, -1)
        self.pe = rot(dummy, pos)


def attention_half(layer, h, ctx):
    """Qwen4ExpTextDecoderLayer.forward up to the MoE: returns (moe input x, hyper input, injection weights)."""
    if layer.ple is not None:
        h = h + layer.ple(h, ctx.ids, None, conv_mask=None)
    a, hyper, inj = layer.attn_hyper_connection(h)
    if layer.layer_type == "linear_attention":
        a = layer.linear_attn(a, cache=None, attention_mask=None)
    else:
        a, _ = layer.self_attn(a, ctx.pe, attention_mask=ctx.mask, cache=None)
    h = hyper + (a.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    return layer.mlp_hyper_connection(h)


def combine(hyper, inj, out):
    return hyper + (out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def shared_expert(mlp, x):
    return torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)


def routed(x, topi, topw, wgu, wd, act, chunk=None):
    """sum_k w_k * down_e(act(gate_e x) * up_e x) for x [T, H] with the given expert weights (fp32)."""
    T = x.shape[0]
    out = torch.zeros_like(x)
    I = wd.shape[-1]
    flat = topi.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = torch.arange(T).repeat_interleave(topi.shape[1])[order]
    wts = topw.reshape(-1)[order]
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    s = 0
    for e, c in zip(experts.tolist(), counts.tolist()):
        t = tok[s:s + c]
        gu = x[t] @ wgu[e].t()
        y = (act(gu[:, :I]) * gu[:, I:]) @ wd[e].t()
        out.index_add_(0, t, y * wts[s:s + c].unsqueeze(-1))
        s += c
    return out


# ---------------------------------------------------------------------------------------------------- calibration


def chooser_for(args):
    name = args.quantizer.removeprefix("gptq-")
    return iq4.make_chooser(name, args.format, steps=args.steps, refit=args.refit, fma=args.fma)


def tokens(args, tc):
    """[S, seq_len] int64 calibration tokens from --calib-file (.txt tokenized with the snapshot's tokenizer,
    .npy / .json token ids); sequences are taken evenly across the corpus."""
    n_seq = max(1, args.calib_tokens // args.seq_len)
    files = [Path(p) for p in args.calib_file]
    ids = []
    for p in files:
        if p.suffix == ".npy":
            ids.append(np.load(p).reshape(-1))
        elif p.suffix == ".json":
            ids.append(np.asarray(json.loads(p.read_text())).reshape(-1))
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer or args.snapshot)
            ids.append(np.asarray(tok(p.read_text(encoding="utf-8"))["input_ids"]))
    ids = np.concatenate(ids).astype(np.int64)
    have = ids.size // args.seq_len
    if have == 0:
        raise ValueError(f"calibration corpus has {ids.size} tokens < one sequence of {args.seq_len}")
    if have < n_seq:
        log(f"note: corpus gives {have} sequences of {args.seq_len}, asked for {n_seq}; using {have}")
        n_seq = have
    pick = np.linspace(0, have - 1, n_seq).round().astype(np.int64)
    seqs = ids[:have * args.seq_len].reshape(have, args.seq_len)[pick]
    if (seqs >= tc.vocab_size).any() or (seqs < 0).any():
        raise ValueError("token id outside the vocabulary")
    return torch.from_numpy(seqs)


def fallback_importance(args, L, projection, k, own_imp, count):
    """Importance for experts below --min-expert-tokens: the builder's imatrix rule when --imatrix is given (llama.cpp
    statistics, 1% floor, ones for unobserved), else mean x^2 of our calibration tokens (ones for unseen)."""
    E = own_imp.shape[0]
    if args.stats is not None:
        if args.stats.base(L, projection) not in args.stats.counts:
            args.stats.verify_projection(L, projection)
        rows = []
        for e in range(E):
            v = args.stats.importance(L, projection, e, k)
            rows.append(torch.ones(k) if v is None else torch.tensor(v, dtype=torch.float32))
        return torch.stack(rows)
    return torch.where(count.unsqueeze(-1) > 0, own_imp, torch.ones_like(own_imp))


def save_layer(cache, L, res, meta):
    from safetensors.torch import save_file
    out = {}
    for proj, r in res.items():
        idx = r.idx
        out[f"{proj}.idx"] = (idx[..., 0::2] | (idx[..., 1::2] << 4)).contiguous()     # two codes per byte
        out[f"{proj}.scale"] = r.scale.contiguous()
        if r.dh is not None:
            out[f"{proj}.dh"] = r.dh.contiguous()
        if r.ls is not None:
            out[f"{proj}.ls"] = r.ls.contiguous()
        out[f"{proj}.fallback"] = r.stats["fallback"].to(torch.uint8)
        out[f"{proj}.count"] = r.stats["count"]
    out = {k: v.cpu().contiguous() for k, v in out.items()}
    tmp = cache / f".layer_{L:02d}.safetensors"
    save_file(out, tmp, metadata={"meta": json.dumps(meta)})
    os.replace(tmp, cache / f"layer_{L:02d}.safetensors")
    (cache / f"layer_{L:02d}.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_layer(cache, L):
    """{proj: gptq.Result} and meta for a cached layer, or None."""
    from safetensors import safe_open
    p = Path(cache) / f"layer_{L:02d}.safetensors"
    if not p.is_file():
        return None
    out = {}
    with safe_open(p, framework="pt") as f:
        meta = json.loads(f.metadata()["meta"])
        keys = set(f.keys())
        for proj in ("gate_up", "down"):
            packed = f.get_tensor(f"{proj}.idx").to(_DEV)      # Alex_C.T: resume on GPU (dequant grid lives on _DEV)
            idx = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
            get = (lambda k: f.get_tensor(k) if k in keys else None)
            out[proj] = gptq.Result(idx, f.get_tensor(f"{proj}.scale").to(_DEV), get(f"{proj}.dh"), get(f"{proj}.ls"),
                                    {"fallback": f.get_tensor(f"{proj}.fallback").bool(),
                                     "count": f.get_tensor(f"{proj}.count")})
    return out, meta


def quantize_projection(args, L, proj, W, acc, chooser):
    k = W.shape[-1]
    imp_own = acc.importance()
    projection = "down_proj" if proj == "down" else "gate_proj"     # gate and up share the imatrix input rows
    fb_imp = fallback_importance(args, L, projection, k, imp_own, acc.count)
    t0 = time.time()
    min_tokens = k if args.min_expert_tokens is None else args.min_expert_tokens
    r = gptq.quantize_experts(W, acc.H, acc.count, chooser, min_tokens=min_tokens, fallback_imp=fb_imp,
                              damp=args.gptq_damp, blocksize=args.gptq_blocksize, batch=args.expert_batch)
    r.stats["count"] = acc.count.clone()
    r.stats["seconds"] = time.time() - t0
    return r


def direct_projection(W, acc, chooser):
    imp = torch.where(acc.count.unsqueeze(-1) > 0, acc.importance(), torch.ones(W.shape[0], W.shape[-1]))
    return gptq.quantize_direct(W, imp, chooser)


def calibrate(args):
    global _DEV
    _DEV = torch.device(getattr(args, "device", "cpu"))
    if _DEV.type == "cuda":
        torch.cuda.set_device(_DEV)
        torch.set_default_device(_DEV)
    # Alex_C.T: same output on every device -> no TF32, highest fp32 matmul precision, deterministic kernels
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    tc = text_config(args.snapshot)
    st = SafeTensorsMap(args.snapshot)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    chooser = chooser_for(args)
    layers = layer_ranges(args.layers, tc.num_hidden_layers)
    last = args.stop_after if args.stop_after is not None else max(layers, default=-1)
    if last < 0:
        raise ValueError("nothing to do: no --layers")
    ids = tokens(args, tc)
    S, T = ids.shape
    log(f"calibration: {S} x {T} tokens, layers 0..{last} ({len(layers)} GPTQ), {args.quantizer} "
        f"format {args.format}, damp {args.gptq_damp}, blocksize {args.gptq_blocksize}, min tokens "
        f"{args.min_expert_tokens or 'K'}, {torch.get_num_threads()} threads")
    run_cfg = {k: v for k, v in vars(args).items() if k in (
        "quantizer", "format", "gptq_damp", "gptq_blocksize", "min_expert_tokens", "seq_len", "steps", "refit",
        "fma", "forward_unselected")}
    run_cfg.update(sequences=S, calib_files=[str(p) for p in args.calib_file], imatrix=bool(args.imatrix),
                   tokens_sha=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    state_file = cache / "state.pt"
    start = 0
    h = None
    if args.resume and state_file.is_file():
        saved = torch.load(state_file, map_location=_DEV)
        if saved["run"] != run_cfg:
            raise ValueError("cache was made with other settings; use a new --cache or drop --resume")
        start, h = saved["next_layer"], saved["h"]
        log(f"resuming at layer {start}")
    if h is None:
        emb = st.get(EMBED, torch.float32)
        h = emb[ids.cpu()].repeat(1, 1, tc.hc_count).to(_DEV)          # [S, T, hc * H]
        del emb
    ctxs = [Context(tc, ids[b:b + args.batch_seqs].to(_DEV)) for b in range(0, S, args.batch_seqs)]
    for L in range(start, last + 1):
        t0 = time.time()
        layer = build_layer(tc, L, st)
        quant = L in layers
        cached = load_layer(cache, L) if quant else None
        xs, hyps, injs = [], [], []
        with torch.no_grad():
            for b, ctx in zip(range(0, S, args.batch_seqs), ctxs):
                x, hyper, inj = attention_half(layer, h[b:b + args.batch_seqs], ctx)
                xs.append(x.reshape(-1, x.shape[-1]))
                hyps.append(hyper)
                injs.append(inj)
            del h
            x = torch.cat(xs)
            del xs
            _, topw, topi = layer.mlp.gate(x)
            ta = time.time()
            E = layer.mlp.experts.num_experts
            act = layer.mlp.experts.act_fn
            wgu = layer.mlp.experts.gate_up_proj.data
            wd = layer.mlp.experts.down_proj.data
            I = wd.shape[-1]
            meta = None
            if quant and cached is not None:
                res, meta = cached
                for k in ("quantizer", "format"):
                    if meta["run"][k] != run_cfg[k]:
                        raise ValueError(f"layer {L} cache has {k}={meta['run'][k]}, asked {run_cfg[k]}")
                wgu_q, wd_q = res["gate_up"].dequant().to(_DEV), res["down"].dequant().to(_DEV)
                log(f"layer {L}: cached")
            elif quant or args.forward_unselected == "direct":
                acc = gptq.HessianAccumulator(E, x.shape[-1], device=_DEV)
                acc.add(x, topi)
                if quant:
                    r_gu = quantize_projection(args, L, "gate_up", wgu, acc, chooser)
                else:
                    r_gu = direct_projection(wgu, acc, chooser)
                del acc
                wgu_q = r_gu.dequant()
                # down input: SwiGLU of the quantized gate/up
                acc_d = gptq.HessianAccumulator(E, I, device=_DEV)
                flat = topi.reshape(-1)
                order = torch.argsort(flat, stable=True)
                tok = torch.arange(x.shape[0]).repeat_interleave(topi.shape[1])[order]
                experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
                s = 0
                for e, c in zip(experts.tolist(), counts.tolist()):
                    gu = x[tok[s:s + c]] @ wgu_q[e].t()
                    acc_d.add_dense(e, act(gu[:, :I]) * gu[:, I:])
                    s += c
                if quant:
                    r_d = quantize_projection(args, L, "down", wd, acc_d, chooser)
                else:
                    r_d = direct_projection(wd, acc_d, chooser)
                wd_q = r_d.dequant()
                if quant:
                    fb = {p: int(r.stats["fallback"].sum()) for p, r in (("gate_up", r_gu), ("down", r_d))}
                    cnt = acc_d.count
                    meta = {"layer": L, "run": run_cfg, "layer_type": layer.layer_type,
                            "tokens": int(x.shape[0]), "top_k": int(topi.shape[1]),
                            "tokens_per_expert": {"min": int(cnt.min()), "median": float(cnt.float().median()),
                                                  "max": int(cnt.max()), "zero": int((cnt == 0).sum()),
                                                  "histogram_log2": np.bincount(
                                                      np.floor(np.log2(cnt.cpu().numpy() + 1)).astype(int)).tolist()},
                            "fallback_experts": fb,
                            "gptq_loss_sum": {p: float(np.nansum(r.stats["gptq_loss"].cpu().numpy()))
                                              for p, r in (("gate_up", r_gu), ("down", r_d))},
                            "damp_raised": {p: int((r.stats["damp"] > args.gptq_damp * 1.5).sum())
                                            for p, r in (("gate_up", r_gu), ("down", r_d))},
                            "seconds": {"forward_attention": round(ta - t0, 1),
                                        "gptq_gate_up": round(r_gu.stats["seconds"], 1),
                                        "gptq_down": round(r_d.stats["seconds"], 1)}}
                    save_layer(cache, L, {"gate_up": r_gu, "down": r_d}, meta)
                del acc_d
            else:
                wgu_q, wd_q = wgu, wd
            out = routed(x, topi, topw, wgu_q, wd_q, act) + shared_expert(layer.mlp, x)
            if quant and args.check_error:
                ref = routed(x, topi, topw, wgu, wd, act)
                rel = float((out - shared_expert(layer.mlp, x) - ref).norm() / ref.norm())
                meta = meta or {}
                meta["routed_output_rel_error"] = rel
                log(f"layer {L}: routed output rel. error {rel:.4f}")
            # Alex_C.T: free the fp32 + dequantized experts of this layer before the next hidden state is built
            # (a 131072-token run OOMed a 24 GB 3090 here at layer 2: 4 GiB cat on top of ~18 GiB live)
            wgu_q = wd_q = wgu = wd = r_gu = r_d = ref = None
            out = out.view(S, T, -1)
            h = torch.cat([combine(hyps[i], injs[i], out[b:b + args.batch_seqs])
                           for i, b in enumerate(range(0, S, args.batch_seqs))])
            del hyps, injs, x, out
        del layer
        log(f"layer {L} done in {time.time() - t0:.0f} s" + (
            f" (fallback experts {meta['fallback_experts']})" if meta and "fallback_experts" in meta else ""))
        if args.resume and L < last:
            torch.save({"run": run_cfg, "next_layer": L + 1, "h": h}, state_file.with_suffix(".tmp"))
            os.replace(state_file.with_suffix(".tmp"), state_file)
    if args.save_final is not None:
        torch.save(h, args.save_final)
    if state_file.is_file():
        state_file.unlink()
    return h


# ---------------------------------------------------------------------------------------------------- outputs


def write_gguf(args):
    import gguf as _gguf  # noqa: F401  (gguf-py from llama.cpp, or pip gguf)
    from alexct_quant import gguf_out
    reader = _gguf.GGUFReader(str(args.src_gguf))
    names = {t.name for t in reader.tensors}
    n_layers = int(reader.fields[f"{reader.fields['general.architecture'].contents()}.block_count"].contents())
    replace = {}
    kinds = set()
    for L in range(n_layers):
        p = Path(args.cache) / f"layer_{L:02d}.safetensors"
        if not p.is_file():
            continue
        meta = json.loads((Path(args.cache) / f"layer_{L:02d}.json").read_text())
        qtype = "IQ4_XS" if meta["run"]["format"] == "xs" else "IQ4_NL"
        if qtype == "IQ4_NL" and meta["run"]["format"] != "fp16":
            raise ValueError(f"layer {L}: format {meta['run']['format']} cannot be written as GGUF (use fp16 or xs)")
        kinds.add(qtype)
        tn = gguf_out.expert_tensor_names(names, L)

        def part(L=L, proj="gate_up", rows=None, qtype=qtype):
            res, _ = load_layer(args.cache, L)
            r = res[proj]
            if rows is not None:
                r = gptq.Result(r.idx[:, rows], r.scale[:, rows], None if r.dh is None else r.dh[:, rows],
                                None if r.ls is None else r.ls[:, rows])
            return gguf_out.ggml_blocks(r, qtype)

        inter = None
        if "gate_up" in tn:
            replace[tn["gate_up"]] = gguf_out.Replacement(qtype, lambda L=L, q=qtype: part(L, "gate_up", None, q))
        else:
            inter = int(reader.tensors[[t.name for t in reader.tensors].index(tn["gate"])].shape[1])
            replace[tn["gate"]] = gguf_out.Replacement(qtype, lambda L=L, i=inter, q=qtype: part(L, "gate_up", slice(0, i), q))
            replace[tn["up"]] = gguf_out.Replacement(qtype, lambda L=L, i=inter, q=qtype: part(L, "gate_up", slice(i, 2 * i), q))
        replace[tn["down"]] = gguf_out.Replacement(qtype, lambda L=L, q=qtype: part(L, "down", None, q))
    if not replace:
        raise ValueError("no cached layers")
    log(f"writing {len(replace)} expert tensors ({', '.join(sorted(kinds))}) into a copy of {args.src_gguf}")
    gguf_out.write_gguf(args.src_gguf, args.out, replace,
                        {"alexct.quant.experts": "GPTQ on the IQ4_NL codebook (tools/alexct_quant), cache "
                         + Path(args.cache).name}, progress=log)


def info(args):
    for p in sorted(Path(args.cache).glob("layer_*.json")):
        m = json.loads(p.read_text())
        t = m["tokens_per_expert"]
        print(f"layer {m['layer']:2d} {m['layer_type']:17s} tokens/expert min {t['min']} median {t['median']:.0f} "
              f"max {t['max']} zero {t['zero']}; fallback {m['fallback_experts']}; secs {m['seconds']}")


def add_args(p):
    p.add_argument("--quantizer", choices=CHOICES, default="gptq-ggml-xs")
    p.add_argument("--format", choices=("bf16", "fp32", "fp16", "xs"), default=None,
                   help="served scale format (default: xs for ggml-xs, bf16 otherwise)")
    p.add_argument("--gptq-damp", type=float, default=0.01)
    p.add_argument("--gptq-blocksize", type=int, default=256)
    p.add_argument("--calib-tokens", type=int, default=128 * 2048)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--calib-file", action="append", help="text (.txt), or token ids (.npy / .json); repeatable")
    p.add_argument("--tokenizer", help="tokenizer dir (default: the snapshot)")
    p.add_argument("--min-expert-tokens", type=int, default=None,
                   help="experts with fewer routed tokens use the direct search (default: K, i.e. 2048 for gate/up and "
                        "512 for down; GPTQ from fewer tokens than inputs overfits the calibration text)")
    p.add_argument("--layers", default="all", help="layers to GPTQ, e.g. 0-4,35-39; later layers are not run")
    p.add_argument("--forward-unselected", choices=("direct", "bf16"), default="direct",
                   help="experts of layers outside --layers in the forward: direct search (quantized) or BF16")
    p.add_argument("--imatrix", type=Path, help="pinned llama.cpp imatrix for the fallback experts' importance")
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--expert-batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--refit", type=int, default=2)
    p.add_argument("--fma", action="store_true")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]: layer forward, H and GPTQ on that device")
    p.add_argument("--resume", action="store_true", help="checkpoint the hidden state after each layer; resume")
    p.add_argument("--check-error", action="store_true", help="log each layer's routed-output relative error")
    p.add_argument("--save-final", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)


def finish_args(args):
    if args.format is None:
        args.format = "xs" if args.quantizer == "gptq-ggml-xs" else "bf16"
    if not args.calib_file:
        raise SystemExit("--calib-file is required (e.g. the imatrix corpus plus a mixed WikiText/code/chat text)")
    args.stats = None
    torch.set_num_threads(args.threads)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("snapshot", type=Path)
    c.add_argument("--cache", type=Path, required=True)
    add_args(c)
    gg = sub.add_parser("gguf")
    gg.add_argument("--cache", type=Path, required=True)
    gg.add_argument("--src-gguf", type=Path, required=True)
    gg.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("info")
    i.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "calibrate":
        finish_args(args)
        if args.imatrix:
            sys.path.insert(1, str(HERE))
            import qwen4_routed_ct_native as base
            with base.calibration(args.imatrix) as stats:
                args.stats = stats
                return calibrate(args)
        return calibrate(args)
    if args.cmd == "gguf":
        return write_gguf(args)
    return info(args)


if __name__ == "__main__":
    main()
