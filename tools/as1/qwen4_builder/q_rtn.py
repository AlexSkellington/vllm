#!/usr/bin/env python3
"""q_rtn.py SRC_BF16 DST [--default 4:64] [--rule REGEX:BITS:GROUP ...] [--ignore REGEX ...]
(AS1, /root/quant-venv, 2026-11-21, Alex_C.T)

Saved RTN checkpoint = what Humming's online quantization does at every engine start, done once: weight-only symmetric
intB group-wise RTN of every 2-D Linear weight of a BF16 safetensors checkpoint, written in compressed-tensors
pack-quantized format with compressed-tensors' own calculate_qparams / quantize / pack_to_int32 (vLLM loads it with
CompressedTensorsWNA16; Humming kernels via --kernel-config linear_backend_per_quant mixed_precision=humming).
Model-agnostic: rules are regexes on the checkpoint tensor names (first match wins), the config groups carry the same
regexes plus vLLM's fused names (gate_up_proj, qkv_proj, in_proj_qkvz) so vLLM resolves the scheme of fused layers.

Default ignores: embeddings, lm_head, vision tower, GDN in_proj_a/in_proj_b, MoE router gates (mlp.gate,
shared_expert_gate) -- the same set Humming online quant and q_gptq.py leave in bf16.
Example (AS1 recipe B):
  q_rtn.py qwen38-bf16 q38-rtn-B --default 4:64 --rule '.*mtp.*:5:128' \
      --rule '.*layers\\.(4[89]|5[0-9]|6[0-3])\\.mlp\\.(gate|up)_proj.*:6:128'
Prints "QRTN-DONE <dst> <n> linears"."""
import argparse, json, math, os, re, shutil, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.quantization import QuantizationArgs
from compressed_tensors.quantization.utils.helpers import calculate_qparams
from compressed_tensors.quantization.lifecycle.forward import quantize

def pack_to_int32(value, num_bits):
    """Dense intB -> int32 packing along dim 1 (no padding bits), vendored from compressed-tensors 0.20.1
    (Apache-2.0). Older releases (0.17, bundled with the vLLM venv) pack 6-bit codes 5 per word, which vLLM's loader
    rejects (shape assert in load_merged_column_weight), so never use the installed one."""
    assert value.dtype is torch.int8 and value.ndim == 2 and 1 <= num_bits <= 8
    value = value.to(torch.int32) + (1 << (num_bits - 1))
    rows, cols = value.shape
    packed_cols = math.ceil(cols * num_bits / 32)
    padded = math.ceil(cols / 32) * 32
    if padded > cols:
        value = torch.nn.functional.pad(value, (0, padded - cols))
    groups = padded // 32
    vg = value.reshape(rows * groups, 32)
    out = torch.zeros(rows * groups, num_bits, dtype=torch.int32)
    bit_starts = torch.arange(32, dtype=torch.int32) * num_bits
    word = (bit_starts // 32).long(); off = bit_starts % 32
    out.scatter_add_(1, word.unsqueeze(0).expand(rows * groups, -1), vg << off.unsqueeze(0))
    ov = off + num_bits - 32; m = ov > 0
    if m.any():
        out.scatter_add_(1, (word[m] + 1).unsqueeze(0).expand(rows * groups, -1), vg[:, m] >> (num_bits - ov[m]).unsqueeze(0))
    return out.view(rows, groups * num_bits)[:, :packed_cols].contiguous()


DEF_IGNORE = [r".*embed_tokens.*", r".*lm_head.*", r".*visual.*", r".*in_proj_a\.", r".*in_proj_b\.",
              r".*mlp\.gate\.", r".*shared_expert_gate.*"]
# the same set as vLLM module names (config ignore is matched against modules, incl. the shards of fused layers)
CFG_IGNORE = ["lm_head", "re:.*visual.*", "re:.*in_proj_a$", "re:.*in_proj_b$", "re:.*in_proj_ba$", "re:.*mlp[.]gate$",
              "re:.*shared_expert_gate$"]
FUSE = [("gate_proj", "gate_up_proj"), ("up_proj", "gate_up_proj"), ("(gate|up)_proj", "gate_up_proj"),
        ("q_proj", "qkv_proj"), ("k_proj", "qkv_proj"), ("v_proj", "qkv_proj"),
        ("in_proj_qkv", "in_proj_qkvz"), ("in_proj_z", "in_proj_qkvz")]

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--default", default="4:64")
ap.add_argument("--rule", action="append", default=[])
ap.add_argument("--ignore", action="append", default=[])
ap.add_argument("--device", default="cpu")
ap.add_argument("--engine", choices=["ct", "humming", "lsq"], default="ct",
                help="ct = compressed-tensors RTN (absmax/7.5 for int4, clips); humming = Humming's own GPU quantizer "
                     "(signed scale, largest |w| maps to -2^(b-1)) = bit-identical to vLLM's Humming online quantization; "
                     "run with the vLLM venv python (needs humming + compressed_tensors) and ~1 GB free GPU memory; "
                     "lsq = llama.cpp-style weighted scale search + least-squares refit per group (make_qx_quants), "
                     "importance = imatrix[col] * sqrt(sigma2 + x^2) (--imatrix), same int format/kernels as the others")
ap.add_argument("--preset", choices=["dense", "dense-lowbit", "moe", "moe-lowbit"], default=None,
                help="Ampere policy recipes (AMPERE-MODEL-QUANT-POLICY.md), rules derived from config.json; needs --engine lsq, "
                     "extra --rule entries go first. dense = int5 g128 everywhere incl. MTP (Qwen3.8 KLD 0.0113, llama.cpp "
                     "0.0138); dense-lowbit = IQ4_NL g32 + FFN of the last 3/8 blocks int5 (0.0138 at 4.66 b/w, same speed on "
                     "3090s); moe = routed experts int5 g128, GDN/attention/shared experts int8 g128 (Qwen3.6 0.0120, llama.cpp "
                     "pas8 0.0138); moe-lowbit = experts IQ4_NL g32 with the last 3/8 blocks' experts int5 (0.0135).")
ap.add_argument("--imatrix", default=None, help="llama.cpp GGUF imatrix (<gguf name>.in_sum2 / .counts), for --engine lsq")
ap.add_argument("--lsq-gain", choices=["lsq", "unbiased"], default="lsq",
                help="lsq: scale = sum w x L / sum w L^2 (least error, shrinks the signal ~0.5%% per matrix -> wiki PPL up); "
                     "unbiased: scale = sum w x^2 / sum w x L (unit signal gain, codes from the same search)")
ap.add_argument("--lsq-steps", type=int, default=9, help="candidate scales = 2 x (2*steps+1) (llama.cpp: 9)")
A = ap.parse_args()

# HF -> GGUF tensor names for the importance lookup (llama.cpp convert_hf_to_gguf names; Qwen3/3.5/3.6/3.8, Llama-style).
GGUF_NAME = {"mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
             "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
             "self_attn.o_proj": "attn_output", "linear_attn.in_proj_qkv": "attn_qkv", "linear_attn.in_proj_z": "attn_gate",
             "linear_attn.out_proj": "ssm_out",
             "mlp.shared_expert.gate_proj": "ffn_gate_shexp", "mlp.shared_expert.up_proj": "ffn_up_shexp",
             "mlp.shared_expert.down_proj": "ffn_down_shexp"}
EXPERT_GGUF = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
IMX = {}


def load_imatrix(path, src):
    """{gguf weight name: per-input-column mean squared activation}; ssm_out columns un-reordered (llama.cpp's
    _LinearAttentionVReorderBase stores V heads tiled, HF groups them by K head)."""
    import gguf
    r = gguf.GGUFReader(path)
    t = {x.name: torch.tensor(x.data.copy()).float() for x in r.tensors}
    cfg = json.load(open(os.path.join(src, "config.json"))); cfg = cfg.get("text_config", cfg)
    nk, nv, hd = cfg.get("linear_num_key_heads", 0), cfg.get("linear_num_value_heads", 0), cfg.get("linear_value_head_dim", 0)
    perm = None
    if nk and nv and nk != nv:
        perm = torch.arange(nv * hd).reshape(nk, nv // nk, hd).permute(1, 0, 2).reshape(-1)   # gguf col j = hf col perm[j]
    out = {}
    for k, v in t.items():
        if not k.endswith(".in_sum2"):
            continue
        base = k[: -len(".in_sum2")]
        if v.ndim == 2 and v.shape[0] > 1:   # MoE experts: [n_expert, K] sums, [n_expert, 1] counts
            out[base] = v / t[base + ".counts"].reshape(-1, 1).clamp(min=1)
            continue
        v = v.reshape(-1)
        imp = v / t[base + ".counts"].reshape(-1).clamp(min=1)
        if ".ssm_out." in base and perm is not None and imp.numel() == perm.numel():
            hf = torch.empty_like(imp); hf[perm] = imp; imp = hf
        out[base] = imp
    print(f"imatrix: {len(out)} tensors from {path} (V-head reorder for ssm_out: {perm is not None})", flush=True)
    return out


def imx_for(name, kd):
    m = re.search(r"layers\.(\d+)\.(.+)\.weight$", name)
    if not m or name.startswith("mtp.") or not IMX:
        return None
    me = re.match(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$", m.group(2))
    if me:   # one expert's row of the 2-D expert stats
        v = IMX.get(f"blk.{m.group(1)}.{EXPERT_GGUF[me.group(2)]}.weight")
        v = v[int(me.group(1))] if v is not None and v.ndim == 2 and int(me.group(1)) < v.shape[0] else None
    else:
        g = GGUF_NAME.get(m.group(2))
        v = IMX.get(f"blk.{m.group(1)}.{g}.weight") if g else None
    if v is None or v.numel() != kd or not bool((v > 0).any()):
        return None   # unmapped, or an expert the calibration never routed to: plain (unweighted) search
    # columns never activated get a small floor so their weights are not ignored completely
    return torch.where(v > 0, v, v[v > 0].mean() * 1e-2)


def lsq_quant(t, bits, gs, imp, rows=1024, steps=None):
    """Weighted RTN with scale search (llama.cpp make_qx_quants, signed grid [-2^(b-1), 2^(b-1)-1]): for each group try
    mapping the largest-|x| element to -nneg or +npos with +-0.1 steps, round, refit the scale by weighted least squares
    (sum w x L / sum w L^2), keep the candidate with the largest (sum w x L)^2 / sum w L^2 (= least weighted error)."""
    steps = A.lsq_steps if steps is None else steps
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nneg, npos = 2 ** (bits - 1), 2 ** (bits - 1) - 1
    n, kd = t.shape
    qw = (imp if imp is not None else torch.ones(kd)).to(dev).float().view(kd // gs, gs)
    codes_out, scales_out = [], []
    for i in range(0, n, rows):
        x = t[i:i + rows].to(dev).float().view(-1, kd // gs, gs)
        sigma2 = 2 * (x * x).mean(-1, keepdim=True)
        w = qw * torch.sqrt(sigma2 + x * x)
        amax_idx = x.abs().argmax(-1, keepdim=True)
        v = torch.gather(x, -1, amax_idx)                         # signed largest-magnitude value
        v = torch.where(v == 0, torch.ones_like(v), v)
        best_score = torch.full(v.shape, -1.0, device=dev); best_scale = torch.zeros_like(v)
        best_L = torch.zeros_like(x, dtype=torch.int8)
        for target in (-float(nneg), float(npos)):
            for s in range(-steps, steps + 1):
                iscale = (target + (0.1 * s if target < 0 else -0.1 * s)) / v
                L = torch.clamp(torch.round(iscale * x), -nneg, npos)
                sumlx = (w * x * L).sum(-1, keepdim=True); suml2 = (w * L * L).sum(-1, keepdim=True)
                score = torch.where(suml2 > 0, sumlx * sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))
                better = score > best_score
                best_score = torch.where(better, score, best_score)
                best_scale = torch.where(better, sumlx / suml2.clamp(min=1e-30), best_scale)
                best_L = torch.where(better, L.to(torch.int8), best_L)
        if A.lsq_gain == "unbiased":   # per output row: c = sum w x^2 / sum w x dq (unit signal gain), codes unchanged
            num = (w * x * x).sum((-1, -2), keepdim=True)
            den = (w * x * best_L.float() * best_scale).sum((-1, -2), keepdim=True)
            c = torch.where(den > 0, num / den.clamp_min(1e-30), torch.ones_like(den)).clamp(0.95, 1.05)
            best_scale = best_scale * c
        sc = best_scale.to(torch.bfloat16).float()                # stored precision; re-round codes for it
        L = torch.clamp(torch.round(x / torch.where(sc == 0, torch.ones_like(sc), sc)), -nneg, npos)
        L = torch.where(sc == 0, torch.zeros_like(L), L)
        dq = L * sc
        rel = ((dq - x).abs().amax() / x.abs().amax().clamp(min=1e-30)).item()
        assert rel < 0.5, ("lsq round trip", rel)   # sanity only: weighted LSQ may clip low-importance outliers
        codes_out.append(L.view(-1, kd).to(torch.int8).cpu()); scales_out.append(sc.view(-1, kd // gs).to(torch.bfloat16).cpu())
        del x, w, best_L, L, dq
    if dev == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(codes_out), torch.cat(scales_out)


# llama.cpp IQ4_NL codebook (kvalues_iq4nl): non-uniform 4-bit levels that are int8 values, so an IQ4_NL weight
# (codebook value x per-group scale) is stored EXACTLY as int8 codes + group scale (rule bits "nl" -> 8-bit storage).
KV_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
# 7-bit version (round-half-even of KV_IQ4NL / 2): levels + 64 fit 0..127, so the Humming lookup kernel converts them to
# bf16 exactly with the 128.0 magic base (bf16 has 7 mantissa bits). "nl7" = int8 emulation (exact values, KLD only),
# "lut7" = deployable: 4-bit indices (CT int4 codes = idx - 8) + observer "lab_iq4nl7" for the lab Humming kernel.
KV_NL7 = [-64, -52, -42, -32, -24, -18, -11, -5, 0, 6, 12, 19, 26, 34, 44, 56]
CODEBOOKS = {"nl": KV_IQ4NL, "nl7": KV_NL7, "lut": KV_IQ4NL, "lut7": KV_NL7}
LUT_OBSERVER = {"lut": "lab_iq4nl", "lut7": "lab_iq4nl7"}   # deployable 4-bit index storage + kernel marker


def lsq_quant_nl(t, gs, imp, rows=1024, steps=None, book=KV_IQ4NL, as_index=False):
    """IQ4_NL grid with llama.cpp-style weighted scale search (quantize_row_iq4_nl_impl: map the largest-|x| element to
    the extreme level +- steps, nearest-level assignment, weighted LSQ refit, keep the best) + optional unit gain."""
    steps = A.lsq_steps if steps is None else steps
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    grid = torch.tensor(book, dtype=torch.float32, device=dev)
    mids = (grid[1:] + grid[:-1]) / 2
    nearest = lambda z: grid[torch.bucketize(z.contiguous(), mids)]
    n, kd = t.shape
    qw = (imp if imp is not None else torch.ones(kd)).to(dev).float().view(kd // gs, gs)
    codes_out, scales_out = [], []
    for i in range(0, n, rows):
        x = t[i:i + rows].to(dev).float().view(-1, kd // gs, gs)
        sigma2 = 2 * (x * x).mean(-1, keepdim=True)
        w = qw * torch.sqrt(sigma2 + x * x)
        v = torch.gather(x, -1, x.abs().argmax(-1, keepdim=True))
        v = torch.where(v == 0, torch.ones_like(v), v)
        best_score = torch.full(v.shape, -1.0, device=dev); best_scale = torch.zeros_like(v); best_L = torch.zeros_like(x)
        for target in (float(grid[0]), float(grid[-1])):
            for st in range(-steps, steps + 1):
                L = nearest((target * (1 + 0.0125 * st) / v) * x)
                sumlx = (w * x * L).sum(-1, keepdim=True); suml2 = (w * L * L).sum(-1, keepdim=True)
                score = torch.where(suml2 > 0, sumlx * sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))
                better = score > best_score
                best_score = torch.where(better, score, best_score)
                best_scale = torch.where(better, sumlx / suml2.clamp(min=1e-30), best_scale)
                best_L = torch.where(better, L, best_L)
        if A.lsq_gain == "unbiased":
            num = (w * x * x).sum((-1, -2), keepdim=True)
            den = (w * x * best_L * best_scale).sum((-1, -2), keepdim=True)
            best_scale = best_scale * torch.where(den > 0, num / den.clamp_min(1e-30), torch.ones_like(den)).clamp(0.95, 1.05)
        sc = best_scale.to(torch.bfloat16).float()
        L = nearest(x / torch.where(sc == 0, torch.ones_like(sc), sc))
        L = torch.where(sc == 0, torch.zeros_like(L), L)
        rel = ((L * sc - x).abs().amax() / x.abs().amax().clamp(min=1e-30)).item()
        assert rel < 0.5, ("nl round trip", rel)
        if as_index:   # 4-bit index into the codebook, stored as CT signed int4 code idx - 8
            L = torch.bucketize(L.contiguous(), mids) - 8
        codes_out.append(L.view(-1, kd).to(torch.int8).cpu()); scales_out.append(sc.view(-1, kd // gs).to(torch.bfloat16).cpu())
        del x, w, best_L, L
    if dev == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(codes_out), torch.cat(scales_out)


def humming_rtn(t, bits, gs, rows=2048):
    """Row blocks (RTN groups run along K, so splitting N is exact) keep GPU use < 1 GB next to a running engine."""
    parts = [_humming_rtn(t[i:i + rows], bits, gs) for i in range(0, t.shape[0], rows)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def _humming_rtn(t, bits, gs):
    """Codes + scale exactly as Humming's online quant (HummingWeightSchema.quant_tensor -> quantize_weight)."""
    from humming import dtypes
    from humming.utils.weight import quantize_weight
    qw, ws, _zp, _s2 = quantize_weight(t.to(torch.bfloat16), getattr(dtypes, "uint%d" % bits), dtypes.bfloat16, gs,
                                       has_zero_point=False, pack=False, allow_negative_scale=True)
    qw = qw.reshape(t.shape).to(torch.int32)
    assert int(qw.min()) >= 0 and int(qw.max()) < 2 ** bits, (int(qw.min()), int(qw.max()))
    codes = (qw - 2 ** (bits - 1)).to(torch.int8)            # uint with implicit zero 2^(b-1) -> signed CT codes
    ws = ws.reshape(t.shape[0], t.shape[1] // gs)
    # round-trip guard: dequantized weights must reproduce the bf16 tensor to RTN precision
    dq = codes.float().view(t.shape[0], -1, gs) * ws.float().unsqueeze(-1)
    rel = ((dq.view(t.shape) - t.cuda().float()).abs().max() / t.float().abs().max()).item()
    assert rel < 1.0 / (2 ** (bits - 1) - 1), ("humming round trip", rel)
    out = codes.cpu(), ws.to(torch.bfloat16).cpu()
    del qw, ws, dq, codes
    torch.cuda.empty_cache()
    return out
assert not os.path.exists(A.dst), "DST exists"
os.makedirs(A.dst)
ign = [re.compile(x) for x in DEF_IGNORE + A.ignore]
rules = []
for r in A.rule:
    rx, b, g = r.rsplit(":", 2)
    rules.append((rx, b if b in CODEBOOKS else int(b), int(g)))
if A.preset:
    assert A.engine == "lsq", "--preset needs --engine lsq"
    _cfg = json.load(open(os.path.join(A.src, "config.json"))); _cfg = _cfg.get("text_config", _cfg)
    _L = int(_cfg["num_hidden_layers"])
    _late = "(" + "|".join(str(i) for i in range(math.ceil(_L * 5 / 8), _L)) + ")"
    if A.preset == "dense":
        A.default = "5:128"
    elif A.preset == "dense-lowbit":
        rules.append((r".*layers[.]" + _late + r"[.]mlp[.].*", 5, 128))
        A.default = "lut:32"
    elif A.preset == "moe":
        rules.append((r".*(linear_attn|self_attn|shared_expert)[.].*", 8, 128))
        A.default = "5:128"   # routed experts, MTP experts, mtp.fc
    else:  # moe-lowbit
        rules.append((r".*layers[.]" + _late + r"[.]mlp[.]experts.*", 5, 128))
        rules.append((r".*mtp.*experts.*", "lut", 32))
        rules.append((r".*(linear_attn|self_attn|shared_expert)[.].*", 8, 128))
        A.default = "lut:32"
    print("preset", A.preset, "rules", rules, "default", A.default, flush=True)
_db, _dg = A.default.split(":")
db, dg = (_db if _db in CODEBOOKS else int(_db)), int(_dg)
store_bits = lambda b: (4 if b in LUT_OBSERVER else 8) if b in CODEBOOKS else b


def scheme(name):
    for rx, b, g in rules:
        if re.match(rx, name):
            return b, g
    return db, dg


index = json.load(open(os.path.join(A.src, "model.safetensors.index.json")))
wm = index["weight_map"]
for name in os.listdir(A.src):
    s = os.path.join(A.src, name)
    if not name.endswith(".safetensors") and name not in ("model.safetensors.index.json", "config.json") and os.path.isfile(s):
        shutil.copy2(s, os.path.join(A.dst, name))

if A.imatrix:
    IMX.update(load_imatrix(A.imatrix, A.src))
new_wm, n_q, n_imx, t0 = {}, 0, 0, time.time()
for shard in sorted(set(wm.values())):
    out = {}
    with safe_open(os.path.join(A.src, shard), "pt") as f:
        meta = f.metadata()
        def _items():   # transformers-v5 fused experts ([E, 2I, H] gate|up, [E, H, I] down) -> per-expert Linear weights
            for k0 in f.keys():
                t0 = f.get_tensor(k0)
                me = re.match(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)$", k0)
                if me and t0.ndim == 3:
                    for e in range(t0.shape[0]):
                        if me.group(2) == "gate_up_proj":
                            half = t0.shape[1] // 2
                            yield f"{me.group(1)}.{e}.gate_proj.weight", t0[e, :half].contiguous()
                            yield f"{me.group(1)}.{e}.up_proj.weight", t0[e, half:].contiguous()
                        else:
                            yield f"{me.group(1)}.{e}.down_proj.weight", t0[e].contiguous()
                else:
                    yield k0, t0
        for k, t in _items():
            if not (k.endswith(".weight") and t.ndim == 2 and not any(p.match(k) for p in ign)):
                out[k] = t; new_wm[k] = shard
                continue
            bits, gs = scheme(k)
            n, kd = t.shape
            assert kd % gs == 0, (k, t.shape, gs)
            if bits in CODEBOOKS:
                assert A.engine == "lsq", "codebook grids need --engine lsq"
                imp = imx_for(k, kd)
                n_imx += imp is not None
                q, scale = lsq_quant_nl(t, gs, imp, book=CODEBOOKS[bits], as_index=(bits in LUT_OBSERVER))
            elif A.engine == "humming":
                q, scale = humming_rtn(t, bits, gs)
            elif A.engine == "lsq":
                imp = imx_for(k, kd)
                n_imx += imp is not None
                q, scale = lsq_quant(t, bits, gs, imp)
            else:
                args = QuantizationArgs(num_bits=bits, type="int", symmetric=True, strategy="group", group_size=gs)
                w = t.to(A.device, torch.float32)
                g = w.view(n, kd // gs, gs)
                scale, zp = calculate_qparams(g.amin(-1), g.amax(-1), args)
                q = quantize(w, scale, zp, args, dtype=torch.int8)
            base = k[: -len(".weight")]
            out[base + ".weight_packed"] = pack_to_int32(q.to(torch.int8).cpu(), store_bits(bits)).contiguous()
            out[base + ".weight_scale"] = scale.to(torch.bfloat16).cpu().contiguous()
            out[base + ".weight_shape"] = torch.tensor([n, kd], dtype=torch.int64)
            for s_ in (".weight_packed", ".weight_scale", ".weight_shape"):
                new_wm[base + s_] = shard
            n_q += 1
    save_file(out, os.path.join(A.dst, shard), metadata=meta or {"format": "pt"})
    print(f"{shard}: done ({n_q} linears so far, {time.time() - t0:.0f} s)", flush=True)
index["weight_map"] = new_wm
json.dump(index, open(os.path.join(A.dst, "model.safetensors.index.json"), "w"), indent=2)


def wargs(b, g):
    return {"num_bits": store_bits(b), "type": "int", "symmetric": True, "strategy": "group", "group_size": g, "dynamic": False,
            "actorder": None, "observer": LUT_OBSERVER.get(b, "memoryless_minmax")}


def fused(rx):
    out = [rx]
    for a, b in FUSE:
        if a in rx:
            out.append(re.sub(r"\(gate\|up\)_proj|" + a, b, rx))
    return sorted(set(out))


groups = {}
for i, (rx, b, g) in enumerate(rules):
    groups[f"group_{i + 1}"] = {"targets": ["re:" + x for x in fused(rx)], "weights": wargs(b, g),
                                "input_activations": None, "output_activations": None, "format": "pack-quantized"}
groups["group_0"] = {"targets": ["Linear"], "weights": wargs(db, dg), "input_activations": None,
                     "output_activations": None, "format": "pack-quantized"}
cfg = json.load(open(os.path.join(A.src, "config.json")))
cfg["quantization_config"] = {"quant_method": "compressed-tensors", "format": "pack-quantized", "quantization_status": "compressed",
                              "config_groups": groups, "ignore": CFG_IGNORE + ["re:" + x for x in A.ignore],
                              "kv_cache_scheme": None, "global_compression_ratio": None,
                              "lab_note": "q_rtn.py (AS1 2026-11-21): RTN engine " + A.engine + (" imatrix " + os.path.basename(A.imatrix) if A.imatrix else "") + ", rules " + json.dumps(A.rule) + " default " + A.default}
json.dump(cfg, open(os.path.join(A.dst, "config.json"), "w"), indent=2)
print("QRTN-DONE", A.dst, n_q, "linears", f"({n_imx} with imatrix)", f"{time.time() - t0:.0f} s", flush=True)
