#!/usr/bin/env python3
"""qwen4_iq4nl_ct.py (AS1 2026-12-12, Claude): Qwen4 BF16 -> compressed-tensors checkpoint with IQ4_NL codebook
experts for the lab Humming kernel (observer "alexct_iq4nl", tools/as1/fork/apply_alexct_iq4nl_moe_v20.py).

Wraps /var/lib/as1-qwen4-lab/qwen4_routed_ct_native.py (keeps its pinned source/imatrix/PLE hash checks, staging and
exact size accounting) and swaps:
  * every routed expert projection -> 4-bit IQ4_NL indices, group 32, BF16 group scales (4.5 bpw);
  * quantizer: llama.cpp quantize_row_iq4_nl_impl-style weighted scale search (imatrix in_sum2/n x
    sqrt(sigma2 + x^2) weights, both extreme levels, +-STEPS candidate scales) + REFIT alternating
    assign/LSQ-refit passes, final assignment against the BF16-rounded scale;
  * quantization_config: one group, observer "alexct_iq4nl".
Stored CT int4 code = index - 8 (pack adds 8, so the packed nibble is the codebook index).

usage: same arguments as qwen4_routed_ct_native.py, plus --steps N --refit N --threads N; --probe LAYER runs the
quantizer on one layer's experts and prints weighted error vs the production int4/int5 g128 LSQ quantizer.

Claude Duet 2026-12-13: --quantizer picks the expert quantizer (output format unchanged: IQ4_NL indices, one BF16
scale per 32):
  own      the search above (default, unchanged);
  ggml-xs  bit-exact port of llama.cpp quantize_iq4_xs (iq4_ggml.py): 256-weight super-blocks, fp16 d, 6-bit
           sub-scales, ntry=7, llama.cpp importance (in_sum2/count with zeros kept, all ones for unobserved experts);
           the stored BF16 scale is bf16(fp16 d * (ls - 32)), i.e. the same tensors as --from-gguf;
  ggml-nl  bit-exact port of llama.cpp quantize_iq4_nl (block 32, fp16 scale).
--fma reproduces a llama.cpp build compiled with FMA contraction; --src-round f16 quantizes from F16-rounded
weights (a GGUF converted with --outtype f16). --probe LAYER --verify-gguf GGUF compares the port's GGUF bytes with
the GGUF's own expert tensors for all four combinations. --scales fp32 (with --from-gguf, ggml-xs or ggml-nl) keeps
the exact fp32 scale instead of its BF16 rounding and writes observer "alexct_iq4xs" (5.0 bpw on disk).
--quantizer gptq-own|gptq-ggml-xs|gptq-ggml-nl --gptq-cache DIR: GPTQ on the IQ4_NL codebook (tools/alexct_quant,
calibrated by qwen4_gptq.py; missing cache layers are calibrated first when --calib-file is given)."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

LAB = Path("/var/lib/as1-qwen4-lab")
sys.path.insert(0, str(LAB))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import qwen4_routed_ct_native as base  # noqa: E402
import iq4_ggml  # noqa: E402

CUR = {}   # layer / projection / expert of the matrix being quantized (set by the importance hook)

KV_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
GS = 32


def make_iq4nl_quantizer(torch, steps=7, refit=2):
    grid = torch.tensor(KV_IQ4NL, dtype=torch.float32)
    mids = (grid[1:] + grid[:-1]) / 2

    def nearest_idx(z):
        return torch.bucketize(z.contiguous(), mids)

    def quantize(t, bits, gs, imp):
        assert bits == 4 and gs == GS
        n, kd = t.shape
        x = t.float().view(n, kd // gs, gs)
        qw = (imp if imp is not None else torch.ones(kd)).float().view(1, kd // gs, gs)
        sigma2 = 2 * (x * x).mean(-1, keepdim=True)
        w = qw * torch.sqrt(sigma2 + x * x)
        v = torch.gather(x, -1, x.abs().argmax(-1, keepdim=True))
        v = torch.where(v == 0, torch.ones_like(v), v)
        best_score = torch.full(v.shape, -1.0)
        best_scale = torch.zeros_like(v)
        wx = w * x

        def fit(L):
            sumlx = (wx * L).sum(-1, keepdim=True)
            suml2 = (w * L * L).sum(-1, keepdim=True)
            pos = suml2 > 0
            d = torch.where(pos, sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))
            return d, torch.where(pos, sumlx * sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))

        # coarse search (llama.cpp quantize_row_iq4_nl_impl): weighted SSE = sum(w x^2) - score
        for target in (KV_IQ4NL[0], KV_IQ4NL[-1]):
            for st in range(-steps, steps + 1):
                d, score = fit(grid[nearest_idx(x * ((target * (1 + 0.0125 * st)) / v))])
                better = score > best_score
                best_score = torch.where(better, score, best_score)
                best_scale = torch.where(better, d, best_scale)
        # alternating refinement of the winner: assignment for fixed d, then LSQ d for fixed L (never worse)
        for _ in range(refit):
            safe = torch.where(best_scale == 0, torch.ones_like(best_scale), best_scale)
            d, score = fit(grid[nearest_idx(x / safe)])
            better = score > best_score
            best_score = torch.where(better, score, best_score)
            best_scale = torch.where(better, d, best_scale)
        sc = best_scale.to(torch.bfloat16).float()
        safe = torch.where(sc == 0, torch.ones_like(sc), sc)
        idx = nearest_idx(x / safe)
        idx = torch.where(sc == 0, torch.full_like(idx, 8), idx)   # level 1 * 0 = 0
        codes = (idx - 8).to(torch.int8).view(n, kd)
        return codes, sc.view(n, kd // gs).to(torch.bfloat16)

    return quantize


def read_importance(stats, layer, projection, expert, k):
    """Raw imatrix row (float32 in_sum2) and count of one expert projection."""
    import numpy as np
    name = stats.base(layer, projection)
    record = stats.descriptor(name + ".in_sum2", (k, base.EXPERTS))
    stats.file.seek(stats.offset + record.offset + expert * k * 4)
    return np.frombuffer(stats.read_exact(k * 4), dtype="<f4").astype(np.float32), stats.counts[name][expert]


ORIG_IMPORTANCE = base.CalibratedStats.importance


def install_importance(args):
    """Importance rule for the expert quantizer. --imp-zero floor (base builder: zero entries of an observed expert
    -> 1% of the row's positive mean) or keep (llama.cpp: zeros stay zero). Unobserved experts keep returning None
    (the builder counts them); the quantizer maps None to all ones, as llama-quantize does."""
    import numpy as np

    def importance(self, layer, projection, expert, k):
        CUR.update(layer=layer, projection=projection, expert=expert, stats=self)
        values = ORIG_IMPORTANCE(self, layer, projection, expert, k)      # validation + floor rule
        if values is None or args.imp_zero == "floor":
            return values
        raw, n = read_importance(self, layer, projection, expert, k)
        return (raw / np.float32(n)).astype(np.float32).tolist()         # float sums / float count, as quantize.cpp

    base.CalibratedStats.importance = importance


QUANTIZERS = ("own", "ggml-xs", "ggml-nl", "xs-scale32", "nl-scale32")
GAINS = ("lsq", "unbiased-block", "unbiased-row")
MEAN_IMP = {}


def mean_observed_importance(stats, layer, projection, k, imp_zero):
    """--imp-unobserved mean: average of the layer's observed expert rows for this projection, each row first
    normalized to mean 1 (so busy experts do not dominate), after the --imp-zero rule."""
    import numpy as np
    key = (layer, projection, imp_zero)
    if key not in MEAN_IMP:
        acc, n_obs = np.zeros(k, np.float64), 0
        for e in range(base.EXPERTS):
            raw, cnt = read_importance(stats, layer, projection, e, k)
            if cnt == 0:
                continue
            row = raw / np.float32(cnt)
            if imp_zero == "floor":
                pos = row[row > 0]
                row = np.where(row > 0, row, pos.mean() * 0.01)
            acc += row / row.mean()
            n_obs += 1
        MEAN_IMP[key] = (acc / max(n_obs, 1)).astype(np.float32)
    return MEAN_IMP[key]


def layer_ranges(text):
    """'0-4,35-39' -> the layers it names."""
    for r in text.split(","):
        lo, _, hi = r.partition("-")
        yield from range(int(lo), int(hi or lo) + 1)


def parse_layer_modes(specs):
    """--layer-mode 'LAYERS:QUANTIZER[:GAIN]', LAYERS like 0-4,35-39 -> {layer: (quantizer, gain or None)}."""
    out = {}
    for spec in specs or ():
        parts = spec.split(":")
        if len(parts) not in (2, 3) or parts[1] not in QUANTIZERS or (len(parts) == 3 and parts[2] not in GAINS):
            raise ValueError(f"bad --layer-mode {spec!r}")
        out.update((layer, (parts[1], parts[2] if len(parts) == 3 else None)) for layer in layer_ranges(parts[0]))
    return out


def parse_layer_efforts(specs):
    """--layer-effort 'LAYERS:STEPS[:REFIT]' -> {layer: (steps, refit or None)} for the own search."""
    out = {}
    for spec in specs or ():
        parts = spec.split(":")
        if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts[1:]):
            raise ValueError(f"bad --layer-effort {spec!r}")
        effort = (int(parts[1]), int(parts[2]) if len(parts) == 3 else None)
        out.update((layer, effort) for layer in layer_ranges(parts[0]))
    return out


def apply_gain(torch, x, idx, scale, v, gain):
    """Rescale with the codes fixed. lsq: unchanged (the searches end on least-squares scales, whose output gain is
    sum(v x w_hat) / sum(v x^2) = 1 - relative error < 1, a shrink). unbiased-block: per 32-block
    d = sum(v x^2) / sum(v x L) (either sign), so sum(v x w_hat) = sum(v x^2) in every block. unbiased-row: one factor per output
    row so the row's gain is 1 (smaller error cost than per block). v = the imatrix weight (not the search weight)."""
    if gain == "lsq":
        return scale
    n, k = x.shape
    grid = torch.tensor(KV_IQ4NL, dtype=torch.float32)
    L = grid[idx].view(n, k // GS, GS)
    xb = x.view(n, k // GS, GS)
    vb = v.view(1, k // GS, GS) if v.dim() == 1 else v.view(n, k // GS, GS)
    s = scale.float()
    if gain == "unbiased-block":
        num = (vb * xb * xb).sum(-1)
        den = (vb * xb * L).sum(-1)
        ok = (num > 0) & (den != 0)                  # den < 0 with a negative scale (IQ4_XS's usual sign)
        new = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), s)
    else:
        w_hat = s.unsqueeze(-1) * L
        num = (vb * xb * w_hat).sum((-1, -2))
        den = (vb * xb * xb).sum((-1, -2))
        g = torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.ones_like(den))
        g = torch.where(g > 0, g, torch.ones_like(g))
        target = s / g.unsqueeze(-1)
        # A ~0.3% row correction is below half a BF16 step (0.4%), so plain rounding would mostly give the old
        # scales back. Round each block's scale down or up (the two BF16 values around its target) with the
        # output-gain error carried along the row, so the row's gain stays 1 after rounding.
        c = (vb * xb * L).sum(-1)                                       # block contribution per unit scale
        bits = target.contiguous().view(torch.int32)
        lo = (bits & -65536).view(torch.float32)                         # BF16 value toward zero
        hi = ((bits & -65536) + 65536).view(torch.float32)              # next BF16 value away from zero
        exact = lo == target
        carry = torch.zeros(n)
        out = torch.empty_like(target)
        for b in range(target.shape[1]):
            cb = c[:, b]
            want = target[:, b] + torch.where(cb != 0, carry / torch.where(cb != 0, cb, torch.ones_like(cb)),
                                              torch.zeros_like(cb))
            pick = torch.where((want - lo[:, b]).abs() <= (hi[:, b] - want).abs(), lo[:, b], hi[:, b])
            pick = torch.where(exact[:, b], target[:, b], pick)
            out[:, b] = pick
            carry = carry + (target[:, b] - pick) * cb
        new = out
    return new.to(torch.bfloat16)


def make_quantizer(args, torch):
    """bits-4 expert quantizer; returns quantize(t, bits, gs, imp) -> (int8 codes = index - 8, bf16 scales [n, k/32]).
    Quantizers (output format is always IQ4_NL indices + one BF16 scale per 32):
      own         the search above (llama.cpp-style weights, both extremes, +-steps, refit passes);
      ggml-xs     llama.cpp quantize_iq4_xs, bit-exact; scale = bf16(fp16 d * (ls - 32));
      ggml-nl     llama.cpp quantize_iq4_nl, bit-exact; scale = bf16(fp16 d);
                  with --scales fp32 both keep the exact fp32 scale llama.cpp dequantizes with;
      xs-scale32  ggml-xs's per-32 search (sigma2 over 256, ntry 7) but no 6-bit step: scale = bf16(block LSQ scale),
                  codes re-picked against that bf16 scale (the served value);
      nl-scale32  the same with ggml-nl's search (sigma2 over 32).
    --gain applies to any of them (codes kept). --layer-mode overrides per layer."""
    efforts = parse_layer_efforts(getattr(args, "layer_effort", None))
    owns = {}

    def own(t, bits, gs, imp):
        steps, refit = efforts.get(CUR.get("layer"), (args.steps, None))
        key = (steps, args.refit if refit is None else refit)
        if key not in owns:
            owns[key] = make_iq4nl_quantizer(torch, *key)
        return owns[key](t, bits, gs, imp)

    sdt = torch.float32 if getattr(args, "scales", "bf16") == "fp32" else torch.bfloat16
    per_layer = parse_layer_modes(getattr(args, "layer_mode", None))
    warned = set()

    def importance_for(imp, k):
        """(search importance or None for llama.cpp's no-imatrix x^2 weight, gain weight)"""
        if imp is not None:
            return imp.float(), imp.float()
        rule = args.imp_unobserved
        if rule == "mean":
            m = torch.from_numpy(mean_observed_importance(CUR["stats"], CUR["layer"], CUR["projection"], k,
                                                          args.imp_zero))
            return m, m
        if rule == "x2":
            return None, torch.ones(k)
        return torch.ones(k), torch.ones(k)

    def quantize(t, bits, gs, imp):
        assert bits == 4 and gs == GS
        quantizer, gain = per_layer.get(CUR.get("layer"), (args.quantizer, None))
        gain = gain or args.gain
        x = t.float()
        if args.src_round == "f16" and quantizer.startswith("ggml"):
            x = x.half().float()
        n, k = x.shape
        qw, v = importance_for(imp, k)
        if quantizer == "own":
            if qw is None and "x2" not in warned:
                warned.add("x2")
                print("note: --imp-unobserved x2 is a llama.cpp weight; 'own' uses ones there", flush=True)
            c, sc = own(t, 4, GS, qw if qw is not None else torch.ones(k))
            idx = c.long() + 8
        elif quantizer == "ggml-xs":
            q = iq4_ggml.quantize_iq4_xs(x, qw, fma=args.fma)
            idx, sc = q["idx"], q["scale"].to(sdt)
        elif quantizer == "ggml-nl":
            q = iq4_ggml.quantize_iq4_nl(x, qw, fma=args.fma)
            idx, sc = q["idx"], q["scale"].to(sdt)
        elif quantizer in ("xs-scale32", "nl-scale32"):
            sigma = iq4_ggml.QK_K if quantizer == "xs-scale32" else iq4_ggml.BLOCK
            bs, _ = iq4_ggml.block_search(x, qw, 7, sigma, args.fma)
            sc = bs.to(torch.bfloat16)
            idx = iq4_ggml.codes_for_scales(x, sc.float())
        else:
            raise ValueError(quantizer)
        sc = apply_gain(torch, t.float(), idx, sc, v, gain)
        return (idx - 8).to(torch.int8), sc

    return quantize


def dequant_iq4nl(torch, codes, scales, gs=GS):
    grid = torch.tensor(KV_IQ4NL, dtype=torch.float32)
    n, kd = codes.shape
    return (grid[(codes.long() + 8)].view(n, kd // gs, gs) * scales.float().view(n, kd // gs, 1)).view(n, kd)


W5_GS = 128


def install(args, torch):
    """--mode all: every layer IQ4_NL g32. --mode hybrid: production's 15 sensitive layers (base.W5) keep int5 g128
    (native AVX2 LSQ, --w5-native-lsq), the other 25 get IQ4_NL g32."""
    hybrid = args.mode == "hybrid"
    if not hybrid:
        base.W5 = set()
    base.GROUP_SIZE = GS
    orig_ops = base.q_rtn_ops
    if getattr(args, "from_gguf", None) is None:     # install_gguf keeps its own importance hook
        install_importance(args)
    nl = make_quantizer(args, torch)

    def q_rtn_ops(path, torch_, device):
        lsq, pack = orig_ops(path, torch_, device)
        if args.w5_native_lsq is not None:
            from qwen4_native_lsq import make_quantizer
            lsq = make_quantizer(args.w5_native_lsq, args.threads)

        def quant(t, bits, gs, imp):
            if bits == 4:
                return nl(t, 4, GS, imp)
            return lsq(t, bits, W5_GS, imp)

        return quant, pack

    base.q_rtn_ops = q_rtn_ops

    fp32 = getattr(args, "scales", "bf16") == "fp32"

    def quant_config():
        root = r"(?:model[.]language_model[.](?:model[.])?|language_model[.]model[.]|model[.])?"
        groups = {}
        for name, layers, bits, gs, observer in (
                ("routed_iq4nl", sorted(set(range(base.LAYERS)) - base.W5), 4, GS,
                 "alexct_iq4xs" if fp32 else "alexct_iq4nl"),
                ("routed_w5", sorted(base.W5), 5, W5_GS, "memoryless_minmax")):
            if not layers:
                continue
            target = root + rf"layers[.](?:{'|'.join(map(str, layers))})[.]mlp[.]experts[.]\d+[.](?:gate_proj|up_proj|down_proj)$"
            groups[name] = {
                "targets": ["re:^" + target],
                "weights": {"num_bits": bits, "type": "int", "symmetric": True, "strategy": "group",
                            "group_size": gs, "dynamic": False, "actorder": None, "observer": observer},
                "input_activations": None, "output_activations": None, "format": "pack-quantized"}
        return {
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "quantization_status": "compressed", "ignore": [], "config_groups": groups,
            "kv_cache_scheme": None, "global_compression_ratio": None,
        }

    base.quant_config = quant_config
    orig_report = base.report

    def report(index, routed, ple):
        r = orig_report(index, routed, ple)
        packed = 0
        for spec in routed.values():
            experts, n, k = spec.shape
            gs = GS if spec.bits == 4 else W5_GS
            scale_bytes = 4 if fp32 and spec.bits == 4 else 2
            packed += experts * n * (k * spec.bits // 8 + k // gs * scale_bytes) + experts * len(spec.projections) * 16
        r["packed_expert_payload_bytes"] = packed
        r["separate_int4_and_int5_layers"] = {"iq4nl_g32": sorted(set(range(base.LAYERS)) - base.W5),
                                              "int5_g128": sorted(base.W5)}
        r["routed_experts"] = {"mode": args.mode, "alexct_iq4nl": {"codebook": "llama.cpp kvalues_iq4nl", "group_size": GS,
                               "scale_dtype": "float32" if fp32 else "bfloat16",
                               "bits_per_weight": 5.0 if fp32 else 4.5, "search_steps": args.steps,
                               "refit_passes": args.refit, "quantizer": args.quantizer, "fma": args.fma,
                               "src_round": args.src_round, "imp_zero": args.imp_zero,
                               "gain": args.gain, "imp_unobserved": args.imp_unobserved,
                               "layer_mode": args.layer_mode},
                               "int5": {"group_size": W5_GS, "quantizer": "native AVX2 LSQ" if args.w5_native_lsq else "q_rtn lsq"},
                               "builder": "tools/as1/qwen4_iq4nl_ct.py"}
        r["recommended_humming_input"] = {"dtype": "int8", "allow_fallback": False}
        r["runtime"] = "vLLM with tools/as1/fork/apply_alexct_iq4nl_moe_v20.py (Alex_C.T Humming IQ4_NL headers)"
        return r

    base.report = report


def probe(args, torch):
    """Weighted reconstruction error of IQ4_NL g32 vs the production LSQ int4/int5 g128 on one layer's experts."""
    import json
    from safetensors import safe_open

    index = json.loads((args.snapshot / base.INDEX).read_bytes())
    install_importance(args)
    quant = make_quantizer(args, torch)
    lsq, _ = base.q_rtn_ops(args.q_rtn, torch, "cpu")
    if args.native_lsq is not None:
        from qwen4_native_lsq import make_quantizer as native_quantizer
        lsq = native_quantizer(args.native_lsq, args.threads)
    layer = args.probe
    with base.calibration(args.imatrix) as stats:
        for kind in ("gate_up_proj", "down_proj"):
            name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            spec = base.RoutedTensor(layer, kind)
            with safe_open(args.snapshot / index["weight_map"][name], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
            tot = {"iq4nl_g32": 0.0, "int4_g128": 0.0, "int5_g128": 0.0}
            t0 = time.time()
            for expert in range(args.probe_experts):
                for projection in spec.projections:
                    m = spec.split(tensor[expert], projection).float()
                    k = m.shape[1]
                    vals = ORIG_IMPORTANCE(stats, layer, projection, expert, k)   # error metric: as before
                    imp = torch.ones(k) if vals is None else torch.tensor(vals, dtype=torch.float32)
                    qv = stats.importance(layer, projection, expert, k)           # quantizer input: --imp-* rule
                    c, s = quant(m, 4, GS, None if qv is None else torch.tensor(qv, dtype=torch.float32))
                    tot["iq4nl_g32"] += float((((dequant_iq4nl(torch, c, s) - m) ** 2) * imp).sum())
                    for bits in (4, 5):
                        c2, s2 = lsq(m.to(torch.bfloat16), bits, 128, imp)
                        dq = (c2.float().view(m.shape[0], k // 128, 128) * s2.float().view(m.shape[0], k // 128, 1)).view_as(m)
                        tot[f"int{bits}_g128"] += float((((dq - m) ** 2) * imp).sum())
            print(f"layer {layer} {kind}: {args.probe_experts} experts in {time.time() - t0:.1f} s; weighted SSE "
                  + ", ".join(f"{a} {b:.4g}" for a, b in tot.items())
                  + f"; iq4nl/int4 {tot['iq4nl_g32'] / tot['int4_g128']:.3f} iq4nl/int5 {tot['iq4nl_g32'] / tot['int5_g128']:.3f}",
                  flush=True)


def gguf_expert_rows(tensors, layer, projection, expert, n, k):
    """Raw GGUF bytes [n, row bytes] of one expert projection, and the tensor type name."""
    import numpy as np
    names = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
    t = tensors[f"blk.{layer}.{names[projection]}.weight"]
    kind = t.tensor_type.name
    bpb, wpb = {"IQ4_XS": (136, 256), "IQ4_NL": (18, 32)}[kind]
    rows = np.asarray(t.data).reshape(-1, k // wpb * bpb)
    return rows[expert * n:(expert + 1) * n], kind


def verify_gguf(args, torch):
    """--probe LAYER --verify-gguf GGUF: requantize the BF16 experts with the iq4_ggml port and compare the GGUF block
    bytes, for fma in (off, on) x source in (bf16, f16-rounded). One of the four should give 100% equal rows."""
    import json
    import numpy as np
    from gguf import GGUFReader
    from safetensors import safe_open

    index = json.loads((args.snapshot / base.INDEX).read_bytes())
    reader = GGUFReader(str(args.verify_gguf))
    tensors = {t.name: t for t in reader.tensors}
    combos = [(fma, src) for fma in (False, True) for src in ("none", "f16")]
    tot = {c: [0, 0] for c in combos}            # equal rows, rows
    layer = args.probe
    with base.calibration(args.imatrix) as stats:
        for kind in ("gate_up_proj", "down_proj"):
            name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            spec = base.RoutedTensor(layer, kind)
            with safe_open(args.snapshot / index["weight_map"][name], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
            for expert in range(args.probe_experts):
                for projection in spec.projections:
                    m = spec.split(tensor[expert], projection).float()
                    n, k = m.shape
                    ref, ttype = gguf_expert_rows(tensors, layer, projection, expert, n, k)
                    raw, cnt = read_importance(stats, layer, projection, expert, k)
                    qw = torch.from_numpy(raw / np.float32(cnt)) if cnt > 0 else torch.ones(k)
                    for fma, src in combos:
                        x = m.half().float() if src == "f16" else m
                        if ttype == "IQ4_XS":
                            got = iq4_ggml.pack_iq4_xs(iq4_ggml.quantize_iq4_xs(x, qw, fma=fma)).numpy()
                        else:
                            got = iq4_ggml.pack_iq4_nl(iq4_ggml.quantize_iq4_nl(x, qw, fma=fma)).numpy()
                        tot[(fma, src)][0] += int((got == ref).all(1).sum())
                        tot[(fma, src)][1] += n
                print(f"layer {layer} {kind} expert {expert} ({ttype}): " + ", ".join(
                    f"fma={int(fma)} src={src} {tot[(fma, src)][0]}/{tot[(fma, src)][1]}" for fma, src in combos),
                    flush=True)
    best = max(combos, key=lambda c: tot[c][0])
    eq, rows = tot[best]
    print(f"VERIFY layer {layer}: best fma={int(best[0])} src={best[1]}: {eq}/{rows} rows byte-identical"
          + (" -> BIT-EXACT" if eq == rows else " -> NOT exact"), flush=True)


def install_gguf(args, torch):
    """--from-gguf: experts = the llama.cpp GGUF's own IQ4_XS / IQ4_NL tensors (no requantization). IQ4_XS super-block
    (256 w: f16 d, u16 scales_h, 4 B scales_l, 128 B qs) -> codebook indices + one scale per 32 = d * (ls - 32), exactly
    what llama.cpp dequantizes to. Every expert projection is checked against its BF16 original (rel. RMSE < 0.25)."""
    import numpy as np
    from gguf import GGUFReader

    reader = GGUFReader(str(args.from_gguf))
    tensors = {t.name: t for t in reader.tensors}
    names = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}
    grid = torch.tensor(KV_IQ4NL, dtype=torch.float32)
    cur = {}
    stats_cls = base.CalibratedStats
    orig_importance = stats_cls.importance

    def importance(self, layer, projection, expert, k):
        cur.update(layer=layer, projection=projection, expert=expert)
        return orig_importance(self, layer, projection, expert, k)

    stats_cls.importance = importance
    used = {}

    def decode(layer, projection, expert, n, k):
        t = tensors[f"blk.{layer}.{names[projection]}.weight"]
        kind = t.tensor_type.name
        used[kind] = used.get(kind, 0) + 1
        bpb, wpb = {"IQ4_XS": (136, 256), "IQ4_NL": (18, 32)}[kind]
        rows = np.asarray(t.data).reshape(-1, k // wpb * bpb)
        assert rows.shape[0] == base.EXPERTS * n, (t.name, rows.shape, n)
        data = rows[expert * n:(expert + 1) * n]
        if kind == "IQ4_NL":
            blocks = data.reshape(n, -1, 18)
            scales = np.ascontiguousarray(blocks[..., :2]).view("<f2")[..., 0].astype(np.float32)
            nib = blocks[..., 2:]
        else:
            blocks = data.reshape(n, -1, 136)
            d = np.ascontiguousarray(blocks[..., :2]).view("<f2")[..., 0].astype(np.float32)
            sh = np.ascontiguousarray(blocks[..., 2:4]).view("<u2")[..., 0]
            g = np.arange(8)
            low = (blocks[..., 4:8][..., g // 2] >> (4 * (g % 2))) & 15
            high = ((sh[..., None] >> (2 * g)) & 3) << 4
            scales = (d[..., None] * ((low | high).astype(np.int16) - 32)).reshape(n, -1)
            nib = blocks[..., 8:].reshape(n, -1, 16)
        idx = np.concatenate((nib & 15, nib >> 4), axis=-1).reshape(n, k)   # GGUF: byte j = (i=j, i=j+16)
        return torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(np.ascontiguousarray(scales, dtype=np.float32))

    def quant(t, bits, gs, imp):
        assert bits == 4 and gs == GS
        n, k = t.shape
        idx, sc = decode(cur["layer"], cur["projection"], cur["expert"], n, k)
        sc = sc if args.scales == "fp32" else sc.to(torch.bfloat16)
        x = t.float()
        dq = (grid[idx].view(n, k // GS, GS) * sc.float().view(n, k // GS, 1)).view(n, k)
        rel = float((dq - x).norm() / x.norm().clamp(min=1e-30))
        assert rel < 0.25, (cur, rel)
        return (idx - 8).to(torch.int8), sc

    # --mode all: every layer from the GGUF. --mode hybrid: W5 layers int5 g128 (native LSQ), the rest from the GGUF.
    install(args, torch)                      # config/report for the mode; quantizer dispatch replaced below
    installed_ops = base.q_rtn_ops            # bits 4 -> own IQ4_NL search, bits 5 -> int5 LSQ

    def q_rtn_ops(path, torch_, device):
        own, pack = installed_ops(path, torch_, device)
        return (lambda t, bits, gs, imp: quant(t, bits, gs, imp) if bits == 4 else own(t, bits, gs, imp)), pack

    base.q_rtn_ops = q_rtn_ops
    orig_report = base.report

    def report(index, routed, ple):
        r = orig_report(index, routed, ple)
        r["routed_experts"] = {"source": "llama.cpp GGUF (no requantization)", "gguf": str(args.from_gguf),
                               "format": ("alexct_iq4xs g32 (exact fp32 d * (ls - 32))" if args.scales == "fp32"
                                          else "alexct_iq4nl g32 (IQ4_XS sub-block scales -> bf16)"),
                               "builder": "tools/as1/qwen4_iq4nl_ct.py --from-gguf"}
        r["gguf_expert_tensor_types"] = used
        return r

    base.report = report


GPTQ = ("gptq-own", "gptq-ggml-xs", "gptq-ggml-nl")
GPTQ_FORMATS = {"bf16": ("bf16",), "fp32": ("fp32", "fp16", "xs")}


def gptq_defaults(args):
    """Calibration settings for --quantizer gptq-*: served scale format from --scales and the search."""
    name = args.quantizer.removeprefix("gptq-")
    if args.gptq_format is None:
        args.gptq_format = "bf16" if args.scales == "bf16" else {"ggml-xs": "xs", "ggml-nl": "fp16"}.get(name, "fp32")
    if args.gptq_format not in GPTQ_FORMATS[args.scales]:
        raise SystemExit(f"--gptq-format {args.gptq_format} does not match --scales {args.scales}: GPTQ compensates "
                         "the error of the served value, so the cache must be made in the format the CT stores")
    return name


def run_gptq_calibration(args, rest, layers):
    """Calibrate the layers missing from --gptq-cache (qwen4_gptq.py calibrate, same process)."""
    import qwen4_gptq
    q = argparse.ArgumentParser()
    q.add_argument("snapshot", type=Path)
    for opt in ("--imatrix", "--q-rtn", "--ple", "--write", "--device", "--native-lsq", "--quant-threads"):
        q.add_argument(opt)
    snapshot = q.parse_known_args(rest)[0].snapshot
    cache = Path(args.gptq_cache)
    missing = [L for L in layers if not (cache / f"layer_{L:02d}.safetensors").is_file()]
    if not missing:
        return
    if not args.calib_file:
        raise SystemExit(f"--gptq-cache lacks layers {missing}: pass --calib-file to calibrate them now, or run "
                         "qwen4_gptq.py calibrate first")
    c = argparse.ArgumentParser()
    qwen4_gptq.add_args(c)
    a = c.parse_args([])
    a.snapshot, a.cache = snapshot, cache
    a.quantizer, a.format = args.quantizer, args.gptq_format
    a.gptq_damp, a.gptq_blocksize, a.min_expert_tokens = args.gptq_damp, args.gptq_blocksize, args.min_expert_tokens
    a.calib_tokens, a.seq_len, a.calib_file = args.calib_tokens, args.seq_len, args.calib_file
    a.layers, a.imatrix, a.threads, a.resume = ",".join(map(str, layers)), args.gptq_imatrix, args.threads, True
    a.steps, a.refit, a.fma = args.steps, args.refit, args.fma
    qwen4_gptq.finish_args(a)
    if a.imatrix:
        with base.calibration(a.imatrix) as stats:
            a.stats = stats
            qwen4_gptq.calibrate(a)
    else:
        qwen4_gptq.calibrate(a)


def install_gptq(args, torch):
    """--quantizer gptq-*: expert codes/scales from the qwen4_gptq.py cache (GPTQ on the IQ4_NL codebook). Layers
    missing from the cache use the same search without error compensation (--quantizer without gptq-)."""
    import qwen4_gptq
    args.gptq_quantizer = args.quantizer
    args.quantizer = gptq_defaults(args)
    install(args, torch)
    installed_ops = base.q_rtn_ops
    cache, used, missing, metas = {}, {}, set(), {}
    fp32 = args.scales == "fp32"

    def layer(L):
        if L not in cache:
            got = qwen4_gptq.load_layer(args.gptq_cache, L)
            if got is not None:
                res, meta = got
                fmt = meta["run"]["format"]
                if meta["run"]["quantizer"] != args.gptq_quantizer or fmt not in GPTQ_FORMATS[args.scales]:
                    raise SystemExit(f"layer {L} cache is {meta['run']['quantizer']} / {fmt}, build asks "
                                     f"{args.gptq_quantizer} with --scales {args.scales}")
                metas[L] = {k: meta[k] for k in ("tokens_per_expert", "fallback_experts", "run")}
                got = {p: (r.idx, r.scale) for p, r in res.items()}
            while len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[L] = got
        return cache[L]

    def q_rtn_ops(path, torch_, device):
        own, pack = installed_ops(path, torch_, device)

        def quant(t, bits, gs, imp):
            L = CUR["layer"]
            got = layer(L) if bits == 4 else None
            if got is None:
                if bits == 4:
                    if fp32 and args.quantizer == "own":
                        raise SystemExit(f"layer {L} is not in --gptq-cache and own has no exact fp32 fallback")
                    missing.add(L)
                return own(t, bits, gs, imp)
            n, k = t.shape
            I = got["down"][0].shape[-1]
            e, proj = CUR["expert"], CUR["projection"]
            idx, sc = got["down"] if proj == "down_proj" else got["gate_up"]
            rows = slice(0, n) if proj != "up_proj" else slice(I, I + n)
            idx, exact = idx[e, rows], sc[e, rows]
            assert idx.shape == (n, k), (L, proj, idx.shape, t.shape)
            sc = exact if fp32 else exact.to(torch.bfloat16)
            assert torch.equal(sc.float(), exact), "cached scale not exact in the output format"
            used[L] = used.get(L, 0) + 1
            return (idx.long() - 8).to(torch.int8), sc

        return quant, pack

    base.q_rtn_ops = q_rtn_ops
    orig_report = base.report

    def report(index, routed, ple):
        r = orig_report(index, routed, ple)
        r["routed_experts"]["gptq"] = {
            "quantizer": args.gptq_quantizer, "cache": str(args.gptq_cache), "scale_format": args.gptq_format,
            "layers_from_cache": sorted(used), "iq4_layers_without_cache": sorted(missing),
            "per_layer": {str(L): metas[L] for L in sorted(metas)},
            "core": "tools/alexct_quant (GPTQ on the IQ4_NL codebook), calibration tools/as1/qwen4_builder/qwen4_gptq.py"}
        return r

    base.report = report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-gguf", type=Path, help="take expert codes/scales from this llama.cpp IQ4_XS/IQ4_NL GGUF")
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--refit", type=int, default=2)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--probe", type=int)
    p.add_argument("--probe-experts", type=int, default=8)
    p.add_argument("--mode", choices=("all", "hybrid"), default="hybrid")
    p.add_argument("--quantizer", choices=QUANTIZERS + GPTQ, default="own",
                   help="expert quantizer, see make_quantizer (ggml-xs / ggml-nl: bit-exact llama.cpp port)")
    p.add_argument("--gain", choices=GAINS, default="lsq",
                   help="scale gain with codes fixed: lsq (as searched), unbiased-block, unbiased-row")
    p.add_argument("--imp-unobserved", choices=("ones", "mean", "x2"), default="ones",
                   help="importance for the 183 unobserved expert projections: ones (llama.cpp and the base "
                        "builder), mean (mean of the layer's observed rows), x2 (llama.cpp's no-imatrix x^2 weight)")
    p.add_argument("--layer-mode", action="append",
                   help="per-layer override 'LAYERS:QUANTIZER[:GAIN]', e.g. 0-4,35-39:ggml-xs (repeatable)")
    p.add_argument("--layer-effort", action="append",
                   help="per-layer 'own' search effort 'LAYERS:STEPS[:REFIT]', e.g. 0-4,10-14,35-39:15:4 (repeatable)")
    p.add_argument("--fma", action="store_true", help="ggml-*: reproduce a llama.cpp build with FMA contraction")
    p.add_argument("--src-round", choices=("none", "f16"), default="none",
                   help="ggml-*: quantize F16-rounded weights (GGUF converted with --outtype f16)")
    p.add_argument("--imp-zero", choices=("floor", "keep"), default=None,
                   help="zero imatrix entries of observed experts: floor (1%% of mean; default for own) or keep "
                        "(llama.cpp; default for ggml-*)")
    p.add_argument("--scales", choices=("bf16", "fp32"), default="bf16",
                   help="bits-4 expert scales: bf16 (observer alexct_iq4nl) or the exact fp32 value llama.cpp "
                        "dequantizes with (observer alexct_iq4xs, which VLLM_ALEXCT_IQ4XS=compact serves as "
                        "IQ4_XS headers); fp32 needs --from-gguf or --quantizer/--layer-mode ggml-xs|ggml-nl with "
                        "--gain lsq")
    p.add_argument("--verify-gguf", type=Path, help="with --probe: byte-compare the ggml port with this GGUF")
    p.add_argument("--w5-native-lsq", type=Path, help="AVX2 LSQ library for the int5 g128 layers (hybrid)")
    g = p.add_argument_group("GPTQ (--quantizer gptq-own|gptq-ggml-xs|gptq-ggml-nl; see qwen4_gptq.py)")
    g.add_argument("--gptq-cache", type=Path, help="per-layer GPTQ results (made here or by qwen4_gptq.py calibrate)")
    g.add_argument("--gptq-format", choices=("bf16", "fp32", "fp16", "xs"),
                   help="served scale format the cache is made in (default: bf16 for --scales bf16; for fp32: xs "
                        "with ggml-xs, fp16 with ggml-nl, fp32 with own)")
    g.add_argument("--gptq-damp", type=float, default=0.01)
    g.add_argument("--gptq-blocksize", type=int, default=256)
    g.add_argument("--gptq-layers", help="layers to calibrate (default: every IQ4 layer of --mode)")
    g.add_argument("--gptq-imatrix", type=Path, help="pinned imatrix for experts below --min-expert-tokens")
    g.add_argument("--calib-file", action="append", help="calibration text / token ids for missing cache layers")
    g.add_argument("--calib-tokens", type=int, default=128 * 2048)
    g.add_argument("--seq-len", type=int, default=2048)
    g.add_argument("--min-expert-tokens", type=int, default=None, help="default K (2048 gate/up, 512 down)")
    args, rest = p.parse_known_args()
    if args.imp_zero is None:
        args.imp_zero = "floor" if args.quantizer.removeprefix("gptq-") == "own" else "keep"
    modes = parse_layer_modes(args.layer_mode)         # fail fast on a bad spec
    parse_layer_efforts(args.layer_effort)
    gptq = args.quantizer in GPTQ
    if gptq and (args.gptq_cache is None or args.from_gguf is not None or args.probe is not None):
        p.error("--quantizer gptq-* needs --gptq-cache and does not combine with --from-gguf or --probe")
    if args.scales == "fp32" and args.from_gguf is None and not gptq and any(
            q not in ("ggml-xs", "ggml-nl") or (g or args.gain) != "lsq"
            for q, g in [(args.quantizer, None), *modes.values()]):
        p.error("--scales fp32 keeps llama.cpp's exact scales: use --quantizer/--layer-mode ggml-xs|ggml-nl, --gain lsq")
    import torch
    torch.set_num_threads(args.threads)
    if args.probe is not None:
        q = argparse.ArgumentParser()
        q.add_argument("snapshot", type=Path)
        q.add_argument("--imatrix", type=Path, required=True)
        q.add_argument("--q-rtn", type=Path, required=args.verify_gguf is None)
        q.add_argument("--native-lsq", type=Path)
        a2 = q.parse_args(rest)
        for k, v in vars(a2).items():
            setattr(args, k, v)
        if args.verify_gguf is not None:
            return verify_gguf(args, torch)
        return probe(args, torch)
    if args.from_gguf is not None:
        install_gguf(args, torch)
    elif gptq:
        gptq_defaults(args)
        iq4_layers = [L for L in range(base.LAYERS) if args.mode == "all" or L not in base.W5]
        run_gptq_calibration(args, rest, list(layer_ranges(args.gptq_layers)) if args.gptq_layers else iq4_layers)
        install_gptq(args, torch)
    else:
        install(args, torch)
    sys.argv = [sys.argv[0]] + rest
    base.main()


if __name__ == "__main__":
    main()
