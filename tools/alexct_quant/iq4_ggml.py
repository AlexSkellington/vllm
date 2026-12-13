#!/usr/bin/env python3
"""iq4_ggml.py (Claude Duet, 2026-12-13): bit-exact torch port of llama.cpp's IQ4_XS / IQ4_NL quantizer
(ggml/src/ggml-quants.c quantize_row_iq4_nl_impl, via quantize_iq4_xs and quantize_iq4_nl), plus the variants the
AS1 session asked for. Pure float32 torch, vectorized over blocks; no ggml build needed at run time.

Exactness: every float32 operation of the C code is done as one torch float32 op in the same order, including the
sequential sums (sigma2 over the 256-weight super-block, the per-lane sums over the 32 weights of a block), the
first-maximum rules and the tie rules of best_index_iq4nl / best_index_int8 (a value exactly on a midpoint takes the
upper level). The C file sits in ggml-base, which llama.cpp's CMake builds without -march flags, so on x86-64 there
is no FMA contraction; fma=True reproduces a GCC build that does contract (e.g. CFLAGS=-march=native): checked in the
-march=haswell assembly, GCC fuses sqrtf(sigma2 + x*x), the lane sums and nearest_int(id*scale) (exactly rounded
fused multiply-adds here) but not the sigma2 sum (it vectorizes the squares first). torch's float32 sqrt is not
correctly rounded, so sqrt goes through float64 (exact for sqrt). tools/as1/qwen4_builder/test_iq4_ggml_exact.py compares this module byte for byte with the
ggml C code (old best_index_int8 version and the current mid-table version, with and without FMA).

Importance (what llama-quantize passes as quant_weights for MoE experts, tools/quantize/quantize.cpp load_imatrix):
in_sum2[e] / counts[e] for an observed expert, zeros kept as zeros; all ones for an expert with counts[e] == 0."""

import torch

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
QK_K = 256
BLOCK = 32
GROUP_MAX_EPS = 1e-15
_MAGIC = 12582912.0   # nearest_int(): fval + 1.5 * 2^23
_F32 = torch.float32


def _consts(device):
    vals = torch.tensor(KVALUES_IQ4NL, dtype=_F32, device=device)
    mid = 0.5 * (vals[1:] + vals[:-1])          # exact half-integers, as 0.5f*(values[k] + values[k+1])
    return vals, mid.contiguous()


def best_index(mid, x):
    """best_index_iq4nl(mid, x) = 15 - #{k: x < mid[k]}: index of the nearest level, a tie goes to the upper level.
    Same as the older best_index_int8 binary search for every float x (ggml-org/llama.cpp #31201)."""
    return torch.bucketize(x.contiguous(), mid, right=True)


def fma32(a, b, c):
    """Correctly rounded float32 fused multiply-add a * b + c (as vfmadd*ss), built from float64: a * b is exact in
    float64; s = p + c rounds once in float64, TwoSum gives its exact error e; rounding s to float32 can only be wrong
    when s lands exactly on a float32 midpoint, where e decides the direction."""
    a64, b64, c64 = a.double(), b.double(), c.double()
    p = a64 * b64
    s = p + c64
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)
    r = s.float()
    r64 = r.double()
    toward = torch.where(s > r64, torch.full_like(r, float("inf")), torch.full_like(r, float("-inf")))
    nb = torch.nextafter(r, toward)
    is_mid = (s != r64) & ((r64 + nb.double()) * 0.5 == s) & (e != 0)
    # s is exactly halfway between r (round-half-even pick) and nb; the exact value s + e lies past it on e's side
    go_nb = is_mid & ((e > 0) == (nb.double() > r64))
    return torch.where(go_nb, nb, r)


def _madd(acc, a, b, fma):
    return fma32(a, b, acc) if fma else acc + a * b


def _seq_sum_products(acc, a, b, fma):
    """acc += a[j] * b[j] for j in order (first dim), float32, as the C loops do."""
    for j in range(a.shape[0]):
        acc = _madd(acc, a[j], b[j], fma)
    return acc


def block_search(x, qw, ntry=7, sigma_block=QK_K, fma=False, chunk=4096, sigma2=None):
    """Per-32 scale search of quantize_row_iq4_nl_impl. x: [R, K] float32 rows (K % sigma_block == 0); qw: [K] or
    [R, K] importance or None (no imatrix: weight = x^2). sigma_block: the super-block over which sigma2 is taken
    (256 for IQ4_XS, 32 for IQ4_NL). Returns float32 [R, K/32] block scales (0 for |x| < 1e-15 blocks) and the
    per-element weights [R, K] used by the search. sigma2 [R * K / sigma_block], if given, replaces the computed
    2 * sum(x^2) / sigma_block (GPTQ re-searches one 32-group with its super-block's sigma2)."""
    R, K = x.shape
    assert K % sigma_block == 0 and sigma_block % BLOCK == 0
    vals, mid = _consts(x.device)
    xs = x.reshape(-1, sigma_block)
    nsb = xs.shape[0]
    if qw is not None:
        qw = qw.to(_F32)
        qw = (qw.expand(R, K) if qw.dim() == 1 else qw).reshape(-1, sigma_block)
    nb = sigma_block // BLOCK
    out_scale = torch.empty(nsb, nb, dtype=_F32, device=x.device)
    out_w = torch.empty(nsb, sigma_block, dtype=_F32, device=x.device)
    nt = 2 * ntry + 2 if ntry >= 0 else 1
    cvals = torch.tensor([t - 1 - ntry + KVALUES_IQ4NL[0] for t in range(1, nt)], dtype=_F32, device=x.device)
    for s0 in range(0, nsb, chunk):
        xc = xs[s0:s0 + chunk]
        B = xc.shape[0]
        if sigma2 is None:
            xt = xc.t().contiguous()
            s2c = torch.zeros(B, dtype=_F32, device=x.device)
            s2c = _seq_sum_products(s2c, xt, xt, False)      # GCC vectorizes x*x first: never contracted
            s2c = s2c * (2.0 / sigma_block)                  # 2.f/256 and 2.f/32 are exact
        else:
            s2c = sigma2[s0:s0 + chunk].to(_F32)
        xb = xc.view(B, nb, BLOCK)
        if qw is not None:
            q = qw[s0:s0 + chunk].view(B, nb, BLOCK)
            s2 = s2c.view(B, 1, 1).expand(B, nb, BLOCK)
            inner = fma32(xb, xb, s2) if fma else s2 + xb * xb
            w = q * torch.sqrt(inner.double()).float()       # torch's float32 sqrt is not correctly rounded
        else:
            w = xb * xb
        out_w[s0:s0 + B] = w.reshape(B, -1)
        ax = xb.abs()
        amax, arg = ax.max(-1)                               # first maximum, as `if (ax > amax)`
        mx = torch.gather(xb, -1, arg.unsqueeze(-1)).squeeze(-1)
        zero = ~(amax >= GROUP_MAX_EPS)
        mx = torch.where(zero, torch.ones_like(mx), mx)
        d0 = (-mx) / float(KVALUES_IQ4NL[0]) if ntry > 0 else mx / float(KVALUES_IQ4NL[0])
        idt = torch.empty(B, nb, nt, dtype=_F32, device=x.device)
        idt[..., 0] = 1.0 / d0
        if nt > 1:
            idt[..., 1:] = cvals / mx.unsqueeze(-1)
        # lanes: [nt, B, nb, 32] -> per j sequential sums
        v = idt.permute(2, 0, 1).unsqueeze(-1) * xb.unsqueeze(0)
        qv = vals[best_index(mid, v)]
        wq = w.unsqueeze(0) * qv
        wq_j = wq.permute(3, 0, 1, 2).contiguous()           # [32, nt, B, nb]
        x_j = xb.permute(2, 0, 1).unsqueeze(1).expand(BLOCK, nt, B, nb).contiguous()
        q_j = qv.permute(3, 0, 1, 2).contiguous()
        sqx = torch.zeros(nt, B, nb, dtype=_F32, device=x.device)
        sq2 = torch.zeros_like(sqx)
        for j in range(BLOCK):
            if fma:
                sqx = fma32(wq_j[j], x_j[j], sqx)
                sq2 = fma32(wq_j[j], q_j[j], sq2)
            else:
                sqx = sqx + wq_j[j] * x_j[j]
                sq2 = sq2 + wq_j[j] * q_j[j]
        pos0 = sq2[0] > 0
        d = torch.where(pos0, sqx[0] / torch.where(pos0, sq2[0], torch.ones_like(sq2[0])), torch.zeros_like(sq2[0]))
        best = d * sqx[0]
        for t in range(1, nt):
            ok = (sq2[t] > 0) & (sqx[t] * sqx[t] > best * sq2[t])
            dt = sqx[t] / torch.where(ok, sq2[t], torch.ones_like(sq2[t]))
            d = torch.where(ok, dt, d)
            best = torch.where(ok, d * sqx[t], best)
        out_scale[s0:s0 + B] = torch.where(zero, torch.zeros_like(d), d)
    return out_scale.view(R, K // BLOCK), out_w.view(R, K)


def subscale_quantize(scales, fma=False):
    """IQ4_XS super-block step: scales [R, K/32] float32 block scales -> (d fp32 [R, K/256] before fp16 rounding,
    dh fp16 [R, K/256], l int [R, K/256, 8] in [-32, 31])."""
    R = scales.shape[0]
    sb = scales.view(R, -1, QK_K // BLOCK)
    a = sb.abs()
    amax, arg = a.max(-1)                                    # first maximum, strict > from 0
    max_scale = torch.gather(sb, -1, arg.unsqueeze(-1)).squeeze(-1)
    max_scale = torch.where(amax > 0, max_scale, torch.zeros_like(max_scale))
    d = (-max_scale) / 32.0
    nz = d != 0
    idv = torch.where(nz, 1.0 / torch.where(nz, d, torch.ones_like(d)), torch.zeros_like(d))
    idb = idv.unsqueeze(-1).expand_as(sb)
    if fma:
        lf = fma32(idb, sb, torch.full_like(sb, _MAGIC)) - _MAGIC
    else:
        lf = torch.round(idb * sb)                           # (fval + 1.5*2^23) bit trick == round half even
    l = lf.clamp(-32, 31).to(torch.int32)
    return d, d.to(torch.float16), l


def codes_for_scales(x, block_scale):
    """L[j] = best_index(1/s * x[j]) with 1/0 -> 0, per 32-block; block_scale [R, K/32] float32 (the scale the codes
    are picked against)."""
    R, K = x.shape
    vals, mid = _consts(x.device)
    nz = block_scale != 0
    inv = torch.where(nz, 1.0 / torch.where(nz, block_scale, torch.ones_like(block_scale)), torch.zeros_like(block_scale))
    return best_index(mid, inv.unsqueeze(-1) * x.view(R, K // BLOCK, BLOCK)).view(R, K)


def quantize_iq4_xs(x, qw=None, ntry=7, fma=False):
    """llama.cpp quantize_iq4_xs on rows x [R, K] (K % 256 == 0). Returns dict: idx [R, K] codebook indices,
    dh fp16 [R, K/256], ls [R, K/256, 8] (stored 6-bit l + 32), scale fp32 [R, K/32] = fp32(dh) * (ls - 32) (what
    dequantize_row_iq4_xs uses), block_scale fp32 [R, K/32] (search result before the 6-bit step)."""
    x = x.to(_F32)
    R, K = x.shape
    block_scale, _ = block_search(x, qw, ntry, QK_K, fma)
    d, dh, l = subscale_quantize(block_scale, fma)
    dl = d.unsqueeze(-1) * l.to(_F32)                       # float dl = d * l (unrounded d)
    idx = codes_for_scales(x, dl.view(R, -1))
    scale = (dh.float().unsqueeze(-1) * (l.to(_F32))).view(R, -1)
    return {"idx": idx, "dh": dh, "ls": (l + 32).to(torch.uint8), "scale": scale, "block_scale": block_scale}


def quantize_iq4_nl(x, qw=None, ntry=7, fma=False):
    """llama.cpp quantize_iq4_nl (block 32, fp16 scale) on rows x [R, K]."""
    x = x.to(_F32)
    block_scale, _ = block_search(x, qw, ntry, BLOCK, fma)
    dh = block_scale.to(torch.float16)
    idx = codes_for_scales(x, block_scale) if ntry > 0 else None
    return {"idx": idx, "dh": dh, "scale": dh.float(), "block_scale": block_scale}


def pack_iq4_xs(q):
    """GGUF block_iq4_xs bytes [R, K/256*136]: d fp16, scales_h u16, scales_l[4], qs[128]."""
    idx, dh, ls = q["idx"], q["dh"], q["ls"].to(torch.int32)
    R, K = idx.shape
    nbk = K // QK_K
    out = torch.zeros(R, nbk, 136, dtype=torch.uint8)
    d16 = dh.view(torch.int16).to(torch.int32) & 0xFFFF
    out[..., 0] = (d16 & 0xFF).to(torch.uint8)
    out[..., 1] = (d16 >> 8).to(torch.uint8)
    sh = torch.zeros(R, nbk, dtype=torch.int32)
    for ib in range(8):
        sh |= (ls[..., ib] >> 4) << (2 * ib)
    out[..., 2] = (sh & 0xFF).to(torch.uint8)
    out[..., 3] = (sh >> 8).to(torch.uint8)
    for i in range(4):
        out[..., 4 + i] = ((ls[..., 2 * i] & 15) | ((ls[..., 2 * i + 1] & 15) << 4)).to(torch.uint8)
    L = idx.view(R, nbk, 8, 32).to(torch.int32)
    out[..., 8:] = (L[..., :16] | (L[..., 16:] << 4)).view(R, nbk, 128).to(torch.uint8)
    return out.view(R, -1)


def pack_iq4_nl(q):
    """GGUF block_iq4_nl bytes [R, K/32*18]: d fp16, qs[16]."""
    idx, dh = q["idx"], q["dh"]
    R, K = idx.shape
    nbk = K // BLOCK
    out = torch.zeros(R, nbk, 18, dtype=torch.uint8)
    d16 = dh.view(torch.int16).to(torch.int32) & 0xFFFF
    out[..., 0] = (d16 & 0xFF).to(torch.uint8)
    out[..., 1] = (d16 >> 8).to(torch.uint8)
    L = idx.view(R, nbk, 32).to(torch.int32)
    out[..., 2:] = (L[..., :16] | (L[..., 16:] << 4)).to(torch.uint8)
    return out.view(R, -1)
