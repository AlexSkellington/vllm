"""iq4.py (Claude Duet, 2026-12-13): IQ4_NL codebook group-scale choosers for GPTQ and for plain (diagonal) search.

A chooser decides the scale of each 32-weight group from the *current* weights of that group (GPTQ calls it when the
column walk reaches the group, after earlier columns pushed their error into it) and the importance of each input
channel, and says how a column is rounded against that scale.

  own      the vLLM builder's search (qwen4_iq4nl_ct.make_iq4nl_quantizer): weights qw * sqrt(sigma2 + x^2) with
           sigma2 = 2 mean(x^2) over the group, both extreme levels, +-steps candidate scales, refit passes; codes
           are the nearest level to x / served_scale (a tie goes to the lower level, torch.bucketize).
  ggml-nl  llama.cpp quantize_row_iq4_nl_impl with sigma2 over the 32-group (IQ4_NL), codes picked against the
           unrounded fp32 scale with best_index(x / d) as llama.cpp does, served scale fp16(d).
  ggml-xs  llama.cpp IQ4_XS: one fp16 d per 256-weight super-block and a 6-bit sub-scale l per group; served scale
           fp16(d) * l, codes picked against fp32 d * l. In GPTQ the super-block's d is fixed when the walk enters
           the super-block; each later group re-searches its own scale on the error-updated weights and re-rounds
           l against that d (so the GGUF block stays valid).

The served scale is rounded to the output format: 'bf16' (CT observer alexct_iq4nl), 'fp32' (exact, CT observer
alexct_iq4xs), 'fp16' (GGUF IQ4_NL block). ggml-xs keeps fp16(d) * l in fp32 (exact) for 'fp32' and the GGUF block.

With no error propagation (diagonal Hessian) every chooser reproduces its source quantizer bit for bit:
own == make_iq4nl_quantizer, ggml-nl == iq4_ggml.quantize_iq4_nl, ggml-xs == iq4_ggml.quantize_iq4_xs
(tests/test_gptq.py)."""

from dataclasses import dataclass

import torch

from . import iq4_ggml as g

KV_IQ4NL = g.KVALUES_IQ4NL
GS = 32
_F32 = torch.float32


def grid(device=None):
    return torch.tensor(KV_IQ4NL, dtype=_F32, device=device)


def _cast(scale, fmt):
    if fmt == "bf16":
        return scale.to(torch.bfloat16).float()
    if fmt == "fp16":
        return scale.to(torch.float16).float()
    if fmt == "fp32":
        return scale
    raise ValueError(fmt)


@dataclass
class Group:
    """One group's decision for R rows: served scale (fp32 value of what is stored), how to pick codes, extras."""
    served: torch.Tensor          # [R] float32
    pick_scale: torch.Tensor      # [R] float32, the scale codes are picked against
    pick_mode: str                # 'div' (own: nearest to x / s, tie low) or 'inv' (ggml: best_index(1/s * x))
    dh: torch.Tensor | None = None   # ggml: fp16 d ([R], per group for nl, per super-block for xs)
    ls: torch.Tensor | None = None   # ggml-xs: stored 6-bit sub-scale l + 32, [R] uint8

    def pick(self, x):
        """Codebook indices [R, C] (int64) for columns x [R, C]."""
        vals = grid(x.device)
        s = self.pick_scale.unsqueeze(-1)
        if self.pick_mode == "div":
            mids = (vals[1:] + vals[:-1]) / 2
            safe = torch.where(s == 0, torch.ones_like(s), s)
            idx = torch.bucketize((x / safe).contiguous(), mids)
            return torch.where(s == 0, torch.full_like(idx, 8), idx)
        _, mid = g._consts(x.device)
        nz = s != 0
        inv = torch.where(nz, 1.0 / torch.where(nz, s, torch.ones_like(s)), torch.zeros_like(s))
        return g.best_index(mid, inv * x)

    def value(self, idx):
        return grid(idx.device)[idx] * self.served.unsqueeze(-1)


def own_block_scale(x, qw, steps=7, refit=2):
    """The own search's fp32 least-squares scale. x [R, G, 32], qw [R or 1, G, 32] importance -> [R, G]."""
    vals = grid(x.device)
    mids = (vals[1:] + vals[:-1]) / 2

    def nearest_idx(z):
        return torch.bucketize(z.contiguous(), mids)

    sigma2 = 2 * (x * x).mean(-1, keepdim=True)
    w = qw * torch.sqrt(sigma2 + x * x)
    v = torch.gather(x, -1, x.abs().argmax(-1, keepdim=True))
    v = torch.where(v == 0, torch.ones_like(v), v)
    best_score = torch.full(v.shape, -1.0, device=x.device)
    best_scale = torch.zeros_like(v)
    wx = w * x

    def fit(L):
        sumlx = (wx * L).sum(-1, keepdim=True)
        suml2 = (w * L * L).sum(-1, keepdim=True)
        pos = suml2 > 0
        d = torch.where(pos, sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))
        return d, torch.where(pos, sumlx * sumlx / suml2.clamp(min=1e-30), torch.zeros_like(suml2))

    for target in (KV_IQ4NL[0], KV_IQ4NL[-1]):
        for st in range(-steps, steps + 1):
            d, score = fit(vals[nearest_idx(x * ((target * (1 + 0.0125 * st)) / v))])
            better = score > best_score
            best_score = torch.where(better, score, best_score)
            best_scale = torch.where(better, d, best_scale)
    for _ in range(refit):
        safe = torch.where(best_scale == 0, torch.ones_like(best_scale), best_scale)
        d, score = fit(vals[nearest_idx(x / safe)])
        better = score > best_score
        best_score = torch.where(better, score, best_score)
        best_scale = torch.where(better, d, best_scale)
    return best_scale.squeeze(-1)


class Chooser:
    """span: columns whose scales are decided together (32, or 256 for an IQ4_XS super-block)."""
    span = GS
    name = "?"

    def begin(self, x_span, imp_span):
        """Called when the walk enters a span. x_span, imp_span [R, span] current weights / importance."""
        return None

    def group(self, state, j, x_span, imp_span):
        """Decide group j (0-based within the span) from the current span weights. Returns a Group."""
        raise NotImplementedError


class OwnChooser(Chooser):
    name = "own"

    def __init__(self, fmt="bf16", steps=7, refit=2):
        self.fmt, self.steps, self.refit = fmt, steps, refit

    def group(self, state, j, x_span, imp_span):
        x = x_span[:, j * GS:(j + 1) * GS].unsqueeze(1)
        q = imp_span[:, j * GS:(j + 1) * GS].unsqueeze(1)
        s = _cast(own_block_scale(x, q, self.steps, self.refit)[:, 0], self.fmt)
        return Group(s, s, "div")


class GgmlNlChooser(Chooser):
    name = "ggml-nl"

    def __init__(self, fmt="fp16", fma=False, ntry=7):
        self.fmt, self.fma, self.ntry = fmt, fma, ntry

    def group(self, state, j, x_span, imp_span):
        x = x_span[:, j * GS:(j + 1) * GS].contiguous()
        q = imp_span[:, j * GS:(j + 1) * GS].contiguous()
        bs, _ = g.block_search(x, q, self.ntry, g.BLOCK, self.fma)
        bs = bs[:, 0]
        dh = bs.to(torch.float16)
        served = dh.float() if self.fmt in ("fp16", "fp32") else _cast(dh.float(), self.fmt)
        return Group(served, bs, "inv", dh=dh)


class GgmlXsChooser(Chooser):
    """IQ4_XS: begin() fixes the super-block's d from the weights as they are on entry (llama.cpp's own rule:
    d = -max_scale / 32 over the 8 group scales); group j > 0 re-searches its own scale on the current weights and
    rounds l = clamp(round(scale / d), -32, 31) against that d. With unchanged weights this equals quantize_iq4_xs."""
    span = g.QK_K
    name = "ggml-xs"

    def __init__(self, fmt="fp32", fma=False, ntry=7, research=True):
        self.fmt, self.fma, self.ntry, self.research = fmt, fma, ntry, research

    def _search(self, x_span, imp_span):
        bs, _ = g.block_search(x_span.contiguous(), imp_span.contiguous(), self.ntry, g.QK_K, self.fma)
        return bs                                          # [R, 8]

    def begin(self, x_span, imp_span):
        bs = self._search(x_span, imp_span)
        d, dh, l = g.subscale_quantize(bs, self.fma)      # d [R, 1], dh [R, 1], l [R, 1, 8]
        d, dh, l = d[:, 0], dh[:, 0], l[:, 0]
        nz = d != 0
        idv = torch.where(nz, 1.0 / torch.where(nz, d, torch.ones_like(d)), torch.zeros_like(d))
        return {"d": d, "dh": dh, "l": l.clone(), "idv": idv}

    def group(self, state, j, x_span, imp_span):
        d, dh, idv = state["d"], state["dh"], state["idv"]
        if j > 0 and self.research:
            xs = x_span.contiguous()
            sigma2 = (xs * xs).sum(-1) * (2.0 / g.QK_K)          # the super-block's sigma2, current weights
            cols = slice(j * g.BLOCK, (j + 1) * g.BLOCK)
            bs, _ = g.block_search(xs[:, cols].contiguous(), imp_span[:, cols].contiguous(), self.ntry, g.BLOCK,
                                   self.fma, sigma2=sigma2)
            bs = bs[:, 0]
            lf = g.fma32(idv, bs, torch.full_like(bs, g._MAGIC)) - g._MAGIC if self.fma else torch.round(idv * bs)
            state["l"][:, j] = lf.clamp(-32, 31).to(torch.int32)
        l = state["l"][:, j]
        pick = d * l.to(_F32)
        exact = dh.float() * l.to(_F32)
        served = exact if self.fmt in ("fp32", "fp16") else _cast(exact, self.fmt)
        return Group(served, pick, "inv", dh=dh, ls=(l + 32).to(torch.uint8))


def make_chooser(name, fmt, *, steps=7, refit=2, fma=False):
    """name: own | ggml-nl | ggml-xs; fmt: bf16 | fp32 | fp16 (GGUF IQ4_NL) | xs (GGUF IQ4_XS, ggml-xs only)."""
    if name == "own":
        if fmt == "xs":
            raise ValueError("own has independent group scales: write it as IQ4_NL (fp16) or CT bf16/fp32")
        return OwnChooser(fmt, steps, refit)
    if name == "ggml-nl":
        if fmt == "xs":
            raise ValueError("ggml-nl writes IQ4_NL blocks; use ggml-xs for IQ4_XS")
        return GgmlNlChooser(fmt, fma)
    if name == "ggml-xs":
        return GgmlXsChooser("fp32" if fmt == "xs" else fmt, fma)
    raise ValueError(name)
