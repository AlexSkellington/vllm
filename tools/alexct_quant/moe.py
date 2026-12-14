"""moe.py (Alex_C.T lab / Claude Duet, 2026-12-14): routed-expert GPTQ engine shared by the drivers (Qwen4, Qwen3.6).

What it does for one MoE layer (weights [E, N, K] in the HF layout, inputs x [T, K] on the primary device):
  Routing        sorted (token, weight) lists per expert from the router's top-k, built once per layer
  expert_stats   tokens per expert and sum of x^2 per input channel (the imatrix shape), for the fallback search
  quantize       GPTQ per expert batch: the batch's H is built on the device that solves it from all tokens routed
                 to those experts (one addmm per expert, the same op the old HessianAccumulator.add ran), solved,
                 dequantized, and parked at the plan's home (pinned CPU when streaming). Several targets (e.g. the
                 GGUF's gate and up rows of one fused gate_up weight) share the batch's H.
  routed_output  sum_k w_k down_e(act(gate_e x) * up_e x) in expert order on the primary device

Only one batch of H ([batch, K, K]) and one batch of expert weights are on a GPU at a time, so the 4.3 GB of
all-expert gate/up Hessians (Qwen4, Qwen3.6 at 256 experts x 2048^2) never exist. On CPU the results are
bit-identical to the old qwen4_gptq path (HessianAccumulator + gptq.quantize_experts + routed), checked by
tools/as1/qwen4_builder/test_qwen4_gptq.py against hashes of the old code."""

from dataclasses import dataclass

import torch

from . import gptq

_F32 = torch.float32


class Routing:
    """Expert-sorted routing of T tokens with top-k: for expert e, its rows tok[s:s+c] and weights w[s:s+c]."""

    def __init__(self, topi, topw, n_experts):
        dev = topi.device
        T, k = topi.shape
        flat = topi.reshape(-1)
        order = torch.argsort(flat, stable=True)
        self.tok = torch.arange(T, device=dev).repeat_interleave(k)[order]
        self.w = topw.reshape(-1)[order]
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        self.experts = experts.tolist()
        self.span = {}
        s = 0
        for e, c in zip(self.experts, counts.tolist()):
            self.span[e] = (s, c)
            s += c
        self.count = torch.zeros(n_experts, dtype=torch.int64, device="cpu")
        for e, (_, c) in self.span.items():
            self.count[e] = c
        self.top_k = k
        self.n_tokens = T
        self._tok_on = {dev: self.tok}

    def rows(self, e, dev):
        s, c = self.span.get(e, (0, 0))
        dev = torch.device(dev)
        if dev not in self._tok_on:
            self._tok_on[dev] = self.tok.to(dev)
        return self._tok_on[dev][s:s + c]


class OnDevice:
    """x (and similar per-layer tensors) copied once to every device that needs it."""

    def __init__(self, t):
        self.t = t
        self._on = {t.device: t}

    def on(self, dev):
        dev = torch.device(dev)
        if dev not in self._on:
            self._on[dev] = self.t.to(dev)
        return self._on[dev]


def expert_stats(n_experts, k, inputs, routing, dev):
    """count [E] int64 and sumsq [E, K] float64 (CPU) over each expert's rows; inputs(e, dev) -> [c, K]."""
    sumsq = torch.zeros(n_experts, k, dtype=torch.float64, device="cpu")
    for e in routing.experts:
        v = inputs(e, dev)
        sumsq[e] = (v.double() ** 2).sum(0).cpu()
    return routing.count.clone(), sumsq


def importance(count, sumsq):
    """Per-channel mean x^2 per expert (HessianAccumulator.importance)."""
    n = count.clamp(min=1).double().unsqueeze(-1)
    return (sumsq / n).float()


def batch_hessian(ids, k, dev, inputs):
    """H [len(ids), K, K] float32 on dev: sum of v v^T over each expert's routed rows (v = inputs(e, dev))."""
    H = torch.zeros(len(ids), k, k, dtype=_F32, device=dev)
    for i, e in enumerate(ids):
        v = inputs(e, dev)
        if v.shape[0] == 0:
            continue
        xf = v.to(_F32)
        H[i].addmm_(xf.t(), xf)
    return H


@dataclass
class Part:
    """GPTQ target inside one HF expert weight [E, N, K]: rows (None = all) quantized with chooser; key names it."""
    key: str
    rows: torch.Tensor | None
    chooser: object


def _cpu_result(r):
    mv = (lambda t: None if t is None else t.cpu())
    return gptq.Result(mv(r.idx), mv(r.scale), mv(r.dh), mv(r.ls), dict(r.stats))


def quantize(plan, W, parts, inputs, count, fallback_imp, *, min_tokens, damp=0.01, blocksize=256, batch=16,
             solve_dtype=torch.float64, progress=None):
    """GPTQ for experts with count >= min_tokens (batches of `batch`, round-robin over plan's devices), direct search
    with fallback_imp [E, K] for the rest. W [E, N, K] at plan.home (pinned CPU or the primary GPU).
    Returns ({part key: gptq.Result on CPU (stats: fallback, damp, gptq_loss)}, Wq at home: W with every part's rows
    replaced by its dequantized values (other rows unchanged, float32))."""
    E, N, K = W.shape
    gp = [e for e in range(E) if int(count[e]) >= min_tokens]
    gps = set(gp)
    fb = [e for e in range(E) if e not in gps]
    jobs = [("gptq", gp[i:i + batch]) for i in range(0, len(gp), batch)]
    jobs += [("direct", fb[i:i + batch]) for i in range(0, len(fb), batch)]

    def job(i, dev):
        kind, ids = jobs[i]
        t = torch.tensor(ids, device="cpu")
        Wb = W[t.to(W.device)].to(dev).float()
        out = {}
        if kind == "gptq":
            Hb = batch_hessian(ids, K, dev, inputs)
            if plan.stream and plan.cuda:
                Hb = Hb.to("cpu")          # Alex_C.T: low-VRAM: H waits on the CPU, inverse_cholesky copies it as fp64
        Wq = Wb.clone() if any(p.rows is not None for p in parts) else None
        for p in parts:
            Wp = Wb if p.rows is None else Wb[:, p.rows.to(dev)]
            if kind == "gptq":
                r = gptq.gptq_quantize(Wp, Hb, p.chooser, damp=damp, blocksize=blocksize, solve_dtype=solve_dtype)
            else:
                imp = fallback_imp[t] if fallback_imp is not None else torch.ones(len(ids), K, device="cpu")
                r = gptq.quantize_direct(Wp, imp.to(dev), p.chooser)
            dq = r.dequant()
            if Wq is None:
                Wq = dq
            else:
                Wq[:, p.rows.to(dev)] = dq
            out[p.key] = _cpu_result(r)
            del Wp
        del Wb
        if progress:
            progress(len(ids))
        return out, Wq.to(plan.home) if Wq.device != plan.home else Wq

    results = plan.run_batches(len(jobs), job)

    Wq_home = plan.empty_home(E, N, K)
    if any(p.rows is not None for p in parts):
        Wq_home.copy_(W)                                    # rows outside the parts keep the original weights
    full = {}
    for p in parts:
        n = N if p.rows is None else len(p.rows)
        idx, scale, dh, ls = gptq._alloc(E, n, K, p.chooser, "cpu")
        full[p.key] = gptq.Result(idx, scale, dh, ls, {
            "fallback": torch.zeros(E, dtype=torch.bool, device="cpu"),
            "damp": torch.full((E,), float("nan"), device="cpu"),
            "gptq_loss": torch.full((E,), float("nan"), dtype=torch.float64, device="cpu")})
    for (kind, ids), (out, Wq) in zip(jobs, results):
        t = torch.tensor(ids, device="cpu")
        Wq_home[t.to(Wq_home.device)] = Wq
        for p in parts:
            r, f = out[p.key], full[p.key]
            f.idx[t], f.scale[t] = r.idx, r.scale
            if f.dh is not None:
                f.dh[t] = r.dh
            if f.ls is not None:
                f.ls[t] = r.ls
            if kind == "gptq":
                f.stats["damp"][t] = r.stats["damp"].float().cpu()
                f.stats["gptq_loss"][t] = r.stats["gptq_loss"].cpu()
            else:
                f.stats["fallback"][t] = True
    return full, Wq_home


def routed_output(plan, x, routing, wgu, wd, act, chunk=32):
    """sum_k w_k * down_e(act(gate_e x) * up_e x) for x [T, H] on the primary device; wgu [E, 2I, H], wd [E, H, I]
    anywhere (copied to the primary `chunk` experts at a time). Experts in routing order: same sum order as before."""
    dev = x.device
    out = torch.zeros_like(x)
    I = wd.shape[-1]
    ex = routing.experts
    for c0 in range(0, len(ex), chunk):
        ids = ex[c0:c0 + chunk]
        t = torch.tensor(ids, device=wgu.device)
        gu_w = wgu[t].to(dev)
        d_w = wd[t].to(dev)
        for j, e in enumerate(ids):
            s, c = routing.span[e]
            tk = routing.tok[s:s + c]
            gu = x[tk] @ gu_w[j].t()
            y = (act(gu[:, :I]) * gu[:, I:]) @ d_w[j].t()
            out.index_add_(0, tk, y * routing.w[s:s + c].unsqueeze(-1))
        del gu_w, d_w
    return out
