"""gptq.py (Claude Duet, 2026-12-13): GPTQ on a codebook with group scales, batched over experts.

Problem: W [N, K] (out x in), inputs X [T, K]. Minimise ||X W^T - X W_hat^T||^2 = tr((W - W_hat) H (W - W_hat)^T) with
H = X^T X, where W_hat[:, k] = codebook[idx] * scale(group of k). GPTQ (Frantar et al. 2022) walks the columns in
order; after rounding column k it moves the error into the columns not yet rounded, using the upper Cholesky factor
U of H^-1: W[:, k+1:] -= (w_k - q_k) / U[k, k] * U[k, k+1:]. Columns are processed in blocks (lazy batch updates).
No act-order: groups of 32 stay contiguous. At the start of each group (or IQ4_XS super-block) the chooser
(iq4.py) picks the scale from the *current* weights, i.e. after the earlier columns' errors were pushed in.

Everything is batched over E experts that share shapes: W [E, N, K], H [E, K, K]. Experts whose token count is below
min_tokens fall back to the direct (diagonal) search with the caller's importance (e.g. the llama.cpp imatrix).

With a diagonal H every update is zero and the result equals quantize_direct() bit for bit (tests/test_gptq.py)."""

from dataclasses import dataclass, field

import torch

from .iq4 import GS, Chooser

_F32 = torch.float32


class HessianAccumulator:
    """Per-expert H = sum over routed tokens of x x^T (float32 or float64), plus token counts.

    add(x, expert_ids): x [T, K] inputs, expert_ids [T, top_k] (or [T] / list) routed experts of each row; each
    (row, expert) pair adds x x^T to that expert. add_dense(e, x): all rows of x belong to expert e."""

    def __init__(self, experts, k, dtype=_F32, device="cpu"):
        self.H = torch.zeros(experts, k, k, dtype=dtype, device=device)
        self.count = torch.zeros(experts, dtype=torch.int64)
        self.sumsq = torch.zeros(experts, k, dtype=torch.float64)

    def add_dense(self, e, x):
        if x.shape[0] == 0:
            return
        xf = x.to(self.H.dtype)
        self.H[e].addmm_(xf.t(), xf)
        self.count[e] += x.shape[0]
        self.sumsq[e] += (x.double() ** 2).sum(0)

    def add(self, x, expert_ids):
        ids = expert_ids if expert_ids.dim() == 2 else expert_ids.unsqueeze(-1)
        flat = ids.reshape(-1)
        rows = torch.arange(ids.shape[0]).unsqueeze(-1).expand_as(ids).reshape(-1)
        order = torch.argsort(flat, stable=True)
        flat, rows = flat[order], rows[order]
        experts, counts = torch.unique_consecutive(flat, return_counts=True)
        start = 0
        for e, c in zip(experts.tolist(), counts.tolist()):
            self.add_dense(e, x[rows[start:start + c]])
            start += c

    def importance(self):
        """Per-channel mean x^2 per expert [E, K] (the imatrix value llama.cpp would compute from the same tokens)."""
        n = self.count.clamp(min=1).double().unsqueeze(-1)
        return (self.sumsq / n).float()


@dataclass
class Result:
    idx: torch.Tensor                 # [E, N, K] uint8 codebook indices (0..15)
    scale: torch.Tensor               # [E, N, K/32] float32 served scales (already rounded to the output format)
    dh: torch.Tensor | None = None    # ggml: fp16 d [E, N, K/32] (nl) or [E, N, K/256] (xs)
    ls: torch.Tensor | None = None    # ggml-xs: uint8 l + 32 [E, N, K/32]
    stats: dict = field(default_factory=dict)

    def dequant(self):
        from .iq4 import grid
        E, N, K = self.idx.shape
        v = grid(self.idx.device)[self.idx.long()].view(E, N, K // GS, GS) * self.scale.view(E, N, K // GS, 1)
        return v.view(E, N, K)


def _alloc(E, N, K, chooser, device=None):
    idx = torch.empty(E, N, K, dtype=torch.uint8, device=device)
    scale = torch.empty(E, N, K // GS, dtype=_F32, device=device)
    dh = ls = None
    if chooser.name == "ggml-nl":
        dh = torch.empty(E, N, K // GS, dtype=torch.float16, device=device)
    elif chooser.name == "ggml-xs":
        dh = torch.empty(E, N, K // chooser.span, dtype=torch.float16, device=device)
        ls = torch.empty(E, N, K // GS, dtype=torch.uint8, device=device)
    return idx, scale, dh, ls


def _record(grp, j, col0, chooser, scale, dh, ls, E, N):
    gi = col0 // GS
    scale[:, :, gi] = grp.served.view(E, N)
    if chooser.name == "ggml-nl":
        dh[:, :, gi] = grp.dh.view(E, N)
    elif chooser.name == "ggml-xs":
        dh[:, :, col0 // chooser.span] = grp.dh.view(E, N)
        ls[:, :, gi] = grp.ls.view(E, N)


def quantize_direct(W, imp, chooser: Chooser):
    """No error propagation: each span/group decided on the original weights. W [E, N, K]; imp [E, K] (or [K])."""
    E, N, K = W.shape
    W = W.to(_F32)
    impr = (imp if imp.dim() == 2 else imp.unsqueeze(0).expand(E, -1)).to(_F32)
    impr = impr.unsqueeze(1).expand(E, N, K).reshape(E * N, K)
    Wr = W.reshape(E * N, K)
    idx, scale, dh, ls = _alloc(E, N, K, chooser, W.device)
    sp = chooser.span
    for s0 in range(0, K, sp):
        xs, qs = Wr[:, s0:s0 + sp], impr[:, s0:s0 + sp]
        state = chooser.begin(xs, qs)
        for j in range(sp // GS):
            grp = chooser.group(state, j, xs, qs)
            c0 = s0 + j * GS
            idx[:, :, c0:c0 + GS] = grp.pick(xs[:, j * GS:(j + 1) * GS]).view(E, N, GS).to(torch.uint8)
            _record(grp, j, c0, chooser, scale, dh, ls, E, N)
    return Result(idx, scale, dh, ls)


def inverse_cholesky(H, damp=0.01, dtype=torch.float64, retries=6, device=None):
    """Upper Cholesky factor of (H + damp * mean(diag H) I)^-1, batched [E, K, K]. Channels with zero diagonal
    (never seen) keep only the damping. If a matrix is not positive definite, its damping is raised x10 (recorded).

    Alex_C.T 2026-12-14: same arithmetic as before, done in place in one column-major [E, K, K] buffer of `dtype` (the
    layout torch.linalg works in, so no hidden layout copies): the factorization, cholesky_inverse and the upper
    factorization all write into it. Peak = that buffer + cholesky_inverse's own working copy on CUDA (two matrices;
    the out-of-place chain held three): the dense Qwen3.8 down_proj (K = 17408) needs 4.5 GiB in float64 instead of
    6.8. H may live on another device (e.g. pinned CPU in low-VRAM mode): it is copied in, one matrix at a time.
    The result (values and column-major layout) is bit-identical to the out-of-place chain (tests/test_gptq.py)."""
    E, K, _ = H.shape
    dev = H.device if device is None else torch.device(device)
    used = torch.full((E,), float(damp), dtype=dtype, device=dev)
    B = torch.empty_strided((E, K, K), (K * K, 1, K), dtype=dtype, device=dev)
    info = torch.empty(E, dtype=torch.int32, device=dev)
    mean = None
    for _ in range(retries):
        B.copy_(H)
        dd = torch.diagonal(B, dim1=-2, dim2=-1)
        if mean is None:
            mean = dd.mean(-1).clamp(min=torch.finfo(dtype).tiny)
        dd += (used * mean).unsqueeze(-1)
        torch.linalg.cholesky_ex(B, out=(B, info))
        bad = info != 0
        if not bad.any():
            torch.cholesky_inverse(B, out=B)
            torch.linalg.cholesky_ex(B, upper=True, out=(B, info))
            bad = info != 0
            if not bad.any():
                return B, used
        used = torch.where(bad, used * 10, used)
    raise RuntimeError(f"Hessian not positive definite after damping x10^{retries}")


def gptq_quantize(W, H, chooser: Chooser, *, damp=0.01, blocksize=256, imp=None, solve_dtype=torch.float64,
                  update_dtype=_F32):
    """GPTQ on W [E, N, K] with H [E, K, K]. imp [E, K]: importance the chooser's search weights use (default
    diag(H) / mean, i.e. the imatrix shape). Returns Result with stats (damping used, proxy losses)."""
    E, N, K = W.shape
    sp = chooser.span
    if K % sp or blocksize % sp:
        raise ValueError(f"K={K} and blocksize={blocksize} must be multiples of the chooser span {sp}")
    if imp is None:
        imp = torch.diagonal(H, dim1=-2, dim2=-1).to(device=W.device, dtype=_F32)   # Alex_C.T: on the solve device
        imp = imp / imp.mean(-1, keepdim=True).clamp(min=1e-30)
    impr = imp.to(device=W.device, dtype=_F32).unsqueeze(1).expand(E, N, K)          # [E, N, K] view
    U, used = inverse_cholesky(H, damp, solve_dtype, device=W.device)
    U = U.to(update_dtype)                    # Alex_C.T: the float64 factor is freed here (only fp32 U stays)
    W = W.to(update_dtype).clone()
    idx, scale, dh, ls = _alloc(E, N, K, chooser, W.device)
    loss = torch.zeros(E, dtype=torch.float64, device=W.device)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        state, grp = None, None
        for i in range(i2 - i1):
            col = i1 + i
            if col % sp == 0:
                xs = W1[:, :, i:i + sp].reshape(E * N, sp).float()
                qs = impr[:, :, col:col + sp].reshape(E * N, sp)
                state = chooser.begin(xs, qs)
                span0 = i
            if col % GS == 0:
                if col % sp:
                    xs = W1[:, :, span0:span0 + sp].reshape(E * N, sp).float()
                j = (i - span0) // GS
                grp = chooser.group(state, j, xs, qs)
                _record(grp, j, col, chooser, scale, dh, ls, E, N)
            w = W1[:, :, i]                                   # [E, N]
            q_idx = grp.pick(w.reshape(E * N, 1).float())     # [E*N, 1]
            q = grp.value(q_idx).view(E, N).to(update_dtype)
            idx[:, :, col] = q_idx.view(E, N).to(torch.uint8)
            d = U1[:, i, i].unsqueeze(-1)                     # [E, 1]
            err = (w - q) / d
            loss += ((w - q).double() ** 2 / d.double() ** 2).sum(-1) / 2
            if i + 1 < i2 - i1:
                W1[:, :, i + 1:] -= err.unsqueeze(-1) * U1[:, i, i + 1:].unsqueeze(1)
            Err1[:, :, i] = err
        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err1, U[:, i1:i2, i2:])
    return Result(idx, scale, dh, ls, {"damp": used.float(), "gptq_loss": loss})


def output_error(W, R, H):
    """tr((W - W_hat) H (W - W_hat)^T) per expert = ||X W^T - X W_hat^T||^2 for H = X^T X. W [E, N, K]."""
    D = (W.double() - R.dequant().double())
    return torch.einsum("enk,ekl,enl->e", D, H.double(), D)


def quantize_experts(W, H, count, chooser, *, min_tokens=64, fallback_imp=None, damp=0.01, blocksize=256,
                     solve_dtype=torch.float64, batch=16, progress=None):
    """GPTQ for experts with count >= min_tokens, direct search with fallback_imp [E, K] for the rest.
    W [E, N, K] (any float dtype), H [E, K, K] (rows of unseen experts may be zero), count [E]. Experts are processed
    `batch` at a time to bound memory. Returns one Result over all E (stats: fallback mask, damping, loss)."""
    E, N, K = W.shape
    idx, scale, dh, ls = _alloc(E, N, K, chooser)
    gp = (count >= min_tokens).nonzero().flatten().tolist()
    fb = [e for e in range(E) if e not in set(gp)]
    damp_used = torch.full((E,), float("nan"))
    loss = torch.full((E,), float("nan"), dtype=torch.float64)

    def put(ids, r):
        t = torch.tensor(ids)
        idx[t], scale[t] = r.idx, r.scale
        if dh is not None:
            dh[t] = r.dh
        if ls is not None:
            ls[t] = r.ls

    for b0 in range(0, len(gp), batch):
        ids = gp[b0:b0 + batch]
        t = torch.tensor(ids)
        r = gptq_quantize(W[t].float(), H[t], chooser, damp=damp, blocksize=blocksize, solve_dtype=solve_dtype)
        put(ids, r)
        damp_used[t] = r.stats["damp"]
        loss[t] = r.stats["gptq_loss"]
        if progress:
            progress(len(ids))
    for b0 in range(0, len(fb), batch):
        ids = fb[b0:b0 + batch]
        t = torch.tensor(ids)
        imp = fallback_imp[t] if fallback_imp is not None else torch.ones(len(ids), K)
        put(ids, quantize_direct(W[t].float(), imp, chooser))
        if progress:
            progress(len(ids))
    fallback = torch.zeros(E, dtype=torch.bool)
    fallback[fb] = True
    return Result(idx, scale, dh, ls, {"fallback": fallback, "damp": damp_used, "gptq_loss": loss})
