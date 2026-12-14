"""smoothquant.py (Claude Duet for Alex_C.T, 2026-12-14): SmoothQuant migration scales for all-integer exports
(W8A8 / W4A8 on Ampere int8 tensor cores; every matmul integer, activations int8 per token).

SmoothQuant (Xiao et al. 2022), per input channel j of a linear y = x W^T:
    s_j = max|X_j|^alpha / max|W_j|^(1 - alpha),     y = (x / s) (W s)^T
The export stores W * s (quantized) and either folds 1/s into whatever produces x (a norm weight) or divides x by s
inside the per-token activation quantizer. This module only finds s; it does not write checkpoints.

Model-agnostic pieces (any torch module, any naming):
  ActStats        per-channel max |x|, mean x^2 and a deterministic token reservoir of one linear input
  Collector       forward pre-hooks on every nn.Linear under a root module; linears that receive the *same* input
                  tensor (q/k/v, gate/up, a router next to a shared expert) are grouped into one site by a fingerprint
                  of the input data, not by their names
  evaluate_sites  per site and alpha: relative output error of the fake-quantized (W s, x / s) linear vs the float one
  block_errors    per family and alpha: error of a block's output (a decoder layer) with only that family
                  fake-quantized; the objective to prefer, because it sees the gates and nonlinearities after each
                  linear
  choose          one alpha per family (argmin of the block error when given, else the mean relative error of the
                  family's linears), the scales and the receipts; `mode="site"` gives one s per input shared by all
                  its consumers (needed to fold into a norm), `mode="linear"` one s per linear (in-quantizer division)
  fake_quant      context manager: the selected linears run fake W8A8 / W4A8 with the plan, for end-to-end checks
  fold_into_norm  1/s folded into an RMSNorm weight (plain w or Gemma-style 1 + w)
Families are regexes on module names (FAMILIES below: Qwen3.5/3.6/3.8/Qwen4 HF and vLLM names); pass your own list
for another model. A name under `mtp.` gets the family `mtp.<family>`, so MTP has its own alphas.

Plan file (safetensors): "<linear name>.smooth" fp32 [K] per smoothed linear; metadata "format" =
alexct_smooth_v1, "receipts" = the receipts JSON.
"""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

PLAN_FORMAT = "alexct_smooth_v1"
INT8_MAX = 127

# (family, regex on the module name). First match wins.
FAMILIES: list[tuple[str, str]] = [
    ("gdn_in", r"linear_attn\.in_proj_(qkvz|qkv|z|ba|a|b)$"),
    ("gdn_out", r"linear_attn\.out_proj$"),
    ("qsa_indexer", r"self_attn\.indexer\.\w+$"),
    ("qsa_qkv", r"self_attn\.(q_proj|k_proj|v_proj|qkv_proj)$"),
    ("qsa_o", r"self_attn\.o_proj$"),
    ("shared_gate_up", r"shared_expert\.(gate_proj|up_proj|gate_up_proj)$"),
    ("shared_down", r"shared_expert\.down_proj$"),
    ("hc_down", r"hyper_connection\w*\.(input_mix_weight_down\w*|block_inject_weight)$"),
    ("hc_up", r"hyper_connection\w*\.input_mix_weight_up$"),
    ("ple", r"\.ple\.\w+$"),
    ("dense_gate_up", r"\.mlp\.(gate_proj|up_proj|gate_up_proj)$"),
    ("dense_down", r"\.mlp\.down_proj$"),
    ("head", r"(^|\.)(lm_head|shared_head\.head)$"),
    ("mtp_fc", r"(^|\.)mtp\.(fc|eh_proj|fc_\w+)$"),
]
# Never smoothed or reported as a target: tiny or numerically special GEMMs that stay float or have their own path.
NEVER = r"(\.mlp\.gate$|shared_expert_gate$|embed_tokens$|\.experts\.)"
_MTP = re.compile(r"(^|\.)mtp\.")


def family_of(name: str, families=FAMILIES) -> str | None:
    if re.search(NEVER, name):
        return None
    for fam, rx in families:
        if re.search(rx, name):
            return fam if fam.startswith("mtp") or not _MTP.search(name) else f"mtp.{fam}"
    return None


# ------------------------------------------------------------------------------------------------ quantization


@dataclass(frozen=True)
class WeightFormat:
    """Symmetric integer weights: bits 8 or 4, group_size -1 = one scale per output row."""

    bits: int = 8
    group_size: int = -1

    @property
    def name(self) -> str:
        return f"w{self.bits}a8" + ("" if self.group_size < 0 else f"g{self.group_size}")


W8A8 = WeightFormat()


def fake_quant_weight(w: torch.Tensor, fmt: WeightFormat = W8A8) -> torch.Tensor:
    """Round-to-nearest symmetric integer weights, dequantized (fp32), per row or per group of `group_size`
    (a row shorter than one group is one group)."""
    qmax = 2 ** (fmt.bits - 1) - 1
    w = w.float()
    n, k = w.shape
    g = k if fmt.group_size < 0 or k <= fmt.group_size else fmt.group_size     # K below a group: one per row
    if k % g:
        raise ValueError(f"K={k} not a multiple of group size {g}")
    wg = w.reshape(n, k // g, g)
    scale = (wg.abs().amax(-1, keepdim=True) / qmax).clamp(min=torch.finfo(torch.float32).tiny)
    return (torch.round(wg / scale).clamp_(-qmax, qmax) * scale).reshape(n, k)


def fake_quant_act(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric int8 (dynamic), dequantized; zero rows stay zero."""
    xf = x.float()
    amax = xf.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax, torch.ones_like(amax)) / INT8_MAX
    return torch.round(xf / scale).clamp_(-INT8_MAX, INT8_MAX) * scale


def smoothing_factors(act_amax: torch.Tensor, w_colmax: torch.Tensor, alpha: float | None,
                      min_scale: float = 1e-5, max_scale: float = 1e5) -> torch.Tensor:
    """Smoothing factors s [K] fp32. alpha None = no smoothing (ones). Channels with zero or non-finite
    activation or weight maxima keep 1."""
    a = act_amax.float().flatten()
    w = w_colmax.float().flatten().to(a.device)
    if alpha is None:
        return torch.ones_like(a)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    ok = (a > 0) & (w > 0) & torch.isfinite(a) & torch.isfinite(w)
    s = torch.ones_like(a)
    s[ok] = a[ok].pow(alpha) / w[ok].pow(1.0 - alpha)
    return s.clamp_(min_scale, max_scale)


def fold_into_norm(norm_weight: torch.Tensor, s: torch.Tensor, offset: float = 0.0) -> torch.Tensor:
    """Norm weight w' with (offset + w') = (offset + w) / s, so the norm emits x / s. offset 1.0 for Gemma-style
    RMSNorm (x * (1 + w)); exact in fp32, rounds once when stored in BF16."""
    return (offset + norm_weight.float()) / s.float() - offset


def linear_rel_error(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, fmt: WeightFormat,
                     ref: torch.Tensor | None = None) -> tuple[float, float]:
    """(||x W^T - Q(x/s) Q(W s)^T||^2, ||x W^T||^2): products in x's float dtype (fp32 is plenty for errors of
    1e-4..1e-1), sums in fp64. Pass `ref` = x W^T to reuse it across alphas."""
    dt = x.dtype if x.dtype == torch.float64 else torch.float32
    xf, wf = x.to(dt), w.to(device=x.device, dtype=dt)
    ref = xf @ wf.t() if ref is None else ref
    sd = s.to(device=x.device, dtype=dt)
    got = fake_quant_act(xf / sd).to(dt) @ fake_quant_weight(wf * sd, fmt).to(dt).t()
    return float((got - ref).double().pow(2).sum()), float(ref.double().pow(2).sum())


# ------------------------------------------------------------------------------------------------ statistics


class ActStats:
    """Per-channel statistics of one linear input plus a reservoir of up to `cap` tokens (Algorithm R with a seeded
    generator: the same inputs in the same order give the same reservoir)."""

    def __init__(self, k: int, cap: int = 4096, seed: int = 0):
        self.k, self.cap = k, cap
        self.amax = torch.zeros(k)
        self.sumsq = torch.zeros(k, dtype=torch.float64)
        self.count = 0
        self.samples = torch.empty(0, k)
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        x2 = x.detach().reshape(-1, self.k).float()
        if x2.shape[0] == 0:
            return
        torch.maximum(self.amax, x2.abs().amax(0).cpu(), out=self.amax)
        self.sumsq += x2.double().pow(2).sum(0).cpu()
        x2 = x2.cpu()
        n, b = self.count, x2.shape[0]
        fill = max(0, min(self.cap - self.samples.shape[0], b))
        if fill:
            self.samples = torch.cat([self.samples, x2[:fill]])
        if b > fill:
            idx = torch.arange(n + fill, n + b, dtype=torch.float64)
            j = torch.floor(torch.rand(b - fill, generator=self.gen, dtype=torch.float64) * (idx + 1)).long()
            keep = torch.nonzero(j < self.cap).flatten()
            if keep.numel():
                jj = j[keep]
                order = torch.argsort(jj * (b + 1) + keep)                  # by slot, then arrival
                jj, src = jj[order], keep[order]
                last = torch.ones_like(jj, dtype=torch.bool)
                last[:-1] = jj[1:] != jj[:-1]                               # the latest arrival wins a slot
                self.samples[jj[last]] = x2[fill:][src[last]]
        self.count = n + b

    @property
    def mean_sq(self) -> torch.Tensor:
        return (self.sumsq / max(self.count, 1)).float()

    def merge(self, other: ActStats) -> None:
        """Combine runs or TP ranks of the same input (row-parallel ranks: build per-rank full-K stats first)."""
        torch.maximum(self.amax, other.amax, out=self.amax)
        self.sumsq += other.sumsq
        self.count += other.count
        both = torch.cat([self.samples, other.samples])
        if both.shape[0] > self.cap:
            both = both[torch.randperm(both.shape[0], generator=self.gen)[: self.cap]]
        self.samples = both


def outlier_ratio(amax: torch.Tensor) -> float:
    nz = amax[amax > 0]
    return float(nz.max() / nz.median()) if nz.numel() else 0.0


class Collector:
    """Hooks every nn.Linear under `root`. Selected linears (family_of(...) in `select`, or any family if select is
    None) get input statistics; every linear gets an input fingerprint, so a site also lists unselected consumers of
    the same tensor (e.g. the router next to the shared expert), which matters for folding.

        with Collector(layer, prefix="model.layers.3.") as c:
            for batch in data: layer(batch)
        sites = c.sites()
    """

    def __init__(self, root: torch.nn.Module, prefix: str = "", families=FAMILIES, select=None,
                 cap: int = 4096, seed: int = 0, fingerprint_calls: int = 4):
        self.root, self.prefix, self.families = root, prefix, families
        self.select = None if select is None else set(select)
        self.cap, self.seed, self.fp_calls = cap, seed, fingerprint_calls
        self.stats: dict[str, ActStats] = {}         # owner name -> stats of that input
        self.alias: dict[str, str] = {}              # consumer name -> owner name
        self.fps: dict[str, list] = defaultdict(list)
        self._fp_owner: OrderedDict = OrderedDict()
        self._proj: dict[int, torch.Tensor] = {}
        self._handles = []
        self.linears: dict[str, torch.nn.Linear] = {}
        for name, mod in root.named_modules():
            if isinstance(mod, torch.nn.Linear):
                full = prefix + name
                self.linears[full] = mod
                self._handles.append(mod.register_forward_pre_hook(self._hook(full)))

    def selected(self, name: str) -> bool:
        fam = family_of(name, self.families)
        return fam is not None and (self.select is None or fam in self.select or fam.split(".")[-1] in self.select)

    def _fingerprint(self, x: torch.Tensor):
        k = x.shape[-1]
        r = self._proj.get(k)
        if r is None:
            r = self._proj[k] = torch.randn(k, generator=torch.Generator().manual_seed(1234 + k), dtype=torch.float64)
        x2 = x.detach().reshape(-1, k)
        return k, x2.shape[0], float((x2.double() @ r.to(x2.device)).sum())

    def _hook(self, name):
        def hook(mod, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            fp = self._fingerprint(x)
            if len(self.fps[name]) < self.fp_calls:
                self.fps[name].append(fp)
            if not self.selected(name):
                return
            owner = self._fp_owner.get(fp)
            if owner is None:
                owner = self.alias.get(name, name)
                self._fp_owner[fp] = owner
                while len(self._fp_owner) > 256:
                    self._fp_owner.popitem(last=False)
                if owner not in self.stats:
                    self.stats[owner] = ActStats(x.shape[-1], self.cap, self.seed)
                self.stats[owner].add(x)
            self.alias.setdefault(name, owner)
        return hook

    def unclassified(self) -> list[str]:
        """Linears that no family regex matched (and not excluded on purpose): extend FAMILIES if any belong."""
        return [n for n in self.linears if family_of(n, self.families) is None and not re.search(NEVER, n)]

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def sites(self) -> list[Site]:
        """One Site per distinct selected input, consumers in module order."""
        groups: dict[tuple, list[str]] = defaultdict(list)
        for name in self.linears:
            if self.fps.get(name):
                groups[tuple(self.fps[name])].append(name)
        out = []
        for owner, st in self.stats.items():
            key = tuple(self.fps[owner])
            members = groups.get(key, [owner])
            consumers = [n for n in members if self.selected(n)]
            mismatch = [n for n in consumers if self.alias.get(n) != owner]
            if mismatch:
                raise RuntimeError(f"{owner}: consumers {mismatch} saw different inputs on some calls")
            out.append(Site(owner, consumers, [n for n in members if not self.selected(n)], st,
                            {n: self.linears[n].weight.detach() for n in consumers},
                            {n: family_of(n, self.families) for n in consumers}))
        return out


# ------------------------------------------------------------------------------------------------ search


@dataclass
class Site:
    name: str
    consumers: list[str]
    also_feeds: list[str]
    stats: ActStats | None
    weights: dict[str, torch.Tensor]
    families: dict[str, str]
    amax: torch.Tensor | None = None
    colmax: dict[str, torch.Tensor] = field(default_factory=dict)
    errors: dict[str, dict[str, list[float]]] = field(default_factory=dict)   # consumer -> alpha key -> [err, ref]
    tokens: int = 0


def alpha_key(a: float | None) -> str:
    return "none" if a is None else f"{a:.3f}"


def default_alphas(step: float = 0.1) -> list[float | None]:
    return [None] + [round(i * step, 4) for i in range(int(round(1 / step)) + 1)]


@torch.no_grad()
def evaluate_sites(sites: list[Site], alphas=None, fmt: WeightFormat = W8A8, mode: str = "site",
                   max_tokens: int | None = None, device=None) -> list[Site]:
    """Fill each site's error table for every alpha; then drop the reservoir and the weights (keeps amax and the
    weight column maxima, enough to rebuild s for any alpha). mode "site": s from the max over all consumers' weight
    columns (one s per input, foldable); "linear": each consumer its own s."""
    alphas = default_alphas() if alphas is None else alphas
    for site in sites:
        st = site.stats
        if st is None or st.samples.shape[0] == 0:
            raise ValueError(f"{site.name}: no calibration tokens")
        x = st.samples if max_tokens is None else st.samples[:max_tokens]
        if device is not None:
            x = x.to(device)
        site.amax, site.tokens = st.amax.clone(), st.count
        site.colmax = {n: w.abs().amax(0).float().cpu() for n, w in site.weights.items()}
        joint = torch.stack(list(site.colmax.values())).amax(0)
        for n, w in site.weights.items():
            w = w.to(device=x.device, dtype=torch.float32)
            ref = x.float() @ w.t()
            cm = joint if mode == "site" else site.colmax[n]
            site.errors[n] = {alpha_key(a): list(linear_rel_error(x, w, smoothing_factors(st.amax, cm, a), fmt, ref))
                              for a in alphas}
            del ref
        site.stats, site.weights = None, {}
    return sites


def site_scales(site: Site, alpha: float | None, mode: str = "site", names=None) -> dict[str, torch.Tensor]:
    """{linear: s} for the site's consumers (or `names` among them) at one alpha; empty for alpha None."""
    if alpha is None:
        return {}
    joint = torch.stack(list(site.colmax.values())).amax(0)
    return {n: smoothing_factors(site.amax, joint if mode == "site" else site.colmax[n], alpha)
            for n in site.consumers if names is None or n in names}


@torch.no_grad()
def block_errors(root: torch.nn.Module, run, sites: list[Site], alphas=None, fmt: WeightFormat = W8A8,
                 mode: str = "site", prefix: str = "", into: dict | None = None) -> dict:
    """Block-output objective: for each family and alpha, fake-quantize that family's linears in `root` (smoothed
    with the alpha; every other linear stays float) and measure ||run() - run()_float||^2. run() runs the block on
    a fixed evaluation batch. Unlike the per-linear error it sees what follows each linear (gates, sigmoids, the
    rest of the block). Returns (or adds to `into`) {family: {alpha key: [err, ref]}}; call after evaluate_sites."""
    alphas = default_alphas() if alphas is None else alphas
    into = {} if into is None else into
    ref = run().double()
    rn = float(ref.pow(2).sum())
    by_fam: dict[str, list[str]] = defaultdict(list)
    for site in sites:
        for n in site.consumers:
            by_fam[site.families[n]].append(n)
    for fam, names in by_fam.items():
        tab = into.setdefault(fam, {})
        for a in alphas:
            plan = {}
            for site in sites:
                plan.update(site_scales(site, a, mode, set(names)))
            with fake_quant(root, set(names), plan, fmt, prefix):
                e = float((run().double() - ref).pow(2).sum())
            acc = tab.setdefault(alpha_key(a), [0.0, 0.0])
            acc[0] += e
            acc[1] += rn
    return into


def choose(sites: list[Site], mode: str = "site", fixed: dict[str, float | None] | None = None,
           fmt: WeightFormat = W8A8, block: dict | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """Per family: alpha = argmin over the evaluated alphas of the family's error: the block-output error from
    block_errors when given for that family (summed over blocks), else the mean relative squared error of its
    linears. `fixed` overrides a family's alpha. Returns ({linear: s}, receipts). Linears whose family keeps alpha
    None get no entry (no smoothing)."""
    fixed, block = fixed or {}, block or {}
    fam_err: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for site in sites:
        for n, table in site.errors.items():
            for k, (e, r) in table.items():
                fam_err[site.families[n]][k].append(e / r if r > 0 else 0.0)
    chosen, fam_receipts = {}, {}
    for fam, table in sorted(fam_err.items()):
        lin = {k: sum(v) / len(v) for k, v in table.items()}
        blk = {k: e / r if r > 0 else 0.0 for k, (e, r) in block[fam].items()} if fam in block else None
        mean = lin if blk is None else blk
        if fam in fixed:
            best = alpha_key(fixed[fam])
            if best not in mean:
                raise ValueError(f"{fam}: alpha {best} was not evaluated")
        else:
            best = min(mean, key=lambda k: (mean[k], k != "none"))
        chosen[fam] = None if best == "none" else float(best)
        fam_receipts[fam] = {"alpha": chosen[fam], "objective": "linear" if blk is None else "block",
                             "rel_err": mean[best], "rel_err_plain": mean.get("none"),
                             "gain_vs_plain": (mean["none"] / mean[best]) if mean.get("none") and mean[best] > 0
                             else None,
                             "linears": len(next(iter(table.values()))), "rel_err_by_alpha": mean,
                             "linear_rel_err_by_alpha": lin, "source": "fixed" if fam in fixed else "search"}
    plan, site_receipts = {}, []
    for site in sites:
        joint = torch.stack(list(site.colmax.values())).amax(0)
        fams = {site.families[n] for n in site.consumers}
        alpha = {n: chosen[site.families[n]] for n in site.consumers}
        override = None
        if mode == "site" and len({chosen[f] for f in fams}) > 1:
            # One input, one s: families that disagree share the alpha that is best for this input's consumers.
            total = defaultdict(float)
            for n in site.consumers:
                for k, (e, r) in site.errors[n].items():
                    total[k] += e / r if r > 0 else 0.0
            best = min(total, key=lambda k: (total[k], k != "none"))
            override = None if best == "none" else float(best)
            alpha = dict.fromkeys(site.consumers, override)
        per = {}
        for n in site.consumers:
            a = alpha[n]
            if a is None:
                continue
            plan[n] = smoothing_factors(site.amax, joint if mode == "site" else site.colmax[n], a)
            k = alpha_key(a)
            e, r = site.errors[n][k]
            ep, rp = site.errors[n].get("none", (math.nan, 1.0))
            per[n] = {"family": site.families[n], "alpha": a, "rel_err": e / r if r else 0.0,
                      "rel_err_plain": ep / rp if rp else 0.0,
                      "best_alpha_here": min(site.errors[n], key=lambda kk: site.errors[n][kk][0])}
        site_receipts.append({"input": site.name, "consumers": site.consumers, "also_feeds": site.also_feeds,
                              "families": sorted(fams), "site_alpha_override": override,
                              "k": int(site.amax.numel()), "tokens": site.tokens,
                              "outlier_ratio": outlier_ratio(site.amax), "linears": per})
    worst = sorted(((v["rel_err"], n) for s in site_receipts for n, v in s["linears"].items()), reverse=True)[:20]
    receipts = {"format": PLAN_FORMAT, "weight_format": fmt.name, "mode": mode, "families": fam_receipts,
                "sites": site_receipts, "worst_linears": [{"linear": n, "rel_err": e} for e, n in worst]}
    return plan, receipts


def save_plan(path, plan: dict[str, torch.Tensor], receipts: dict) -> None:
    from safetensors.torch import save_file
    save_file({f"{k}.smooth": v.float().contiguous().cpu() for k, v in sorted(plan.items())}, str(path),
              metadata={"format": PLAN_FORMAT, "receipts": json.dumps(receipts)})


def load_plan(path) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != PLAN_FORMAT:
            raise ValueError(f"{path}: not an {PLAN_FORMAT} plan")
        plan = {k[: -len(".smooth")]: f.get_tensor(k) for k in f.keys() if k.endswith(".smooth")}  # noqa: SIM118
    return plan, json.loads(meta["receipts"])


def lookup(plan: dict[str, torch.Tensor], name: str) -> torch.Tensor | None:
    """The s of a linear, tolerating another wrapper prefix (`model.language_model.` vs `language_model.model.`)."""
    if name in plan:
        return plan[name]
    hits = [k for k in plan if k.endswith("." + name) or name.endswith("." + k)]
    return plan[max(hits, key=len)] if hits else None


# ------------------------------------------------------------------------------------------------ simulation


@contextmanager
def fake_quant(root: torch.nn.Module, names, plan: dict[str, torch.Tensor] | None = None,
               fmt: WeightFormat = W8A8, prefix: str = ""):
    """Inside the block, the named linears under `root` compute Q(x / s) Q(W s)^T (+ bias) with s from `plan` (ones
    if absent): the numerics of the integer GEMM, in float. Restores the modules on exit."""
    plan = plan or {}
    saved = []
    try:
        for name, mod in root.named_modules():
            full = prefix + name
            if not isinstance(mod, torch.nn.Linear) or full not in names:
                continue
            s = lookup(plan, full)
            s = torch.ones(mod.in_features) if s is None else s.float()
            s = s.to(mod.weight.device)
            wq = fake_quant_weight(mod.weight.detach() * s, fmt).to(mod.weight.dtype)
            inv = s.reciprocal()

            def fwd(x, _m=mod, _w=wq, _inv=inv):
                xq = fake_quant_act(x * _inv.to(x.dtype)).to(x.dtype)
                return torch.nn.functional.linear(xq, _w, _m.bias)

            saved.append((mod, mod.__dict__.get("forward")))
            mod.forward = fwd
        yield len(saved)
    finally:
        for mod, f in saved:
            if f is None:
                del mod.forward
            else:
                mod.forward = f


def collect_and_choose(root, run, alphas=None, fmt=W8A8, mode="site", select=None, cap=4096, prefix="",
                       fixed=None, families=FAMILIES, evaluate=None):
    """One-call helper for a model that fits: run(root) feeds the calibration batches; evaluate(root), if given,
    returns the output on a fixed batch for the block-output objective."""
    with Collector(root, prefix=prefix, families=families, select=select, cap=cap) as c:
        run(root)
    sites = evaluate_sites(c.sites(), alphas, fmt, mode)
    block = None if evaluate is None else block_errors(root, lambda: evaluate(root), sites, alphas, fmt, mode, prefix)
    return choose(sites, mode, fixed, fmt, block)
