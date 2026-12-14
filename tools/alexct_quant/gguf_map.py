"""gguf_map.py (Alex_C.T lab / Claude Duet, 2026-12-14): which tensors of a source GGUF to GPTQ, and how each one
is made from the Hugging Face weights.

The production GGUF is the recipe: its IQ4_XS / IQ4_NL tensors are the GPTQ targets (IQ4_XS -> ggml-xs chooser,
IQ4_NL -> ggml-nl or own in fp16), everything else is copied byte for byte by gguf_out.write_gguf.

  GGUFIndex   tensor types and dequantized rows of a GGUF (gguf-py's numpy dequantizers)
  Target      one GGUF tensor = rows of one or more HF weights (row index arrays, in GGUF row order), optionally with
              permuted columns; experts=True for [E, N, K] expert tensors. build() / scatter() go HF -> GGUF -> HF.
  pick()      the converter's layout is checked, not assumed: of several candidate Targets for a GGUF tensor
              (e.g. llama.cpp's V-head reorder vs none), the one whose rows match the GGUF's dequantized rows is used;
              no match is an error (a converter change, or a checkpoint that is not the GGUF's source).
Model adapters (tools/as1/alexct_gptq/qwen35.py) list the candidates; nothing here knows a model."""

from dataclasses import dataclass, field

import numpy as np
import torch

IQ4_TYPES = ("IQ4_XS", "IQ4_NL")


class GGUFIndex:
    def __init__(self, path):
        import gguf
        self.path = path
        self.reader = gguf.GGUFReader(str(path))
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.arch = self.reader.fields["general.architecture"].contents()
        self.n_layers = int(self.reader.fields[f"{self.arch}.block_count"].contents())

    def qtype(self, name):
        return self.tensors[name].tensor_type.name

    def shape(self, name):
        """Logical numpy shape ([E,] N, K). llama.cpp squeezes [1, K] weights (e.g. ffn_gate_inp_shexp) to 1-D:
        those read as one row."""
        s = tuple(int(x) for x in reversed(self.tensors[name].shape))
        return (1,) + s if len(s) == 1 else s

    def layer_tensors(self, L):
        pre = f"blk.{L}."
        return {n: self.qtype(n) for n in self.tensors if n.startswith(pre)}

    def rows(self, name, rows, expert=None):
        """Dequantized rows (float32 torch [len(rows), K]) of a 2-D tensor or of one expert of a 3-D one."""
        from gguf import quants
        t = self.tensors[name]
        data = t.data if expert is None else t.data[expert]
        if len(t.shape) == 1:
            data = data.reshape(1, -1)
        out = quants.dequantize(np.ascontiguousarray(data[np.asarray(rows)]), t.tensor_type)
        return torch.from_numpy(np.asarray(out, dtype=np.float32).reshape(len(rows), -1))

    def full(self, name):
        """The whole tensor dequantized (float32 torch, logical shape)."""
        from gguf import quants
        t = self.tensors[name]
        out = quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.array(out, dtype=np.float32).reshape(self.shape(name)))


@dataclass
class Target:
    name: str                                   # GGUF tensor name
    parts: list                                 # [(HF weight name, HF row indices in GGUF row order)]
    stage: str                                  # adapter-defined: which input the tensor sees
    cols: np.ndarray | None = None              # GGUF column j = HF column cols[j]
    experts: bool = False
    variant: str = "plain"                      # e.g. "v-reorder"; recorded in the receipt
    qtype: str | None = None                    # filled from the GGUF
    meta: dict = field(default_factory=dict)

    def build(self, get):
        """GGUF-layout float32 weight from HF weights: get(name) -> [N, K] or [E, N, K]."""
        ws = []
        for pname, rows in self.parts:
            w = get(pname)
            r = torch.as_tensor(rows, device=w.device)
            ws.append(w.index_select(-2, r))
        w = torch.cat(ws, -2) if len(ws) > 1 else ws[0]
        if self.cols is not None:
            w = w.index_select(-1, torch.as_tensor(self.cols, device=w.device))
        return w.float()

    def scatter(self, wg, get):
        """Write a GGUF-layout weight back into the HF weights (in place)."""
        if self.cols is not None:
            inv = np.empty_like(self.cols)
            inv[self.cols] = np.arange(len(self.cols))
            wg = wg.index_select(-1, torch.as_tensor(inv, device=wg.device))
        r0 = 0
        for pname, rows in self.parts:
            w = get(pname)
            n = len(rows)
            w.index_copy_(-2, torch.as_tensor(rows, device=w.device), wg.narrow(-2, r0, n).to(w.device, w.dtype))
            r0 += n

    def n_rows(self):
        return sum(len(r) for _, r in self.parts)


def _cos(a, b):
    a, b = a.double(), b.double()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-30))


def match_score(index, target, get, n_rows=24):
    """Cosine between the GGUF's dequantized rows and the candidate's rows (a few rows, first/last expert)."""
    N = target.n_rows()
    rows = np.unique(np.linspace(0, N - 1, min(N, n_rows)).round().astype(np.int64))
    if target.experts:
        E = index.shape(target.name)[0]
        scores = []
        for e in sorted({0, E - 1}):
            hf = Target(target.name, [(p, r) for p, r in target.parts], target.stage, target.cols).build(
                lambda n, e=e: get(n)[e])
            scores.append(_cos(index.rows(target.name, rows, e), hf[rows].cpu()))
        return min(scores)
    hf = target.build(get)
    return _cos(index.rows(target.name, rows), hf[rows].cpu())


def pick(index, candidates, get, threshold=0.9):
    """The candidate whose layout matches the GGUF (highest cosine, must be >= threshold)."""
    want = index.shape(candidates[0].name)
    scored = []
    for c in candidates:
        n = c.n_rows()
        shape_ok = want[-2] == n and want[-1] == (len(c.cols) if c.cols is not None else want[-1])
        scored.append((match_score(index, c, get) if shape_ok else -2.0, c))
    best, c = max(scored, key=lambda s: s[0])
    if best < threshold:
        raise ValueError(f"{candidates[0].name}: no layout matches the GGUF (best cosine "
                         f"{', '.join(f'{x.variant}={s:.3f}' for s, x in scored)}); is the checkpoint the GGUF's "
                         "source, and was it converted without Hadamard folding?")
    c.meta["match_cosine"] = round(best, 4)
    c.qtype = index.qtype(c.name)
    return c


def reorder_v_heads_index(num_k_heads, num_v_per_k, head_dim):
    """llama.cpp's _reorder_v_heads as an index: grouped-by-K V heads -> tiled (new[i] = old[idx[i]])."""
    n = num_k_heads * num_v_per_k * head_dim
    return np.arange(n).reshape(num_k_heads, num_v_per_k, head_dim).transpose(1, 0, 2).reshape(n)
