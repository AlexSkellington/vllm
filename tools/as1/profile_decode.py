#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step decode profile: GPU time per kernel family, launches, graph breaks,
GPU idle gaps and host CPU, at 1 and 2 streams.

Model-agnostic: kernels are sorted into families by name (FAMILY_RULES below,
extendable with --families) and, with --label-modules, by the nn.Module that
launched them in an eager pass, carried over to the CUDA-graph run.

Run (on the GPU box; the engine args after `--` are the usual `vllm serve`
ones, minus the model positional, which goes in --model):

    python tools/as1/profile_decode.py run --out /tmp/q4prof \
        --streams 1,2 --decode-tokens 256 --label-modules --host-cpu -- \
        --model /models/Qwen4-35B-A3B --tensor-parallel-size 2 \
        --max-num-seqs 2 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' ...

That writes /tmp/q4prof/decode.nsys-rep (+ .sqlite), decode_eager.* for the
labels, host_cpu.json, and prints profile.md (also saved there). Re-analyze
without re-running:

    python tools/as1/profile_decode.py analyze /tmp/q4prof/decode.sqlite \
        --labels /tmp/q4prof/decode_eager.sqlite --host-cpu /tmp/q4prof/host_cpu.json

`analyze` also reads torch-profiler traces (a directory of *.json[.gz], one
per rank), e.g. from `run --profiler torch` when nsys is not installed.

How it works: the engine runs with --profiler-config profiler=cuda, so each
worker brackets every iteration in an NVTX range `execute_context_C(T)_
generation_G(T)` and nsys captures only between llm.start_profile() and
stop_profile(). VLLM_LAB_NVTX_PHASES=1 (set by `run`) adds lab:forward /
lab:sample / lab:draft ranges in the model runner. Each kernel is joined to
the API call that launched it (for a graph replay, the cudaGraphLaunch) and
from there to its step and phase. Decode steps are the ones with no context
requests; they are grouped by their number of generation requests (streams).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import gzip
import json
import os
import re
import shlex
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

# ---------------------------------------------------------------------------
# Family tables. First match wins. Extend with --families FILE.json:
#   {"name_rules": [["family", "regex"], ...],
#    "module_rules": [["family", "regex"], ...],
#    "strong_families": ["family", ...]}
# New rules go in front of the built-in ones.
# ---------------------------------------------------------------------------

#: Kernel-name rules (re.search, case-sensitive unless (?i)).
FAMILY_RULES: list[tuple[str, str]] = [
    ("memcpy/memset", r"^\[(memcpy|memset)"),
    (
        "all_reduce",
        (
            r"cross_device_reduce|[Aa]ll[_]?[Rr]educe|ncclDevKernel|ncclKernel|"
            r"reduce_scatter|ReduceScatter|all_gather|AllGather|one_?shot|two_?shot|"
            r"custom_ar|ar_int8|allreduce|twoshotAllreduce|oneshotAllreduce"
        ),
    ),
    (
        "qsa_indexer",
        r"qsa_mqa|qsa_select|indexer|topKPerRow|gvr|_qsa_.*topk|radix_topk",
    ),
    (
        "moe_routing",
        (
            r"(?i)fused_topk|topk_?gating|grouped_topk|moe_align|align_block|"
            r"count_and_sort|sort_tokens|expert_(ids|map)|moe_sum|moe_combine|"
            r"routing_kernel|router"
        ),
    ),
    ("moe_gemm (humming)", r"^humming\b|humming<|\bhumming\("),
    (
        "qsa_attention",
        (
            r"(?i)qsa|iq4_nl|score_iq4|pv_iq4|store_iq4|hisparse|sparse_paged|"
            r"merge_splitk|flash|fmha|_attn|attention|paged_attention|int4_per_token"
        ),
    ),
    (
        "gdn",
        (
            r"(?i)gated_delta|delta_rule|fused_recurrent|chunk_|fla_|causal_conv1d|"
            r"conv1d|l2norm|gdn|kda|_ssm|mamba"
        ),
    ),
    ("hyperconnection", r"(?i)_hc_|^hc_|hyper|gated_residual|grouped_gemma_rmsnorm"),
    ("ple", r"(?i)(^|_)ple(_|$)|ngram|q8_0"),
    ("norm", r"(?i)rms_?norm|layer_?norm|_norm_|rsqrt"),
    (
        "act/quant",
        r"(?i)quant|per_token|act_and_mul|silu|swiglu|gelu|sigmoid_gate",
    ),
    (
        "sampling",
        (
            r"(?i)sampl|argmax|gumbel|rejection|penalt|top_p|top_k|softmax|"
            r"exponential|logprob"
        ),
    ),
    (
        "dense_gemm",
        (
            r"(?i)gemm|matmul|cutlass|xmma|sm80_|sm86_|ampere_|nvjet|cublas|marlin|"
            r"wvsplitk|splitk|skinny|scaled_mm|_mm_"
        ),
    ),
    (
        "elementwise/copy",
        (
            r"(?i)elementwise|vectorized|catarray|index_select|gather|scatter|copy|"
            r"fill|reduce_kernel|triton_(poi|red|per)|arange|where|cumsum"
        ),
    ),
    ("other", r".*"),
]

#: Module-label rules ("dotted.path.with.*|ClassName"), tried innermost first.
MODULE_RULES: list[tuple[str, str]] = [
    ("mtp_draft", r"^draft\b"),
    ("ple", r"\.ple\b|[Nn]gram|PLE|per_layer_emb"),
    ("moe_router", r"\.mlp\.gate\||\.router\b|Router"),
    ("shared_expert", r"(?i)shared_expert"),
    ("moe_gemm (routed)", r"\.experts\b|FusedMoE"),
    ("qsa_indexer", r"(?i)indexer"),
    ("qsa_attention", r"self_attn|QSA|Attention"),
    ("gdn", r"linear_attn|GatedDeltaNet|DeltaNet"),
    ("hyperconnection", r"(?i)hyper_connection|GatedResidual|HyperConnection"),
    ("lm_head", r"lm_head|logits_processor|LogitsProcessor"),
    ("embedding", r"embed_tokens|Embedding"),
    ("norm", r"(?i)norm\|"),
]

#: Name families that win over a module label (the all-reduce at the end of
#: an MoE block is still an all-reduce).
STRONG_FAMILIES = {"all_reduce", "memcpy/memset"}

#: Phase families: everything launched inside these lab: ranges.
PHASE_FAMILIES = {"sample": "sampling", "draft": "mtp_draft"}

STEP_RE = re.compile(
    r"execute_(?:\d+_)?context_(\d+)\((?:sq)?(\d+)[^)]*\)_generation_(\d+)\((?:sq)?(\d+)"
)
LAB_PHASE_PREFIX = "lab:"
LAB_MODULE_PREFIX = "lab:mod:"


# ---------------------------------------------------------------------------
# Normalized trace
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Kernel:
    proc: int
    device: int
    stream: int
    start: int  # ns
    end: int
    name: str
    corr: int | None
    graph: bool | None  # launched by a CUDA graph; None if unknown


@dataclasses.dataclass
class Api:
    proc: int
    tid: int
    start: int
    end: int
    name: str
    corr: int


@dataclasses.dataclass
class Range:
    proc: int
    tid: int
    start: int
    end: int
    text: str


@dataclasses.dataclass
class Trace:
    kernels: list[Kernel]
    apis: list[Api]
    ranges: list[Range]
    source: str
    graph_nodes_visible: bool = False


def _short_name(name: str) -> str:
    """Strip template arguments and parameter lists from a demangled name."""
    name = name.strip()
    if name.startswith("void "):
        name = name[5:]
    out, depth = [], 0
    for ch in name:
        if ch in "<(":
            if depth == 0:
                out.append("<>" if ch == "<" else "")
            depth += 1
        elif ch in ">)":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    short = "".join(out).strip()
    return short or name


# --- nsys sqlite -------------------------------------------------------------


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    except sqlite3.DatabaseError:
        return set()


def _pid(global_id: int | None) -> int:
    return 0 if global_id is None else (int(global_id) >> 24) & 0xFFFFFF


def _tid(global_tid: int | None) -> int:
    return 0 if global_tid is None else int(global_tid) & 0xFFFFFF


def load_nsys_sqlite(path: str | os.PathLike) -> Trace:
    db = sqlite3.connect(str(path))
    strings: dict[int, str] = {}
    if _columns(db, "StringIds"):
        strings = dict(db.execute("SELECT id, value FROM StringIds"))

    kernels: list[Kernel] = []
    kcols = _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    graph_visible = False
    if kcols:
        name_col = "demangledName" if "demangledName" in kcols else "shortName"
        graph_col = "graphNodeId" if "graphNodeId" in kcols else "NULL"
        pid_col = "globalPid" if "globalPid" in kcols else "NULL"
        for start, end, dev, stream, corr, gpid, name_id, gnode in db.execute(
            f"SELECT start, end, deviceId, streamId, correlationId, {pid_col}, "
            f"{name_col}, {graph_col} FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            graph = None if graph_col == "NULL" else bool(gnode)
            graph_visible |= bool(gnode)
            name = strings.get(name_id, str(name_id))
            kernels.append(
                Kernel(_pid(gpid), dev, stream, start, end, name, corr, graph)
            )
    for table, label in (
        ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"),
        ("CUPTI_ACTIVITY_KIND_MEMSET", "memset"),
    ):
        cols = _columns(db, table)
        if not cols:
            continue
        pid_col = "globalPid" if "globalPid" in cols else "NULL"
        graph_col = "graphNodeId" if "graphNodeId" in cols else "NULL"
        kind = "copyKind" if "copyKind" in cols else "NULL"
        for start, end, dev, stream, corr, gpid, gnode, ck in db.execute(
            f"SELECT start, end, deviceId, streamId, correlationId, {pid_col}, "
            f"{graph_col}, {kind} FROM {table}"
        ):
            name = f"[{label}{'' if ck is None else f' kind={ck}'}]"
            graph = None if graph_col == "NULL" else bool(gnode)
            kernels.append(
                Kernel(_pid(gpid), dev, stream, start, end, name, corr, graph)
            )

    apis: list[Api] = []
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if not _columns(db, table):
            continue
        for start, end, gtid, corr, name_id in db.execute(
            f"SELECT start, end, globalTid, correlationId, nameId FROM {table}"
        ):
            apis.append(
                Api(
                    _pid(gtid),
                    _tid(gtid),
                    start,
                    end,
                    strings.get(name_id, str(name_id)),
                    corr,
                )
            )

    ranges: list[Range] = []
    ncols = _columns(db, "NVTX_EVENTS")
    if ncols:
        text_id = "textId" if "textId" in ncols else "NULL"
        for start, end, gtid, text, tid_ in db.execute(
            f"SELECT start, end, globalTid, text, {text_id} FROM NVTX_EVENTS "
            "WHERE end IS NOT NULL"
        ):
            if text is None and tid_ is not None:
                text = strings.get(tid_)
            if text:
                ranges.append(Range(_pid(gtid), _tid(gtid), start, end, text))
    db.close()
    return Trace(kernels, apis, ranges, str(path), graph_visible)


# --- torch profiler chrome trace ------------------------------------------


def _load_json(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def load_torch_traces(paths: Sequence[Path]) -> Trace:
    kernels: list[Kernel] = []
    apis: list[Api] = []
    ranges: list[Range] = []
    graph_visible = False
    for proc, path in enumerate(paths):
        events = _load_json(path)
        events = (
            events.get("traceEvents", events) if isinstance(events, dict) else events
        )
        for ev in events:
            if ev.get("ph") != "X":
                continue
            cat = ev.get("cat", "")
            start = int(float(ev["ts"]) * 1000)
            end = start + int(float(ev.get("dur", 0)) * 1000)
            args = ev.get("args", {}) or {}
            name = ev.get("name", "")
            if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
                if cat != "kernel":
                    name = f"[{'memcpy' if cat == 'gpu_memcpy' else 'memset'}]"
                gnode = args.get("graph node id")
                graph_visible |= bool(gnode)
                kernels.append(
                    Kernel(
                        proc,
                        int(args.get("device", 0) or 0),
                        int(args.get("stream", 0) or 0),
                        start,
                        end,
                        name,
                        args.get("correlation"),
                        None if gnode is None else bool(gnode),
                    )
                )
            elif cat in ("cuda_runtime", "cuda_driver"):
                corr = args.get("correlation")
                if corr is not None:
                    apis.append(
                        Api(proc, int(ev.get("tid", 0) or 0), start, end, name, corr)
                    )
            elif cat == "user_annotation":
                ranges.append(Range(proc, int(ev.get("tid", 0) or 0), start, end, name))
    return Trace(kernels, apis, ranges, ",".join(map(str, paths)), graph_visible)


def load_trace(path: str | os.PathLike, nsys: str = "nsys") -> Trace:
    p = Path(path)
    if p.is_dir():
        files = sorted(
            f
            for f in p.iterdir()
            if f.name.endswith((".json", ".json.gz", ".pt.trace.json.gz"))
        )
        if not files:
            raise SystemExit(f"no torch trace files in {p}")
        return load_torch_traces(files)
    if p.suffix == ".nsys-rep":
        sqlite_path = p.with_suffix(".sqlite")
        if not sqlite_path.exists():
            export_sqlite(p, nsys)
        p = sqlite_path
    if p.suffix in (".json", ".gz"):
        return load_torch_traces([p])
    return load_nsys_sqlite(p)


def export_sqlite(rep: Path, nsys: str = "nsys") -> Path:
    out = rep.with_suffix(".sqlite")
    subprocess.run(
        [
            nsys,
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "--output",
            str(out),
            str(rep),
        ],
        check=True,
    )
    return out


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


class Classifier:
    def __init__(
        self,
        name_rules: Iterable[tuple[str, str]] = FAMILY_RULES,
        module_rules: Iterable[tuple[str, str]] = MODULE_RULES,
        strong: Iterable[str] = STRONG_FAMILIES,
    ):
        self.name_rules = [(f, re.compile(r)) for f, r in name_rules]
        self.module_rules = [(f, re.compile(r)) for f, r in module_rules]
        self.strong = set(strong)
        self._name_cache: dict[str, str] = {}

    @classmethod
    def with_extra(cls, path: str | None) -> Classifier:
        if not path:
            return cls()
        extra = json.loads(Path(path).read_text())
        return cls(
            [tuple(r) for r in extra.get("name_rules", [])] + FAMILY_RULES,
            [tuple(r) for r in extra.get("module_rules", [])] + MODULE_RULES,
            set(extra.get("strong_families", [])) | STRONG_FAMILIES,
        )

    def by_name(self, name: str) -> str:
        fam = self._name_cache.get(name)
        if fam is None:
            short = _short_name(name)
            fam = next(
                (f for f, r in self.name_rules if r.search(short) or r.search(name)),
                "other",
            )
            self._name_cache[name] = fam
        return fam

    def by_modules(self, stack: Sequence[str]) -> str | None:
        for label in reversed(stack):  # innermost first
            for fam, rule in self.module_rules:
                if rule.search(label):
                    return fam
        return None

    def classify(
        self, name: str, phase: str | None, modules: Sequence[str] = ()
    ) -> str:
        fam = self.by_name(name)
        if fam in self.strong:
            return fam
        if phase in PHASE_FAMILIES:
            return PHASE_FAMILIES[phase]
        mod = self.by_modules(modules) if modules else None
        return mod or fam


# ---------------------------------------------------------------------------
# Step attribution
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Step:
    proc: int
    index: int
    start: int
    end: int  # NVTX range end (execute_model only)
    next_start: int
    ctx_reqs: int
    ctx_tokens: int
    gen_reqs: int
    gen_tokens: int
    kernels: list[tuple[Kernel, str | None, tuple[str, ...], Api | None]] = (
        dataclasses.field(default_factory=list)
    )

    @property
    def is_decode(self) -> bool:
        return self.ctx_reqs == 0 and self.gen_reqs > 0


def _stacks_at(ranges: list[Range], times: list[int]) -> list[tuple[Range, ...]]:
    """Open ranges (outermost first) of one thread at each sorted time.

    NVTX push/pop ranges of one thread nest, so one sweep with a stack works.
    """
    ranges = sorted(ranges, key=lambda r: (r.start, -r.end))
    out: list[tuple[Range, ...]] = []
    stack: list[Range] = []
    i = 0
    for t in times:
        while i < len(ranges) and ranges[i].start <= t:
            r = ranges[i]
            while stack and stack[-1].end < r.start:
                stack.pop()
            stack.append(r)
            i += 1
        while stack and stack[-1].end < t:
            stack.pop()
        # A range that closed below an open child cannot happen with push/pop;
        # filter anyway so start/end ranges from other domains stay correct.
        out.append(tuple(r for r in stack if r.end >= t))
    return out


def build_steps(trace: Trace) -> dict[int, list[Step]]:
    """Steps per process from the worker's execute_* NVTX ranges."""
    by_proc: dict[int, list[Range]] = collections.defaultdict(list)
    lab_by_thread: dict[tuple[int, int], list[Range]] = collections.defaultdict(list)
    for r in trace.ranges:
        if STEP_RE.search(r.text):
            by_proc[r.proc].append(r)
        elif r.text.startswith(LAB_PHASE_PREFIX):
            lab_by_thread[(r.proc, r.tid)].append(r)
    steps: dict[int, list[Step]] = {}
    for proc, rs in by_proc.items():
        rs.sort(key=lambda r: r.start)
        out = []
        for i, r in enumerate(rs[:-1]):  # the last step has no end bound
            m = STEP_RE.search(r.text)
            assert m is not None
            out.append(
                Step(
                    proc,
                    i,
                    r.start,
                    r.end,
                    rs[i + 1].start,
                    int(m.group(1)),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                )
            )
        steps[proc] = out

    api_by_corr = {(a.proc, a.corr): a for a in trace.apis}
    starts = {p: [s.start for s in ss] for p, ss in steps.items()}
    # Open lab: ranges of each launching API call, one sweep per thread.
    stack_of: dict[int, tuple[Range, ...]] = {}
    calls: dict[tuple[int, int], list[Api]] = collections.defaultdict(list)
    for a in trace.apis:
        if (a.proc, a.tid) in lab_by_thread:
            calls[(a.proc, a.tid)].append(a)
    for key, apis in calls.items():
        apis.sort(key=lambda a: a.start)
        for a, st in zip(apis, _stacks_at(lab_by_thread[key], [a.start for a in apis])):
            stack_of[id(a)] = st
    for k in trace.kernels:
        api = api_by_corr.get((k.proc, k.corr)) if k.corr is not None else None
        proc = api.proc if api is not None else k.proc
        if proc not in steps:
            continue
        t = api.start if api is not None else k.start
        i = bisect.bisect_right(starts[proc], t) - 1
        if i < 0:
            continue
        step = steps[proc][i]
        if t >= step.next_start:
            continue
        phase, modules = None, ()
        stack = stack_of.get(id(api), ()) if api is not None else ()
        if stack:
            phases = [
                r.text[len(LAB_PHASE_PREFIX) :]
                for r in stack
                if not r.text.startswith(LAB_MODULE_PREFIX)
            ]
            phase = phases[-1] if phases else None
            modules = tuple(
                r.text[len(LAB_MODULE_PREFIX) :]
                for r in stack
                if r.text.startswith(LAB_MODULE_PREFIX)
            )
        step.kernels.append((k, phase, modules, api))
    for ss in steps.values():
        for s in ss:
            s.kernels.sort(key=lambda item: item[0].start)
    return steps


def _is_graph_launch(api: Api | None) -> bool:
    return api is not None and "GraphLaunch" in api.name


def _in_graph(k: Kernel, api: Api | None) -> bool:
    if k.graph is not None:
        return k.graph
    return _is_graph_launch(api)


# ---------------------------------------------------------------------------
# Label transfer from an eager, module-labeled run
# ---------------------------------------------------------------------------


def label_table(
    trace: Trace, classifier: Classifier
) -> dict[int, dict[str, list[str]]]:
    """Per stream count: kernel name -> family of its k-th launch in forward."""
    tables: dict[int, dict[str, list[str]]] = {}
    for steps in build_steps(trace).values():
        for s in steps:
            if not s.is_decode or s.gen_reqs in tables:
                continue
            per_name: dict[str, list[str]] = collections.defaultdict(list)
            labeled = False
            for k, phase, modules, _api in s.kernels:
                if phase not in (None, "forward"):
                    continue
                labeled |= bool(modules)
                per_name[k.name].append(classifier.classify(k.name, phase, modules))
            if labeled:
                tables[s.gen_reqs] = dict(per_name)
        if tables:
            break  # one rank is enough: ranks run the same kernels
    return tables


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _union_length(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


@dataclasses.dataclass
class GroupStats:
    streams: int
    steps: int = 0
    ranks: set = dataclasses.field(default_factory=set)
    gen_tokens: int = 0
    period: list = dataclasses.field(default_factory=list)  # host step period
    gpu_period: list = dataclasses.field(default_factory=list)
    busy: list = dataclasses.field(default_factory=list)
    fam_time: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    fam_count: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    fam_names: dict = dataclasses.field(
        default_factory=lambda: collections.defaultdict(collections.Counter)
    )
    kernels: int = 0
    graph_kernels: int = 0
    eager_kernels: int = 0
    graph_launches: int = 0
    fwd_graph_launches: int = 0
    fwd_eager: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    fwd_eager_time: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    gaps_by_next: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    gaps_count: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    phase_host: collections.Counter = dataclasses.field(
        default_factory=collections.Counter
    )
    labeled_by_transfer: int = 0


def aggregate(
    trace: Trace,
    classifier: Classifier,
    labels: dict[int, dict[str, list[str]]] | None = None,
    gap_threshold_us: float = 5.0,
) -> dict[int, GroupStats]:
    steps_by_proc = build_steps(trace)
    groups: dict[int, GroupStats] = {}
    phase_ranges: dict[int, list[Range]] = collections.defaultdict(list)
    for r in trace.ranges:
        if r.text.startswith(LAB_PHASE_PREFIX) and not r.text.startswith(
            LAB_MODULE_PREFIX
        ):
            phase_ranges[r.proc].append(r)
    for rs in phase_ranges.values():
        rs.sort(key=lambda r: r.start)

    gap_ns = int(gap_threshold_us * 1000)
    for proc, steps in steps_by_proc.items():
        pstarts = [r.start for r in phase_ranges.get(proc, [])]
        for idx, s in enumerate(steps):
            # Decode steps group by streams; pure prefill steps by -tokens.
            if s.is_decode:
                key, tokens = s.gen_reqs, s.gen_tokens
            elif s.ctx_reqs and not s.gen_reqs:
                key, tokens = -s.ctx_tokens, s.ctx_tokens
            else:
                continue
            if not s.kernels:
                continue
            g = groups.setdefault(key, GroupStats(key))
            g.steps += 1
            g.ranks.add(proc)
            g.gen_tokens += tokens
            g.period.append(s.next_start - s.start)
            first = min(k.start for k, *_ in s.kernels)
            nxt = steps[idx + 1] if idx + 1 < len(steps) else None
            if nxt is not None and nxt.kernels:
                g.gpu_period.append(min(k.start for k, *_ in nxt.kernels) - first)
            g.busy.append(_union_length([(k.start, k.end) for k, *_ in s.kernels]))

            occurrence: collections.Counter = collections.Counter()
            table = (labels or {}).get(s.gen_reqs)
            seen_launch: set[int] = set()
            prev_end_by_dev: dict[int, int] = {}
            for k, phase, modules, api in s.kernels:
                fam = classifier.classify(k.name, phase, modules)
                if table is not None and phase in (None, "forward") and not modules:
                    i = occurrence[k.name]
                    occurrence[k.name] += 1
                    fams = table.get(k.name)
                    if fams and i < len(fams) and fam not in classifier.strong:
                        if fams[i] != fam:
                            g.labeled_by_transfer += 1
                        fam = fams[i]
                dur = k.end - k.start
                g.fam_time[fam] += dur
                g.fam_count[fam] += 1
                g.fam_names[fam][_short_name(k.name)] += dur
                g.kernels += 1
                graph = _in_graph(k, api)
                if graph:
                    g.graph_kernels += 1
                else:
                    g.eager_kernels += 1
                if _is_graph_launch(api) and api.corr not in seen_launch:
                    seen_launch.add(api.corr)
                    g.graph_launches += 1
                    if phase == "forward":
                        g.fwd_graph_launches += 1
                if phase == "forward" and not graph:
                    g.fwd_eager[_short_name(k.name)] += 1
                    g.fwd_eager_time[_short_name(k.name)] += dur
                prev_end = prev_end_by_dev.get(k.device)
                if prev_end is not None and k.start - prev_end > gap_ns:
                    key = f"{fam}: {_short_name(k.name)}"
                    g.gaps_by_next[key] += k.start - prev_end
                    g.gaps_count[key] += 1
                prev_end_by_dev[k.device] = max(prev_end or 0, k.end)
            # Host time in each lab: phase range inside this step.
            lo = bisect.bisect_left(pstarts, s.start)
            hi = bisect.bisect_left(pstarts, s.next_start)
            for r in phase_ranges.get(proc, [])[lo:hi]:
                g.phase_host[r.text[len(LAB_PHASE_PREFIX) :]] += r.end - r.start
    return groups


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _ms(ns: float) -> str:
    return f"{ns / 1e6:.3f}"


def _med(xs: list) -> float:
    return statistics.median(xs) if xs else 0.0


def render(
    trace: Trace,
    groups: dict[int, GroupStats],
    host_cpu: dict | None = None,
    labels_used: bool = False,
    top_names: int = 2,
) -> str:
    lines = [f"## Decode/prefill profile: `{Path(trace.source).name}`", ""]
    if not groups:
        lines += [
            (
                "No decode steps found. The trace needs the workers' NVTX step "
                'ranges (`--profiler-config \'{"profiler": "cuda"}\'` under nsys '
                "with `-t cuda,nvtx`, or the torch profiler), captured while "
                "requests were decoding."
            ),
            "",
        ]
    graph_note = (
        "graph kernels visible (nsys --cuda-graph-trace=node)"
        if trace.graph_nodes_visible
        else "no per-node graph kernel records: a graph replay may show as one "
        "launch with its kernels missing; use nsys --cuda-graph-trace=node"
    )
    lines += [f"Source: {len(trace.kernels)} GPU records, {graph_note}.", ""]
    for streams in sorted(groups):
        g = groups[streams]
        ranks = max(1, len(g.ranks))
        n = g.steps / ranks  # steps per rank
        steps = g.steps

        def per(x: float, steps: int = steps) -> float:  # per step, per rank
            return x / steps

        busy = _med(g.busy)
        gpu_period = _med(g.gpu_period)
        if streams < 0:
            title = f"### Prefill, {-streams} tokens/step: {n:.0f} steps x {ranks} "
            title += f"rank(s), GPU {-streams / max(busy, 1) * 1e9:.0f} tok/s busy"
        else:
            title = (
                f"### {streams} stream{'s' if streams != 1 else ''}: "
                f"{n:.0f} decode steps x {ranks} rank(s), "
                f"{g.gen_tokens / g.steps:.1f} scheduled tokens/step"
            )
        lines += [
            title,
            "",
            "| per step (median, per rank) | value |",
            "|---|---|",
            f"| host step period (ms) | {_ms(_med(g.period))} |",
            f"| GPU step period (ms) | {_ms(gpu_period)} |",
            f"| GPU busy (ms) | {_ms(busy)} |",
            f"| GPU idle in step (ms) | {_ms(max(0.0, gpu_period - busy))} |",
            f"| kernels + copies launched | {per(g.kernels):.1f} |",
            (
                f"| of which in CUDA graphs / eager | {per(g.graph_kernels):.1f} / "
                f"{per(g.eager_kernels):.1f} |"
            ),
            (
                f"| graph launches (all / in forward) | {per(g.graph_launches):.2f} / "
                f"{per(g.fwd_graph_launches):.2f} |"
            ),
        ]
        for phase in ("forward", "sample", "draft"):
            if g.phase_host.get(phase):
                lines.append(
                    f"| host time in lab:{phase} (ms) | "
                    f"{_ms(per(g.phase_host[phase]))} |"
                )
        lines += [
            "",
            "| family | GPU ms/step | % of busy | launches/step | top kernels |",
            "|---|---|---|---|---|",
        ]
        total_busy = sum(g.busy) or 1
        for fam, t in g.fam_time.most_common():
            tops = ", ".join(
                f"`{name[:48]}` {_ms(per(v))}"
                for name, v in g.fam_names[fam].most_common(top_names)
            )
            lines.append(
                f"| {fam} | {_ms(per(t))} | {100 * t / total_busy:.1f} | "
                f"{per(g.fam_count[fam]):.1f} | {tops} |"
            )
        lines.append("\n(Kernel time sums can exceed busy time when streams overlap.)")
        if g.fwd_eager:
            lines += [
                "",
                "Eager kernels inside the forward (graph breaks or eager ops):",
                "",
                "| kernel | launches/step | GPU ms/step |",
                "|---|---|---|",
            ]
            for name, c in g.fwd_eager.most_common(12):
                lines.append(
                    f"| `{name[:60]}` | {per(c):.2f} | "
                    f"{_ms(per(g.fwd_eager_time[name]))} |"
                )
        if g.gaps_by_next:
            lines += [
                "",
                (
                    "GPU idle gaps over the threshold, by the kernel that ends them "
                    "(the GPU waited for the host or another stream before it):"
                ),
                "",
                "| next kernel | gaps/step | idle ms/step |",
                "|---|---|---|",
            ]
            for key, t in g.gaps_by_next.most_common(10):
                lines.append(
                    f"| `{key[:70]}` | {per(g.gaps_count[key]):.2f} | {_ms(per(t))} |"
                )
        if labels_used:
            lines.append(
                f"\nModule labels carried over from the eager run changed the "
                f"family of {per(g.labeled_by_transfer):.1f} launches/step."
            )
        lines.append("")
    if host_cpu:
        lines += render_host_cpu(host_cpu)
    return "\n".join(lines)


def render_host_cpu(host_cpu: dict, top: int = 8) -> list[str]:
    lines = ["### Host CPU (per output token, all engine processes)", ""]
    for phase, data in host_cpu.items():
        tokens = max(1, data["tokens"])
        total = sum(t["cpu_s"] for t in data["threads"])
        lines += [
            (
                f"**{phase}**: {data['tokens']} tokens in {data['seconds']:.2f} s "
                f"({data['tokens'] / max(data['seconds'], 1e-9):.1f} tok/s), "
                f"{1e3 * total / tokens:.2f} CPU ms/token, "
                f"{total / max(data['seconds'], 1e-9):.2f} cores busy"
            ),
            "",
            "| process | thread | CPU ms/token | cores |",
            "|---|---|---|---|",
        ]
        by_proc: collections.Counter = collections.Counter()
        for t in data["threads"]:
            by_proc[t["proc"]] += t["cpu_s"]
        threads = sorted(data["threads"], key=lambda t: -t["cpu_s"])
        for t in threads[:top]:
            lines.append(
                f"| {t['proc']} ({t['pid']}) | {t['comm']} ({t['tid']}) | "
                f"{1e3 * t['cpu_s'] / tokens:.2f} | "
                f"{t['cpu_s'] / max(data['seconds'], 1e-9):.2f} |"
            )
        lines += ["", "| process | CPU ms/token |", "|---|---|"]
        for proc, cpu in by_proc.most_common():
            lines.append(f"| {proc} | {1e3 * cpu / tokens:.2f} |")
        lines.append("")
    lines.append(
        "A thread that is busy while the GPU is the bottleneck is usually "
        "spin-waiting (shm message queue sched_yield loop, CUDA spin-sync), "
        "not working; `perf top -t <tid>` tells the two apart."
    )
    return lines


# ---------------------------------------------------------------------------
# Host CPU sampling (Linux /proc)
# ---------------------------------------------------------------------------


_CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def process_tree(root: int) -> list[int]:
    """`root` and all its descendants, from the ppid field of /proc/*/stat."""
    parent: dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            raw = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        parent[int(entry)] = int(raw[raw.rindex(")") + 2 :].split()[1])
    children: dict[int, list[int]] = collections.defaultdict(list)
    for pid, ppid in parent.items():
        children[ppid].append(pid)
    seen, todo = [], [root]
    while todo:
        p = todo.pop()
        if p not in seen:
            seen.append(p)
            todo += children.get(p, [])
    return seen


def _stat_cpu(path: str) -> tuple[str, float] | None:
    try:
        raw = Path(path).read_text()
    except OSError:
        return None
    comm = raw[raw.index("(") + 1 : raw.rindex(")")]
    fields = raw[raw.rindex(")") + 2 :].split()
    return comm, (int(fields[11]) + int(fields[12])) / _CLK


def snapshot_cpu(root: int) -> dict[tuple[int, int], dict]:
    snap = {}
    for pid in process_tree(root):
        proc = _stat_cpu(f"/proc/{pid}/stat")
        if proc is None:
            continue
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            st = _stat_cpu(f"/proc/{pid}/task/{tid}/stat")
            if st is not None:
                snap[(pid, int(tid))] = {
                    "proc": proc[0],
                    "comm": st[0],
                    "cpu_s": st[1],
                }
    return snap


def cpu_delta(before: dict, after: dict) -> list[dict]:
    out = []
    for key, a in after.items():
        b = before.get(key, {"cpu_s": 0.0})
        d = a["cpu_s"] - b["cpu_s"]
        if d > 0:
            out.append(
                {
                    "pid": key[0],
                    "tid": key[1],
                    "proc": a["proc"],
                    "comm": a["comm"],
                    "cpu_s": d,
                }
            )
    return out


# ---------------------------------------------------------------------------
# Driver: runs inside nsys (or alone), drives decode at 1..N streams
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "Write a long, detailed story about a lighthouse keeper who finds a "
    "mysterious map washed ashore. Describe the island, the weather, the "
    "people of the nearby village, and every step of the journey that "
    "follows. Keep going for as long as you can."
)


def drive(args: argparse.Namespace, engine_argv: list[str]) -> None:
    from vllm import SamplingParams
    from vllm.config.profiler import ProfilerConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.llm import LLM
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    eargs = parser.parse_args(engine_argv)
    engine_args = EngineArgs.from_cli_args(eargs)
    if args.profiler == "cuda":
        engine_args.profiler_config = ProfilerConfig(profiler="cuda")
    elif args.profiler == "torch":
        engine_args.profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=str((Path(args.out) / args.tag).resolve()),
            torch_profiler_with_stack=False,
            ignore_frontend=True,
        )
    if args.eager:
        engine_args.enforce_eager = True
    llm = LLM.from_engine_args(engine_args)
    engine = llm.llm_engine
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else DEFAULT_PROMPT
    params = SamplingParams(
        max_tokens=args.warmup_tokens + args.decode_tokens * 4 + 64,
        ignore_eos=True,
        temperature=args.temperature,
    )
    streams = [int(s) for s in args.streams.split(",") if s]
    host: dict[str, dict] = {}
    profiling = False
    counter = 0

    def run_until(ids: list[str], target: int, have: dict[str, int]) -> None:
        while min(have[i] for i in ids) < target:
            for out in engine.step():
                if out.request_id in have:
                    have[out.request_id] = len(out.outputs[0].token_ids)

    for n in streams:
        ids = []
        have: dict[str, int] = {}
        for _ in range(n):
            rid = f"prof-{counter}"
            counter += 1
            engine.add_request(rid, prompt, params)
            ids.append(rid)
            have[rid] = 0
        run_until(ids, args.warmup_tokens, have)
        if args.profiler != "none" and not profiling:
            llm.start_profile()
            profiling = True
        start_tokens = sum(have.values())
        before = snapshot_cpu(os.getpid()) if args.host_cpu else None
        t0 = time.perf_counter()
        run_until(ids, args.warmup_tokens + args.decode_tokens, have)
        seconds = time.perf_counter() - t0
        tokens = sum(have.values()) - start_tokens
        if before is not None:
            after = snapshot_cpu(os.getpid())
            host[f"{n} stream{'s' if n != 1 else ''}"] = {
                "tokens": tokens,
                "seconds": seconds,
                "threads": cpu_delta(before, after),
            }
        print(
            f"[profile_decode] {n} stream(s): {tokens} tokens in "
            f"{seconds:.2f} s = {tokens / seconds:.1f} tok/s",
            flush=True,
        )
        engine.abort_request(ids)
        while engine.has_unfinished_requests():
            engine.step()
    rng = __import__("random").Random(0)
    prefill = [int(x) for x in args.prefill_tokens.split(",") if x]
    if prefill and args.profiler != "none" and not profiling:
        llm.start_profile()
        profiling = True
    for n in prefill:
        rates = []
        for rep in range(args.prefill_reps):
            # Fresh random ids per request so prefix caching cannot help.
            ids = [rng.randrange(1000, 100000) for _ in range(n)]
            rid = f"prefill-{n}-{rep}"
            engine.add_request(
                rid, {"prompt_token_ids": ids}, SamplingParams(max_tokens=1)
            )
            t0 = time.perf_counter()
            while engine.has_unfinished_requests():
                engine.step()
            rates.append(n / (time.perf_counter() - t0))
        print(
            f"[profile_decode] prefill {n} tokens: {statistics.median(rates):.0f} "
            f"tok/s median of {len(rates)} (max {max(rates):.0f})",
            flush=True,
        )
    if profiling:
        llm.stop_profile()
    if args.host_cpu:
        Path(args.out, "host_cpu.json").write_text(json.dumps(host, indent=1))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _drive_cmd(
    args: argparse.Namespace,
    tag: str,
    eager: bool,
    profiler: str,
    engine_argv: list[str],
) -> list[str]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "_drive",
        "--out",
        args.out,
        "--tag",
        tag,
        "--profiler",
        profiler,
        "--streams",
        args.streams,
        "--decode-tokens",
        str(args.decode_tokens),
        "--warmup-tokens",
        str(args.warmup_tokens),
        "--temperature",
        str(args.temperature),
        "--prefill-tokens",
        args.prefill_tokens,
        "--prefill-reps",
        str(args.prefill_reps),
    ]
    if args.prompt_file:
        cmd += ["--prompt-file", args.prompt_file]
    if eager:
        cmd.append("--eager")
    if args.host_cpu and not eager:
        cmd.append("--host-cpu")
    return cmd + ["--", *engine_argv]


def _nsys_cmd(args: argparse.Namespace, tag: str) -> list[str]:
    return [
        args.nsys,
        "profile",
        "-t",
        "cuda,nvtx",
        "-s",
        "none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=node",
        "--trace-fork-before-exec=true",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "-f",
        "true",
        "-o",
        str(Path(args.out) / tag),
        *shlex.split(args.nsys_extra),
    ]


def cmd_run(args: argparse.Namespace, engine_argv: list[str]) -> None:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, VLLM_LAB_NVTX_PHASES="1")
    profiler = args.profiler
    if profiler == "nsys" and not shutil.which(args.nsys):
        print(f"[profile_decode] {args.nsys} not found; using the torch profiler")
        profiler = "torch"
    runs = [("decode", False)]
    if args.label_modules:
        runs.append(("decode_eager", True))
    for tag, eager in runs:
        run_env = dict(env)
        if eager:
            run_env["VLLM_LAB_NVTX_MODULES"] = "1"
        if profiler == "nsys":
            cmd = _nsys_cmd(args, tag) + _drive_cmd(
                args, tag, eager, "cuda", engine_argv
            )
        else:
            cmd = _drive_cmd(args, tag, eager, profiler, engine_argv)
        print("[profile_decode] $", shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=run_env)
    if profiler == "none":
        host = Path(args.out, "host_cpu.json")
        if host.exists():
            print("\n".join(render_host_cpu(json.loads(host.read_text()))))
        return
    out = Path(args.out)
    main_path = out / "decode.nsys-rep" if profiler == "nsys" else out / "decode"
    label_path = None
    if args.label_modules:
        label_path = (
            out / "decode_eager.nsys-rep"
            if profiler == "nsys"
            else out / "decode_eager"
        )
    analyze_paths(
        main_path,
        label_path,
        out / "host_cpu.json",
        args.families,
        out / "profile.md",
        args.nsys,
        args.gap_us,
    )


def analyze_paths(
    path: Path,
    labels: Path | None,
    host_cpu: Path | None,
    families: str | None,
    md_out: Path | None,
    nsys: str = "nsys",
    gap_us: float = 5.0,
) -> str:
    classifier = Classifier.with_extra(families)
    trace = load_trace(path, nsys)
    table = None
    if labels is not None and Path(labels).exists():
        table = label_table(load_trace(labels, nsys), classifier)
    groups = aggregate(trace, classifier, table, gap_us)
    host = None
    if host_cpu is not None and Path(host_cpu).exists():
        host = json.loads(Path(host_cpu).read_text())
    md = render(trace, groups, host, labels_used=bool(table))
    if md_out is not None:
        Path(md_out).write_text(md)
    print(md)
    return md


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    engine_argv: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, engine_argv = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_run(sp):
        sp.add_argument("--out", required=True)
        sp.add_argument("--streams", default="1,2")
        sp.add_argument(
            "--decode-tokens",
            type=int,
            default=256,
            help="tokens per request measured in each stream phase",
        )
        sp.add_argument("--warmup-tokens", type=int, default=64)
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--prompt-file")
        sp.add_argument(
            "--prefill-tokens",
            default="",
            help="after decode, time and profile single prompts of these "
            "lengths (e.g. 8192,32768); their steps are reported as Prefill",
        )
        sp.add_argument("--prefill-reps", type=int, default=3)

    r = sub.add_parser("run", help="profile decode (engine args after --)")
    common_run(r)
    r.add_argument("--profiler", choices=["nsys", "torch", "none"], default="nsys")
    r.add_argument(
        "--label-modules",
        action="store_true",
        help="also run eager with module NVTX ranges and carry the "
        "labels over (splits routed MoE vs shared expert, etc.)",
    )
    r.add_argument(
        "--host-cpu",
        action="store_true",
        help="per-thread CPU time of the engine processes",
    )
    r.add_argument("--nsys", default="nsys")
    r.add_argument("--nsys-extra", default="")
    r.add_argument("--families")
    r.add_argument("--gap-us", type=float, default=5.0)

    d = sub.add_parser("_drive")
    common_run(d)
    d.add_argument("--tag", default="decode")
    d.add_argument("--profiler", choices=["cuda", "torch", "none"], default="cuda")
    d.add_argument("--eager", action="store_true")
    d.add_argument("--host-cpu", action="store_true")

    a = sub.add_parser("analyze", help="summarize an existing trace")
    a.add_argument("trace", help=".sqlite, .nsys-rep, torch .json[.gz] or a dir")
    a.add_argument("--labels", help="eager, module-labeled trace of the same model")
    a.add_argument("--host-cpu", help="host_cpu.json from run --host-cpu")
    a.add_argument("--families", help="JSON with extra name/module rules")
    a.add_argument("--md", help="also write the markdown here")
    a.add_argument("--nsys", default="nsys")
    a.add_argument("--gap-us", type=float, default=5.0)

    args = p.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args, engine_argv)
    elif args.cmd == "_drive":
        drive(args, engine_argv)
    else:
        analyze_paths(
            Path(args.trace),
            Path(args.labels) if args.labels else None,
            Path(args.host_cpu) if args.host_cpu else None,
            args.families,
            Path(args.md) if args.md else None,
            args.nsys,
            args.gap_us,
        )


if __name__ == "__main__":
    main()
