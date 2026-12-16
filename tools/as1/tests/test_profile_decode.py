# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tools/as1/profile_decode.py on synthetic nsys sqlite and torch traces.

No GPU, no vLLM import: the traces are built here with the nsys export schema
(StringIds, CUPTI_ACTIVITY_KIND_KERNEL / _RUNTIME / _MEMCPY, NVTX_EVENTS) and
the torch profiler chrome-trace layout, from one list of synthetic events.
"""

import gzip
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "profile_decode", Path(__file__).resolve().parents[1] / "profile_decode.py"
)
pd = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pd
_SPEC.loader.exec_module(pd)

US = 1000  # ns
STEP_US = 1000
PIDS = (4101, 4102)  # two TP ranks


def _step_events(pid, step_start, gen_reqs, modules=False, graph=True):
    """One decode step: forward (graph or eager), sample, draft.

    Returns (ranges, apis, kernels) with times in us relative to step_start.
    Forward kernels: humming (routed), humming (shared), a PLE kernel launched
    eagerly after a 30 us host gap, the all-reduce; sample: argmax; draft: one
    graph launch with two kernels.
    """
    ranges, apis, kernels = [], [], []
    t = step_start
    ranges.append(
        (t, t + 400, f"execute_context_0(0)_generation_{gen_reqs}({3 * gen_reqs})")
    )
    ranges.append((t + 10, t + 300, "lab:forward"))
    fwd = [
        (
            "void humming<MmaA, LayerConfig, TuningConfig>(int*, int*)",
            100,
            "model.layers.*.mlp.experts|FusedMoE",
        ),
        (
            "void humming<MmaA, LayerConfig, TuningConfig>(int*, int*)",
            40,
            "model.layers.*.mlp.shared_expert|Qwen2MLP",
        ),
        ("_lookup_q8_0_ple_kernel", 20, "model.layers.*.ple|Qwen4ExpPLELayer"),
        (
            "void cross_device_reduce_1stage<__nv_bfloat16, 2>(...)",
            30,
            "model.layers.*.mlp.experts|FusedMoE",
        ),
    ]
    gpu = t + 20
    corr0 = (t // STEP_US) * 100 + pid % 10 * 10000
    if graph:
        # The first two kernels and the all-reduce replay from graph 1; the
        # PLE lookup is an eager break between two graph pieces.
        apis.append((t + 12, t + 15, "cudaGraphLaunch_v10000", corr0 + 1))
        apis.append((t + 50, t + 52, "cuLaunchKernel", corr0 + 2))
        apis.append((t + 60, t + 62, "cudaGraphLaunch_v10000", corr0 + 3))
        corrs = [corr0 + 1, corr0 + 1, corr0 + 2, corr0 + 3]
        graphs = [True, True, False, True]
    else:
        corrs, graphs = [], []
        for i in range(4):
            apis.append(
                (t + 12 + 10 * i, t + 14 + 10 * i, "cuLaunchKernel", corr0 + 1 + i)
            )
            corrs.append(corr0 + 1 + i)
            graphs.append(False)
    for i, ((name, dur, mod), corr, g) in enumerate(zip(fwd, corrs, graphs)):
        if i == 2:
            gpu += 30  # host gap before the eager PLE kernel
        kernels.append((gpu, gpu + dur, name, corr, g))
        if modules:
            api_t = next(a[0] for a in apis if a[3] == corr)
            ranges.append((api_t - 1, api_t + 5, "lab:mod:" + mod))
            ranges.append((api_t - 2, api_t + 6, "lab:mod:model|Qwen4ExpModel"))
        gpu += dur
    ranges.append((t + 310, t + 330, "lab:sample"))
    apis.append((t + 312, t + 314, "cuLaunchKernel", corr0 + 5))
    kernels.append((gpu, gpu + 10, "argmax_kernel", corr0 + 5, False))
    gpu += 10
    ranges.append((t + 340, t + 380, "lab:draft"))
    apis.append((t + 342, t + 345, "cudaGraphLaunch_v10000", corr0 + 6))
    kernels.append((gpu, gpu + 50, "void humming<X>(int*)", corr0 + 6, True))
    kernels.append((gpu + 50, gpu + 60, "rms_norm_kernel", corr0 + 6, True))
    return ranges, apis, kernels


def _events(modules=False, graph=True):
    """Two ranks: 4 decode steps at 1 stream, a prefill, 4 at 2 streams, tail."""
    out = []
    for rank, pid in enumerate(PIDS):
        tid = pid  # main thread
        t = 0
        plan = [1] * 4 + ["prefill"] + [2] * 4 + ["tail"]
        for kind in plan:
            if kind == "prefill":
                ranges = [(t, t + 400, "execute_context_1(512)_generation_1(3)")]
                out.append((rank, pid, tid, ranges, [], []))
            elif kind == "tail":
                ranges = [(t, t + 100, "execute_context_0(0)_generation_2(6)")]
                out.append((rank, pid, tid, ranges, [], []))
            else:
                r, a, k = _step_events(pid, t, kind, modules, graph)
                out.append((rank, pid, tid, r, a, k))
            t += STEP_US
    return out


def _write_sqlite(path: Path, events) -> Path:
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT,
            contextId INT, streamId INT, correlationId INT, globalPid INT,
            demangledName INT, shortName INT, graphNodeId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT,
            eventClass INT, globalTid INT, correlationId INT, nameId INT,
            returnValue INT, callchainId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, deviceId INT,
            streamId INT, correlationId INT, globalPid INT, bytes INT,
            copyKind INT, graphNodeId INT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, rangeId INT,
            category INT, color INT, text TEXT, globalTid INT, endGlobalTid INT,
            textId INT, domainId INT);
        """
    )
    strings: dict[str, int] = {}

    def sid(s):
        if s not in strings:
            strings[s] = len(strings) + 1
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (strings[s], s))
        return strings[s]

    node = 1
    for rank, pid, tid, ranges, apis, kernels in events:
        gtid = (pid << 24) | tid
        gpid = pid << 24
        for i, (s, e, text) in enumerate(ranges):
            # Mix inline text and registered strings, as nsys does.
            if i % 2:
                db.execute(
                    "INSERT INTO NVTX_EVENTS (start, end, eventType, text, "
                    "globalTid, textId) VALUES (?, ?, 59, NULL, ?, ?)",
                    (s * US, e * US, gtid, sid(text)),
                )
            else:
                db.execute(
                    "INSERT INTO NVTX_EVENTS (start, end, eventType, text, "
                    "globalTid) VALUES (?, ?, 59, ?, ?)",
                    (s * US, e * US, text, gtid),
                )
        for s, e, name, corr in apis:
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, "
                "correlationId, nameId) VALUES (?, ?, ?, ?, ?)",
                (s * US, e * US, gtid, corr, sid(name)),
            )
        for s, e, name, corr, graph in kernels:
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, "
                "streamId, correlationId, globalPid, demangledName, shortName, "
                "graphNodeId) VALUES (?, ?, ?, 7, ?, ?, ?, ?, ?)",
                (
                    s * US,
                    e * US,
                    rank,
                    corr,
                    gpid,
                    sid(name),
                    sid(name[:10]),
                    node if graph else None,
                ),
            )
            node += 1
    db.commit()
    db.close()
    return path


def _write_torch(dirpath: Path, events) -> Path:
    dirpath.mkdir()
    per_rank: dict[int, list] = {}
    for rank, pid, tid, ranges, apis, kernels in events:
        evs = per_rank.setdefault(rank, [])
        for s, e, text in ranges:
            evs.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": text,
                    "pid": pid,
                    "tid": tid,
                    "ts": s,
                    "dur": e - s,
                }
            )
        for s, e, name, corr in apis:
            evs.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": name,
                    "pid": pid,
                    "tid": tid,
                    "ts": s,
                    "dur": e - s,
                    "args": {"correlation": corr},
                }
            )
        for s, e, name, corr, graph in kernels:
            args = {"correlation": corr, "device": rank, "stream": 7}
            if graph:
                args["graph node id"] = 1
            evs.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": name,
                    "pid": rank,
                    "tid": 7,
                    "ts": s,
                    "dur": e - s,
                    "args": args,
                }
            )
    for rank, evs in per_rank.items():
        with gzip.open(dirpath / f"rank{rank}.pt.trace.json.gz", "wt") as f:
            json.dump({"traceEvents": evs}, f)
    return dirpath


def _groups(trace, labels=None):
    return pd.aggregate(trace, pd.Classifier(), labels)


def _per_step_ms(g, fam):
    return g.fam_time[fam] / g.steps / 1e6


@pytest.mark.parametrize("fmt", ["sqlite", "torch"])
def test_families_launches_and_breaks(tmp_path, fmt):
    events = _events()
    if fmt == "sqlite":
        trace = pd.load_trace(_write_sqlite(tmp_path / "decode.sqlite", events))
    else:
        trace = pd.load_trace(_write_torch(tmp_path / "trace", events))
    assert trace.graph_nodes_visible
    groups = _groups(trace)
    assert sorted(groups) == [1, 2]
    g = groups[1]
    # 4 steps per rank, minus none (the prefill bounds the 4th): 2 ranks.
    assert g.steps == 8 and len(g.ranks) == 2
    assert _per_step_ms(g, "moe_gemm (humming)") == pytest.approx(0.140)
    assert _per_step_ms(g, "all_reduce") == pytest.approx(0.030)
    assert _per_step_ms(g, "ple") == pytest.approx(0.020)
    assert _per_step_ms(g, "sampling") == pytest.approx(0.010)
    # Everything the drafter launched is one family, all-reduce aside.
    assert _per_step_ms(g, "mtp_draft") == pytest.approx(0.060)
    assert g.kernels / g.steps == 7
    assert g.graph_kernels / g.steps == 5 and g.eager_kernels / g.steps == 2
    assert g.graph_launches / g.steps == 3 and g.fwd_graph_launches / g.steps == 2
    assert dict(g.fwd_eager) == {"_lookup_q8_0_ple_kernel": 8}
    # The 30 us host gap ends at the PLE kernel.
    ((key, idle),) = g.gaps_by_next.most_common(1)
    assert key == "ple: _lookup_q8_0_ple_kernel" and idle / g.steps == 30 * US
    assert g.phase_host["forward"] / g.steps == 290 * US
    # Busy: forward 190 + sample 10 + draft 60; GPU step period = 1000 us.
    assert statistics_median(g.busy) == 260 * US
    md = pd.render(trace, groups)
    assert "| moe_gemm (humming) | 0.140 |" in md
    assert "### 2 streams" in md


def statistics_median(xs):
    import statistics

    return statistics.median(xs)


def test_two_stream_group_and_prefill_excluded(tmp_path):
    trace = pd.load_trace(_write_sqlite(tmp_path / "d.sqlite", _events()))
    steps = pd.build_steps(trace)
    for proc in PIDS:
        kinds = [(s.ctx_reqs, s.gen_reqs) for s in steps[proc]]
        assert kinds == [(0, 1)] * 4 + [(1, 1)] + [(0, 2)] * 4
    g = _groups(trace)[2]
    assert g.steps == 8 and g.gen_tokens / g.steps == 6


def test_module_labels_carry_over_to_graph_run(tmp_path):
    graph = pd.load_trace(_write_sqlite(tmp_path / "g.sqlite", _events()))
    eager = pd.load_trace(
        _write_sqlite(tmp_path / "e.sqlite", _events(modules=True, graph=False))
    )
    labels = pd.label_table(eager, pd.Classifier())
    humming = "void humming<MmaA, LayerConfig, TuningConfig>(int*, int*)"
    assert labels[1][humming] == ["moe_gemm (routed)", "shared_expert"]
    # The all-reduce keeps its name family inside the MoE module.
    assert labels[1]["void cross_device_reduce_1stage<__nv_bfloat16, 2>(...)"] == [
        "all_reduce"
    ]
    g = _groups(graph, labels)[1]
    assert _per_step_ms(g, "moe_gemm (routed)") == pytest.approx(0.100)
    assert _per_step_ms(g, "shared_expert") == pytest.approx(0.040)
    assert "moe_gemm (humming)" not in g.fam_time
    assert _per_step_ms(g, "mtp_draft") == pytest.approx(0.060)
    md = pd.render(graph, _groups(graph, labels), labels_used=True)
    assert "| shared_expert | 0.040 |" in md


def test_eager_run_labels_directly(tmp_path):
    eager = pd.load_trace(
        _write_sqlite(tmp_path / "e.sqlite", _events(modules=True, graph=False))
    )
    g = _groups(eager)[1]
    assert _per_step_ms(g, "shared_expert") == pytest.approx(0.040)
    assert _per_step_ms(g, "ple") == pytest.approx(0.020)
    assert g.eager_kernels / g.steps == 5  # the draft still replays a graph


def test_missing_markers_degrade(tmp_path):
    """No step ranges: a clear message instead of a crash."""
    events = [(r, p, t, [], a, k) for r, p, t, _rs, a, k in _events()]
    trace = pd.load_trace(_write_sqlite(tmp_path / "n.sqlite", events))
    md = pd.render(trace, _groups(trace))
    assert "No decode steps found" in md


def test_short_names_and_rules():
    c = pd.Classifier()
    assert pd._short_name("void humming<A, B<C>>(int*, float)") == "humming<>"
    assert (
        c.by_name(
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
        )
        == "all_reduce"
    )
    assert c.by_name("_qsa_mqa_paged_uniform_kernel") == "qsa_indexer"
    assert c.by_name("score_iq4_int8_v2") == "qsa_attention"
    assert c.by_name("chunk_gated_delta_rule_fwd_kernel_h_blockdim64") == "gdn"
    assert c.by_name("fused_recurrent_gated_delta_rule_fwd_kernel") == "gdn"
    assert c.by_name("_hc_combine_norm_kernel") == "hyperconnection"
    assert c.by_name("triton_red_fused_add_mean_mul_pow_rsqrt_0") == "norm"
    assert c.by_name("[memcpy kind=1]") == "memcpy/memset"
    assert c.by_name("some_unknown_kernel") == "other"


def test_extra_family_file(tmp_path):
    extra = tmp_path / "fam.json"
    extra.write_text(json.dumps({"name_rules": [["my_family", "unknown_kernel"]]}))
    assert (
        pd.Classifier.with_extra(str(extra)).by_name("some_unknown_kernel")
        == "my_family"
    )


def test_host_cpu_render():
    host = {
        "1 stream": {
            "tokens": 100,
            "seconds": 1.0,
            "threads": [
                {
                    "pid": 1,
                    "tid": 1,
                    "proc": "VLLM::Worker_TP0",
                    "comm": "python",
                    "cpu_s": 0.5,
                },
                {
                    "pid": 2,
                    "tid": 9,
                    "proc": "VLLM::EngineCore",
                    "comm": "python",
                    "cpu_s": 0.25,
                },
            ],
        }
    }
    md = "\n".join(pd.render_host_cpu(host))
    assert "7.50 CPU ms/token" in md and "0.75 cores busy" in md
    assert "| VLLM::Worker_TP0 | 5.00 |" in md


def test_host_cpu_snapshot_of_this_process():
    import os

    snap = pd.snapshot_cpu(os.getpid())
    assert any(pid == os.getpid() for pid, _ in snap)
    assert pd.cpu_delta(snap, snap) == []


def test_pure_prefill_steps_group_by_tokens(tmp_path):
    events = []
    for rank, pid in enumerate(PIDS):
        for i in range(3):
            r, a, k = _step_events(pid, i * STEP_US, 1)
            r[0] = (r[0][0], r[0][1], "execute_context_1(512)_generation_0(0)")
            events.append((rank, pid, pid, r, a, k))
        t = 3 * STEP_US
        tail = [(t, t + 100, "execute_context_0(0)_generation_1(3)")]
        events.append((rank, pid, pid, tail, [], []))
    trace = pd.load_trace(_write_sqlite(tmp_path / "p.sqlite", events))
    groups = _groups(trace)
    assert list(groups) == [-512]
    assert groups[-512].steps == 6 and groups[-512].gen_tokens == 6 * 512
    assert "Prefill, 512 tokens/step" in pd.render(trace, groups)
