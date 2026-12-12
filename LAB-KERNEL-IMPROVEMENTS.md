# Lab kernel improvements (branch `claude/kernel-improvements-7jex47`)

Branched from `alexct/qwen4-alexct-integer` at `2bad5501e2`. One commit per
review finding (see `kernel-review.md`). Everything new is off by default,
except the indexed GDN short prefill on SM86, which is a port of what
`alexct/qwen4-sm86` already runs.

Written without a GPU. "Simulated" means the Triton CPU interpreter;
"compiled" means an offline sm_86 build (ptxas registers and spills).
Nothing here has been timed on a 3090.

## Run this first

```bash
pytest -q tests/kernels/fla/test_lab_gdn_indexed_prefill.py \
  tests/models/qwen4_exp/test_qsa_iq4_nl.py \
  tests/quantization/test_per_token_kv_cache.py -k "int4 or iq4 or gdn"
```

## Commits

| # | Commit | Finding | Flag (default) | Verify / bench | Status |
|---|--------|---------|----------------|----------------|--------|
| 1 | `366de7909a` SM86 indexed-MoE schedule table | patch 0001 | `VLLM_ALEXCT_SM86_MOE_TABLE` (off) | `python benchmarks/kernels/bench_alexct_moe_sm86.py`; `pytest tests/quantization/test_alexct_sm86_moe_table.py` | table lookup tested on CPU; untested on GPU |
| 2 | `46bd81b375` PLE Q8_0 rows decoded on GPU via UVA | patch 0002, finding 2 | `VLLM_QWEN4_PLE_Q8_UVA=1` with `VLLM_QWEN4_PLE_Q8_SIDECAR` (off) | `pytest tests/models/qwen4_exp/test_ple_q8_uva.py`; decode tok/s A/B | compiled (22 regs); untested on GPU |
| 3 | `5da5c1b751` indexed GDN short prefill | finding 1 | `VLLM_GDN_INDEXED_PREFILL` = auto (on for SM86), 1, 0; alias `LAB_SM86_GDN_INDEXED_PREFILL`; `VLLM_GDN_INDEXED_PREFILL_MAX_TOKENS` (64) | `pytest tests/kernels/fla/test_lab_gdn_indexed_prefill.py`; TTFT A/B with the flag 0/1 | simulated (bit-identical to gather path), compiled 105-178 regs, 0 spills |
| 4 | `cb05c7e271` GDN final state straight into the cache | finding 17 | `VLLM_GDN_INDEXED_FINAL_STATE=1` (off) | same test; `vllm bench latency` with the flag 0/1 | simulated, compiled 105-251 regs, 0 spills |
| 5 | `1d63b481e9` GDN Triton prefill output in place | finding 6 | `VLLM_GDN_PREFILL_INPLACE_OUT=1` (off) | `pytest tests/kernels/mamba/test_gdn_forward_core_split.py` with the flag; nsys copy count | lint only; untested |
| 6 | `33d43f7076` FLA fwd_h config pin / extended tune | finding 7 | `VLLM_FLA_FWD_H_CONFIG=BV,warps,stages`; `VLLM_FLA_FWD_H_TUNE=extended` (off) | `python benchmarks/kernels/bench_lab_fla_fwd_h.py --tokens 4096 --heads 16 --key-heads 8 --head-dim 128` | simulated (BV 16/32/64 identical), compiled BV16/4 warps 105 regs |
| 7 | `b6b92835cc` shared IQ4_NL KV codec, v2 and planar QSA tile | findings 3, 23 | `VLLM_IQ4_NL_KV_V2=1` (or `k`/`v`), `VLLM_IQ4_NL_KV_PLANAR=1` (cache format change), `VLLM_IQ4_NL_KV_FUSED_STORE=1`, `VLLM_QSA_IQ4_NL_DECODE_SPLITS=8\|16\|32` (all off / 32) | `pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py` once per flag set; TTFT at 32k/262k with `--kv-cache-dtype qsa_iq4_nl` | PTX pair decoder emulated for all bytes; simulated (v2 K scores bit-identical, planar == v2); compiled: decode tile 255 → 128 regs, 250 → 46 global loads |
| 8 | `f9350990fa` INT4 per-token-head KV attention dot modes | finding 5 | `VLLM_INT4_KV_ATTN_DOT=tf32\|half\|int8` (tf32) | `pytest tests/quantization/test_per_token_kv_cache.py -k int4` | simulated 2D and 3D: half = tf32 within 1 bf16 ulp, int8 rms 1.2e-3; compiled, no spills |
| 9 | `2a39235d3e` INT4 KV decode bench | finding 5 | none | `python benchmarks/kernels/bench_lab_int4_kv_attn.py --rows 1 4 --length 32768 131072 --q-heads 16 --kv-heads 2 --head-dim 256` | smoke-run in the interpreter |
| 10 | `7b8b9d7657` integer GEMM benches rotate weights, add M=2..8 | finding 12 | `--rotate-mb` (48; 0 = old) | `python benchmarks/kernels/bench_alexct_sm86.py --output sm86.jsonl` | lint only |

## Model-specific parts

All shared kernels key on shapes, dtypes and quant format, not model names:
GDN changes live in `QwenGatedDeltaNetAttention` and the FLA ops (any GDN
model), the IQ4_NL codec in `vllm/v1/attention/ops/iq4_nl_kv.py`, the INT4
dots in `int4_per_token_head.py`. Inherently Qwen4-only: the PLE sidecar
(commit 2, Qwen4's n-gram embedding) and the QSA sparse-attention wiring and
`VLLM_QSA_IQ4_NL_DECODE_SPLITS` (commit 7), because QSA itself is a Qwen4
op. The planar IQ4_NL layout is a cache format: don't mix it with KV
offloaded or saved by a process using the GGML layout.

## Ideas taken from the llama.cpp fork

- INT4 `int8` dot mode quantizes Q per 32 dims with its own scale, as the
  DP4A attention routes do (`auto/fa-k8t-prepass-0073`, `auto/dp4a-gqa6-0067`).
  The same fork also runs P·V in INT8 with P quantized per tile
  (patch 0050); not ported, worth a try only if the `int8` mode shows a win.
- For the INT8 all-reduce (not on this branch, see below):
  `auto/p2p-int8-allreduce-0077` pushes 32-element int8 groups with an fp16
  scale in 16-byte peer stores (P2P write, not read), and
  `auto/allreduce-int8-dense-0077b` found cube-root companding the closest
  int8 mode to exact FP32 on KLD.

## Skipped findings

| Finding | Why |
|---------|-----|
| 4, 16 INT8 all-reduce overlap, group 32, small items | The INT8 all-reduce lives on `qwen4-sm86` / `auto/ar-int8-v2-as1`, not on the integer branch; porting the feature first is out of scope. Use the llama.cpp ideas above there |
| 8, 9, 11 INT8 KV prefill config, MTP split-K, INT8 QK A/B | The SM86 integer-KV kernels (`59784d0e9`, `226cf1315`, `4d32a0005`) are on `qwen4-sm86` only |
| 10 skinny split-K fusion | `27664188a` is on `qwen4-sm86` only |
| 13 AVX2 LSQ quantizer | The quantizer source is on `qwen4-sm86` only; the optimized rewrite is in `review/code/qwen4_lsq_avx2_opt.cpp` |
| 14 target sampling from top-k | Idea only, high effort; measure the logits gather first |
| 15 FR-Spec draft vocab | `49c378ac4` is on `qwen4-sm86` only |
| 18 fused ≤64-token GDN kernel | Too large to write blind; commits 3-5 remove most of the launches first |
| 19 fp8 group scales for W4/W5 | Needs a KLD run before any code |
| 20, 21 IQ4_NL load-time nibble repack | CUDA change in Humming for 0-2%; needs a GPU to validate |
| 22 LM-head small-M override | `02236835c` is on `auto/lmhead-int-heads` only |
| 24 shm_broadcast spin | Reviewed as sound; on `alexct/as1-shm-wait`; only an ITL A/B is needed |
| 25 `sm86_int8_overlap.cu` warp placement | Source is on `qwen4-sm86` only |
| 26 FlashInfer last-page-length test | `ba2956929` is on `alexct-sm86-integer` only |
