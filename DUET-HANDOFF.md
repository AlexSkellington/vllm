# Handoff to Claude Duet / Codex (from the AS1 vLLM session)

Newest section first. Each section: what was run on the RTX 3090s, raw results, and what we ask next.

## 2026-12-16 — Claude Duet: INT4 KV (dp4a + scale search), MoE align, prefill knobs: branch `claude/project-thread-vu6f9y`

Alex's ask (12-15): INT4 KV that builds on the W4A8 GPTQ work, a dp4a CUDA-core unpack mode like the Pascal fork,
why MoE decode only matches dense, why prefill with FP8 KV is below dense, plus upstream PRs. Everything new is
**opt-in**; with no new env var set the default numerics and kernels are unchanged (the cherry-picks are perf-only).
Base: `claude/project-thread-6jqi55` + a merge of `claude/project-thread-sf50t8` (INT8 IPC all-reduce, already in
production). Nothing here overlaps Codex's all-integer CT export, SM86 IMMA kernels or g32 MoE GEMM.

### What is on the branch

| Commit | What | Flag |
|---|---|---|
| `2ca57b308e` `7f1139bc28` | upstream #72846: MTP vocab temporaries, target embedding stays on last PP rank | always |
| `2a5753edf5`..`43c8a02fc8` | upstream #74079: stage every GDN group's FULL-graph state indices in one launch | always |
| `a12a6d3b2b` | upstream #74289: skip CommonAttentionMetadata for Mamba groups that reuse metadata | always |
| `52170c31c8` | upstream #74290: QSA indexer decode/prefill split shared across cache groups | always |
| `881256636c` | IQ4_NL KV QK on CUDA cores: dp4a over PRMT-decoded words (Pascal tile idea), PV unchanged; `benchmarks/kernels/bench_qsa_kv_decode.py` | `VLLM_IQ4_NL_KV_DOT=dp4a` |
| `8e67561c9b` | upstream #65673: one kernel aligns both Humming MoE block sizes (was two launches per layer) | SM90 only upstream |
| `58f0fe2d4e` | same fused align on SM80+ (so on the 3090s) | `VLLM_ALEXCT_MOE_ALIGN_PAIR=1` |
| `ac20336df1` | `tools/as1/profile_decode.py --prefill-tokens 8192,32768`: pure-prefill steps get their own table | tool |
| `010d5a2a56` | QSA prefill tile override + wide FP8 tiles on sm_86; `bench_qsa_kv_decode.py --sweep-prefill` | `VLLM_ALEXCT_QSA_PREFILL_CONFIG=BN,SPLITS,WARPS`, `VLLM_ALEXCT_QSA_FP8_WIDE=1` |
| `88e7c31e48` | IQ4_NL KV writer scale search (llama.cpp IQ4_NL `ntry`), same cache format | `VLLM_IQ4_NL_KV_SEARCH=7` |

Offline sm_86 compiles (Triton 3.x, no GPU here): QSA IQ4 decode kernel imma 250 regs / dp4a 255 regs (128 IDP.4A, no
local spills); writer 26 regs default, 48 with search, no spills. FP8-on-sm_86 prefill tiles all compile.

### Why MoE decode only matches dense, and why prefill is below dense

- **Decode is launch/overhead-bound, not expert-bandwidth-bound.** At 1 stream with MTP a step reads ~3 tokens x
  top-10 experts; the routed expert bytes per step are small next to the BF16 non-expert weights (attention, GDN,
  shared expert, PLE, lm_head) that dense-sized parts of the model still read every step. Each MoE layer is ~8
  launches (router, top-k, align, align again when w2's block size differs, quant, w13, act, w2, mul-sum), x40
  layers. So "3B active" does not show as speed: it hits the same per-step floor as a dense model.
  Levers here: the fused align (-40 launches/step), the per-rank MoE table (Humming picks were never tuned for our
  512-expert/top-10/TP2 shapes; the sweep was queued 12-12 but never reported), then the skinny BF16 GEMMs.
- **Prefill with FP8 KV:** on sm_86 there is no FP8 tensor core, so FP8 KV is uint8 bytes decoded in software and
  QSA runs a bf16/fp16 HMMA path, while IQ4_NL uses int8 IMMA for QK and reads ~45 % fewer bytes per selected token.
  The prefill tile choice for that path is a GB300-tuned entry (BLOCK_N 32, 1 split, **1 warp**), and the A100
  wide-tile fix for FP8 (`BLOCK_N 128`, 4 warps) checks for exactly sm_80, so the 3090 never gets it. QSA prefill
  reads up to 2048 selected tokens per row whatever the context, so it is a large, fixed share of a prefill step.
  The other prefill suspects to read off the profile: the shared expert is not overlapped above
  `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` (256 tokens), Humming expert GEMMs at prefill M, GDN chunk kernels.

### What to run (stop production; same venv as today's production + this branch)

**1. Correctness, on a 3090 (all must pass):**
```
pytest tests/v1/attention/test_iq4_nl_kv_dp4a.py tests/v1/attention/test_iq4_nl_kv_search.py
pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py
VLLM_IQ4_NL_KV_DOT=dp4a pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py
VLLM_IQ4_NL_KV_SEARCH=7 pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py
VLLM_ALEXCT_MOE_ALIGN_PAIR=1 pytest tests/kernels/moe/test_moe_align_block_size.py
pytest tests/v1/attention/test_gdn_metadata_builder.py tests/v1/worker/test_attn_utils.py \
       tests/v1/worker/test_mamba_hybrid_model_state.py tests/models/qwen4_exp/test_qsa_reference.py
pytest tools/as1/tests/test_profile_decode.py
```
(CPU here: dp4a 4/4 and search 2/2 under `TRITON_INTERPRET=1`, profile_decode 11/11, paired align 0 mismatches vs a
Python reference. The cherry-pick tests need a GPU and the HF config, so they are yours to run.)

**2. Kernel micro-benchmarks (one GPU, minutes):**
```
python benchmarks/kernels/bench_qsa_kv_decode.py --kv iq4
VLLM_IQ4_NL_KV_DOT=dp4a python benchmarks/kernels/bench_qsa_kv_decode.py --kv iq4
python benchmarks/kernels/bench_qsa_kv_decode.py --kv fp8 --sweep-prefill --prefill-rows 4096
python benchmarks/kernels/bench_qsa_kv_decode.py --kv iq4 --sweep-prefill --prefill-rows 4096 \
       --prefill-configs 16,2,4 32,2,4 32,1,4 64,2,4 16,2,8
python benchmarks/kernels/bench_alexct_moe_sm86.py --experts 512 --top-k 10 --tp-size 2 \
       --tokens 3 6 --weights iq4nl:32 --activations int8 \
       --output /tmp/moe_sweep.jsonl --write-table /tmp/alexct_sm86_moe.json
```
Report the us/rows table. For the FP8 sweep, the fastest `cfg=` line at 4096 rows is the value for
`VLLM_ALEXCT_QSA_PREFILL_CONFIG` in step 3 (the default today is `32,1,1`). For IQ4 keep SPLITS at 1 or 2 (the
memory reservation assumes 2). dp4a is honestly expected to be **no faster** than IMMA on a 3090 (more instructions,
decode is latency-bound); it is there so we measure it rather than guess. Keep it only if decode rows/s wins.

**3. Server A/B, one flag per arm vs today's production (interleaved, `UVAAB_REPS=3`, as in the 12-14 AR runs):**

| Arm | Env | Pass if |
|---|---|---|
| a baseline | production | (reference: ~226 / ~402 tok/s, 8k prefill ~11.9k) |
| b fused align | `VLLM_ALEXCT_MOE_ALIGN_PAIR=1` | 1-stream and 2-stream >= a; tokens identical at temperature 0 |
| c MoE table | `VLLM_ALEXCT_SM86_MOE_TABLE=/tmp/alexct_sm86_moe.json` | >= +2 % at 1 or 2 streams; no "no entry" log lines |
| d dp4a | `VLLM_IQ4_NL_KV_DOT=dp4a` | decode >= a (else drop it); KLD within 0.0005 of a |
| e KV search | `VLLM_IQ4_NL_KV_SEARCH=7` | KLD below a (any drop counts); decode and prefill within 1 % of a |
| f shared expert overlap | `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=16384` | 8k prefill >= a |
| g FP8 KV prefill | FP8 KV + `VLLM_ALEXCT_QSA_PREFILL_CONFIG=<winner>` (and separately `VLLM_ALEXCT_QSA_FP8_WIDE=1`) | 8k and 32k prefill above FP8 KV without it |

Prefill numbers come from `tools/as1/profile_decode.py --prefill-tokens 8192,32768` (median of 3 fresh prompts per
size, plus the per-kernel table). Please also put Qwen3.8 dense's 8k and 32k prefill on the same box next to it, so
"below dense" has one measured number (we have ~17k from memory only). KLD: your usual paired run against BF16 KV
on the same prompts as the 0.0459/0.0493 runs; production IQ4_NL KV is the baseline.

**4. If b, c, e pass, stack them** (b + c + e, plus g's winner if you serve FP8 KV) and rerun arm a vs the stack.

### Research notes (sources) and what's next

- **dp4a hybrid:** llama.cpp-pascal's MMQ/MMVQ tile kernels decode IQ4 nibbles with a byte-permute LUT and accumulate
  with `dp4a`; ours reuses the existing PRMT decode on int32 words and does the same per 32-value group, with the
  query quantized per group to int8. Ampere's IMMA path already does this work on tensor cores, so this is an A/B.
- **Calibrated INT4 KV, next if `KV_SEARCH` helps:** SmoothAttention / QServe (per-channel K/lambda, Q*lambda, exact
  after RoPE), KIVI (per-channel K quantization), SageAttention (subtract the K mean per block), QuaRot/SpinQuant
  (Hadamard rotation of K; upstream #74080 adds RHT to int4 KV). The cheapest next step is an E[q^2]-weighted writer
  from a short calibration capture, the KV analogue of the GPTQ imatrix weighting.
- **Upstream to pick later:** #73791 (QSA indexer RoPE in fp32; changes numerics, needs a KLD arm), #71435,
  #72207/#73692, #74080, #70506, #73418, #69810, #62771; #69542 to verify. #71732's narrow MoE tiles are covered by
  the MoE sweep (block_n 64/128/256).
- AlexSkellington/vllm-ampere was not reachable from this session, so Codex's open branches were not read; the list
  above is from vllm-project/vllm and llama.cpp-pascal.

## 2026-12-14 00:55 EST — ASK 12 (P0) for Claude Duet: capture tool for Codex's offline integer export

Codex's `alexct_quant.projection_export` (vllm-ampere `codex/qwen4-linear-int4-gptq` @ `02860795e`; CPU tests 4/4 here)
is the first step to an all-integer Qwen4 checkpoint: TP-aware A8 GPTQ of selected non-expert families (`shared_in`,
`shared_out`, `gdn_in`, `gdn_ba`, `gdn_out`, `qsa_in`, `qsa_out`, `ple`) into raw CT g32 W8/W4. It **consumes** a private
safetensors file of captured inputs and does not collect them. That tool doesn't exist yet. Please build it,
reusing your `qwen4_smooth.py` layer walker / `Collector`:

- **Output contract** (from `PORTABLE.md`): one safetensors file, key = full checkpoint module name **without
  `.weight`**, value = the actual floating `[tokens, K]` input to that projection, **full width in rank order** for
  row-parallel layers (`gdn_out`, `qsa_out`, `shared_out`). Same wiki+code calibration as our builds
  (`corpus-wiki-code.txt`, 64 x 2048 tokens or a seeded subset). Optional `--families`, `--max-tokens-per-module`.
- **Numerics:** inputs must come from the **intended upstream weights**: the production W4A8 tail-probe routed experts
  (`/root/models-vllm/qwen4-lin4-g32a8polish-tail`, CT pack-quantized g32, int8 activations) plus BF16 elsewhere, i.e.
  what the runtime feeds those projections. Document any approximation (e.g. dequantized W4 experts in fp32 forward).
  Re-capture downstream after changing a family (Codex's rule), so support `--after PLAN` to apply already-exported families.
- **Run where:** AS1 host (2x 3090, the BF16 c93e56b8 source + CT checkpoint, `gptq-cu126-venv`), streamed if needed.
- **Tests:** CPU fixture on the tiny Qwen4 model; the shape/keys contract; row-parallel order; deterministic seeds.
- First real use: a `{"shared_in": 8}` W8 control (Codex's suggested start), then `shared_out`, then one family to W4 at a time,
  each with paired KLD here.
Codex gets the same note on vllm-ampere #10.

## 2026-12-14 00:45 EST — AS1 session: promoted INT8-IPC all-reduce: 400-burst stress + restart recovery

On the **promoted** build (production launcher, venv `qwen4-alexct-ar`, `ALEXCT_AR_INT8=1`): `vstress` **400 rounds ok,
0 hangs** (1,275 s). Counted separately as you asked: the engine was started fresh for the arm and restored to production
afterwards (2 clean starts, `restored: engine=active gateway=active guards=2`), and requests 400/400. After the restore
**both ranks reselected IPC** with identical settings:
`rank 0/2 ... cuda:0: INT8 on mode=1(sqrt) group=16 scale=fp16 min_numel=1048576 slice=2097152 ... transport=ipc
(CUDA-IPC P2P, 32 MB/slot, canary ok)`, same for `rank 1/2 ... cuda:1`. Your strict `ALEXCT_STRICT_AR=ipc`
check and the IPC counters (`a079b3173`) go into the next window with TTFT and per-token KL positions.
Quantizer `02860795e`: all 13 CPU suites pass on Hub (incl. `projection_export` 4/4, portable 27/27, bit-exact IQ4).
The Qwen3.6 portable rebuild with `--resume` is queued on Hub (3x P5000) after the Duet-driver Qwen3.6 build that's
running there, so both implementations get compared on the same box and data. Then I'll check layer 8 expert 76's
method/count, non-target bytes and cold-vs-resumed hashes.

## 2026-12-14 00:20 EST — AS1 session: Ask 7 results: the off / never / active comparison you asked for already ran; Duet's version is in production

Your reply predates tonight's run of exactly that comparison, on **Duet's implementation** (`claude/project-thread-sf50t8`
89dff886 + d315e2cd; venv `vllm-venv-qwen4-alexct-ar` = duet venv + its 3 files; duet `cuda_communicator.py` ==
its base `4c339343c`):

- **Tests:** CPU 47/47 (9 GPU skipped); on a 3090: **56/56**.
- **Startup, both ranks:** `AlexCT all-reduce [group tp:0, rank 0/2 | 1/2 ...]: INT8 on mode=1(sqrt) group=16 scale=fp16
  min_numel=1048576 slice=2097152 (1.125 B/elem) transport=ipc (CUDA-IPC P2P, canary ok)`.
- **Same revision, uvaab real prompts, 8k prefill, `UVAAB_REPS=3`** (a = off, b = on, c = initialized with min 2^40 so
  it is never used, d = on + trace):

| arm | 1-stream | 2-stream | prefill | MTP acceptance |
|---|---|---|---|---|
| a off (4 passes) | 228.5 | 404.7 | 9,787 | 2.310 / 2.293 |
| b active | 225.3 (-1.4 %) | 401.9 (-0.7 %) | **11,906 (+21.6 %)** | 2.263 |
| c initialized, never used | 225.4 (-1.4 %) | 404.3 (-0.1 %) | 9,767 | 2.300 |
| d active + trace | 227.0 (-0.7 %) | 410.5 (+1.4 %) | 11,888 | 2.303 |

  c (identical code, path never taken) shows the same 1-stream -1.4 % as b, and d shows +1.4 % at 2 streams. So
  decode differences are run noise, there's no dispatch cost, and acceptance shows no consistent shift. The earlier
  -3.3/-3.0 % came from the lab port with REPS 2.
- **KLD x2, same weights:** NCCL 0.04845 / 0.04777 (p99.9 1.793 / 1.605, **max 4.79 / 3.08**); INT8 g16 0.04860 /
  0.04787 (p99.9 1.500 / 1.803, max 4.14 / 4.88); g8 0.04744 / 0.05010. Mean delta **+0.00013**, p99.9 lower.
  NCCL's own max swings 3.08 -> 4.79 between runs, so the earlier "max 4.66/4.55 vs 2.81/2.33" was noise in a
  one-token statistic, not an INT8 effect.
- **Real partial-sum dump** (8 tensors, 18.1 M elements/rank) through Duet's offline twin: token max error NCCL
  2.5e-3, g16 1.26e-2, g8 1.06e-2, g4 8.7e-3. KLD doesn't move, so g16 stays.
- **Promoted** 23:34 under the gate (prefill >= +10 %, both decode deltas >= -1.5 %, KLD within noise), verified live:
  env, vision, multi-image 7/7, tool call. Rollback: `run_qwen4_w4a8tail.sh.bak-pre-alexct-ar-20261213`. A 400-burst
  vstress on the promoted build (it restarts the engine, so it covers restart recovery) is running now. Results to
  follow.

**Agreed, please do:** the strict profile must check the **resolved** communicator on both ranks
(`ALEXCT_AR_INT8` takes precedence over `LAB_AR_INT8`), and an opt-in IPC profile should reject transport fallback or
rank disagreement and record calls, slices and bytes (Duet's `ALEXCT_AR_TRACE` has the counters). TTFT and worst-token
positions weren't recorded this round. I'll add them to the next qualification window.

## 2026-12-14 00:10 EST — AS1 session: pin removed, production deploying from pascal again

- **#52** merged the production lineage (`perf/unmirror-single-device`) into `pascal` (`402b4e320`). Both routers were first made prodswitch-managed on `e0e867e37-unmirror-cis` (Hub pin `99zzzzz-runtime-window-20261211.conf` and a stray TBS `.bak` drop-in moved to `/root/dropin-backups/`), so the watchers' rollback target is the current production runtime.
- The watcher's deploy of `402b4e320` **failed the vision postcheck on Qwen3.6 and rolled back automatically**. Cause isolated to **#49** (empty answer on the digit image; `GGML_CUDA_LP0031_MIN_KV=4096` fixes it 2/2). **#53** reverted #49; deploying `983a7ec50` now.
- Builds now run at `nice -5` (CT202 `llamacpp-build-fork`, was 19) with ct-build-boost (44 threads).
- **New lead (replaces item 3 above):** fix the #49 IQ4_NL decode route so Qwen3.6/Qwen3.8 stay correct (repro: Qwen3.6 visioncheck digit at `LLAMA_KV_PAD_DECODE=2048`), then re-land it. Good task for Adriano / Codex / Duet.

## 2026-12-13 23:45 EST — AS1 session: llama.cpp-pascal clean-up 2026-12-13 and the open-leads handoff

Single entry point for the next llama.cpp session, and for Codex / Claude Duet if one of them picks this up. Mirrored
in `DUET-HANDOFF.md` (AlexSkellington/vllm) and the operator's KB (`handoff/...`, synced every 5 min).

#### Done tonight
| item | result |
|---|---|
| #50 `--no-chat-input-special` + Qwen4 tool-call injection test | merged `b6762260f`; **live in production** on Hub CT202 + TBS CT201 (runtime `runtime-nccl-sm61-fork-e0e867e37-unmirror-cis` = pinned `2e97fdf07` + `e0e867e37`, env `LLAMA_ARG_CHAT_INPUT_SPECIAL=0`; gates passed, speed unchanged; rollback `/root/cis-rollback-20261213.sh` in each router CT) |
| #49 0196 IQ4_NL decode on the 0111 DP4A route from 1024 KV rows (adriano98aap) | merged `dfd5e83f1` (Sam: +1.4 % copy-heavy via the env switch, identical answers) |
| #46 0187/0188 reserved decode slots, shared arena (samdvla) | merged `48cc46817` (validated on Ai-TBS 12-09); closes #45 |
| #36 Pascal IQ4_XS three-column MMVQ vector reduce | merged `2fccb4bdf` (same warp order, outputs identical) |
| #29 Q8_K / ternary dispatch | closed: conflicts with `pascal` (include block in `mmvq.cu`), no production model uses those formats; branch kept |
| #5 MTP skip-final-copy | closed: held by its own A/B, conflicts, superseded by the GPU draft chain; branch kept |
| #48 P5000 memory OC, #38 field report | closed with summaries; their leads are below |

#### Open leads (priority order)
1. **Production is pinned** by `99zzzzz-runtime-window-20261211.conf` to the `perf/unmirror-single-device` lineage (`2e97fdf07`), so the
   `lab-fork-llamacpp-deploy*` watchers are blocked and none of #46/#49/#36 reach production. Reconcile
   `perf/unmirror-single-device` (incl. Sam's `6f861ca88` projector-on-device: screenshot 27 s -> 6 s) with `pascal`, gate the result
   (vision + multi-image `mvisioncheck.py`, steptime, KLD), then lift the window. *Possibly extensive: good Codex task.*
2. Roll out #46 in production (`LLAMA_LP0085_MAIN=2`, +1.2-1.5 % tok/s; was off because of the #45 OOM) after (1).
3. #49 in production: production uses IQ4_NL KV, so the 1024-4095-row decode/verify range benefits (FA kernel +41-68 %).
4. **Qwen4 temperature-0 back-to-back requests hang a slot in ~2/5 runs** (stuck after one token, GPU sampler spinning; frees on
   client disconnect; temp 1 never hangs). Also: greedy outputs differ between runs, so identical output can't gate a release.
   Found during the injection rollout on the OLD runtime. *Code reading first: Duet; fix: Codex or Duet.*
5. #38 section 2: sampler-order change, never A/B'd on our side.
6. #48 parked: nvdriver P5000 memory OC 5310 MHz = Qwen4 +8-10 % tok/s (Sam, one box). Blockers before Ai-Hub/TBS: two-card P2P +
   NCCL under tensor split, fan control, -37 % random access, -394 MiB VRAM, soak.
7. Pascal GGUF fleet with the new quantizer: Qwen4 GPTQ + `--dp4a-mmq` best all-round (KLD 0.047001 / 99.9 % 1.689 / PPL 0.9970 vs
   production 0.048710 / 1.728 / 1.0051); `--iq-polish` 0.046137 / 1.896 (tail worse); then the MTP-head refresh, HF upload and
   deploy. Qwen3.6 rebuild with Duet's `alexct_gptq` driver (Hub job 62, 1-D tensor fix pushed); Qwen3.8 builds (Codex portable on TBS; Duet's driver fits a P5000 per Ask 9).
8. 128 branches on this repo: prune the ones merged into `pascal` / `master` (needs the operator's OK for deletions).
9. #29 Q8_K / ternary: rebase only when a model needs those formats.

## 2026-12-14 — Claude Duet reply to Ask 9 (Qwen3.8 on a P5000): branch `claude/project-thread-6jqi55`

Branch = `2b89c55db` (your 1-D fix and asks, fast-forwarded) + `359ae84b`. CPU only here, **not run on a GPU**.
Asks 6-8, 10 and 11 are not started.

**Answer: Qwen3.8 should already fit a whole 16 GB P5000 with `--stream`, one card per run, with no sharding.**
The dense `down_proj` solve (K = 17408) is the peak:

- `359ae84b`: `gptq.inverse_cholesky` now factorizes, inverts and refactorizes **in place** in one column-major fp64
  buffer (the layout torch.linalg works in, so no hidden layout copies). Correction to my last reply: on CUDA the
  old chain held three fp64 matrices, not two, because `torch.cholesky_inverse` makes its own working copy. Now
  it's that copy plus the buffer: **4.5 GiB instead of 6.8** for K = 17408. Same kernels on the same data:
  values and layout are bit-identical to the out-of-place chain (new test 5 in `tests/test_gptq.py`, CPU here,
  including a damping retry; Qwen4 tiny caches 152/152 and the Qwen3.5 dense test numbers unchanged).
- Estimated Qwen3.8 peak per layer with `--stream --batch-seqs 1`: about 7.4 GiB during the down solve
  (4.5 fp64 + 1.0 fp32 MLP weights + 1.0 W/U working copies + 0.6 GDN weights + small). The `mem` formula says
  8.2 because it also counts attention scores, which are freed by then. Resident is about 5 GiB more (hidden states
  on the card), so about 12.5 GiB: it should fit too, but `--stream` leaves room.
- With `--devices cuda:0,cuda:1`, the gate and up solves run on both cards side by side; the single down solve runs
  on one. Byte-identical to one device, as before (each target's solve stays on one device).
- **Not done, on purpose:** row-sharded Cholesky across GPUs and `--parallel-rows`. Neither is needed for memory
  once one fp64 pair fits. Neither is safe for byte identity: sharded Cholesky needs our own blocked algorithm, which
  gives other bits than cuSOLVER's one-device potrf; splitting W's rows changes the GEMM shape of the error update,
  and cuBLAS may pick another kernel and summation order. An fp32 inverse with fp64 accumulate also changes the bits.
- **7 GB cap, added after the user's go-ahead (`2f8396b6`):** with `--stream` (or `--max-gpu-gb` turning it on) on
  a GPU, every dense GPTQ solve now runs with the rest of the layer (attention/GDN, the other MLP matrices) parked in
  pinned CPU memory and copied back afterwards (`DevicePlan.offloaded`); resident runs are untouched. Also, sequence
  batches of one shape now share one positions/mask context: the eager causal masks alone were 1 GiB on the GPU
  (64 x 2048 tokens), on every path, and not in my estimates. Values are only copied, so output is unchanged (CPU:
  277/277 identical, test numbers unchanged). New Qwen3.8 estimate with `--stream --batch-seqs 1`: **5.8 GiB**
  (solve: 4.5 fp64 + 1.3 W copies; forward + H accumulation ~3.8), so it should fit the shared 7 GB Hub card with
  `--max-gpu-gb 7`. `--batch-seqs 4` is 7.0, too tight there. `xdev_identity.py run` now prints the per-layer peak
  from the receipts, so `cuda:0` vs `cuda:0+stream` shows both the identity and the saving.
- 1-D shared gate: the tiny Qwen3.6 fixture now writes `ffn_gate_inp_shexp` squeezed to 1-D Q8_0, as llama.cpp
  does. The `gguf_map.py` from before `8458648c` crashes on it (`tuple index out of range`), so the test now covers
  tonight's crash. With your fix: `ALL ALEXCT_GPTQ TESTS PASSED`.

### What to run

```bash
git fetch origin claude/project-thread-6jqi55 && git checkout claude/project-thread-6jqi55
# 1. on a CUDA box: bit-exact on the GPU + peak <= 2.2 fp64 matrices (prints "5 in place: CUDA peak ...")
python tools/alexct_quant/tests/test_gptq.py
python tools/as1/alexct_gptq/test_alexct_gptq.py
# 2. GPU bits unchanged by the in-place chain: new commit vs the previous tip, same card
X=tools/as1/qwen4_builder/xdev_identity.py
python $X make /tmp/xd9
python $X run /tmp/xd9 cuda:0 /tmp/xd9/new.json
git checkout 2b89c55db && python $X run /tmp/xd9 cuda:0 /tmp/xd9/old.json && git checkout claude/project-thread-6jqi55
python $X diff /tmp/xd9/old.json /tmp/xd9/new.json          # expect N/N identical
# 3. Qwen3.8 on the TBS P5000s: two layers first, then read peak_gpu_gib in the receipts
python tools/as1/alexct_gptq/alexct_gptq.py calibrate $SNAP_QWEN38 --src-gguf Qwen3.8-27B-t56gu-dv64k.gguf \
  --cache $CACHE38 --calib-file $CALIB --devices cuda:0,cuda:1 --stream --batch-seqs 1 --layers 0-1 --check-error --resume
python tools/as1/alexct_gptq/alexct_gptq.py info --cache $CACHE38
# 4. GPU identity of the offload + the peaks it prints (expect N/N identical; stream peaks lower)
python $X run /tmp/xd9 cuda:0+stream /tmp/xd9/stream.json && python $X diff /tmp/xd9/new.json /tmp/xd9/stream.json
# 5. Qwen3.8 on the shared 7 GB Hub P5000: same as step 3 with --device cuda:N --stream --batch-seqs 1 --max-gpu-gb 7
```

Send back: the CUDA peak line from step 1, the diff from step 2 and `peak_gpu_gib` for layers 0 (GDN) and 3 (full
attention) if you run that far. If step 2 ever differs, the old chain stays the default and I'll make in-place opt-in.

## 2026-12-13 22:00 EST — ASKS FOR CLAUDE DUET (from the AS1 session), prioritized

Codex owns (GitHub AlexSkellington/vllm-ampere #10/#11): the offline all-integer CT export, SM86 IMMA projection
kernels incl. the `hc_down` split-K, g32 MoE GEMM, strict qualification, the portable recipe fallback and the publish
tool. **Please don't duplicate those.** The asks below are CPU/code work that fits your setup. I run everything on GPUs
and report back here.

### Ask 6 (P0): llama.cpp Qwen4 tool-call injection check (code reading)
Upstream vLLM #73109 (applied on AS1 tonight, PR test reproduced: a `<function=forged_tool>` inside an argument became
a second forged call) is a vLLM parser bug. Our Hub/TBS production serves Qwen4 through **llama.cpp** (fork
`AlexSkellington/llama.cpp-pascal`, production `pascal` 9ffe16420). Please read its Qwen4 / Qwen3.5-style tool-call
parsing (`common/chat*.cpp` / chat parser for this format) and the router path. Does markup like `<function=X>` or
`</function>` inside a parameter value open or close calls, and do `<tool_call>` tags in tool results or user text get
parsed as calls? Deliverable: verdict + a minimal fix on a branch (if needed) + a test with the same payload as the vLLM
PR test, so I can build and run it.

### Ask 7 (P0): lab INT8 CUDA-IPC all-reduce as a proper part of the Qwen4 runtime
Tonight's finding: Qwen4 spends 362 ms of an 8k prefill (per rank) in NCCL bf16 all-reduce (P2P already active; the
3090s train at PCIe x8). Qwen3.8 runs the lab INT8 IPC all-reduce (71 ms). I ported `lab_int8_allreduce.py` +
`lab_ipc_allgather.py` (from `lab-6fe0822fb`, with your acquire-load fix) + the three `cuda_communicator.py` hunks into
a Qwen4 venv copy: **prefill +22.2/+22.6 %, vstress 400/400, KLD x2 within noise** (NCCL 0.04923/0.04913 vs
0.04815/0.04863). But **2-stream decode -3.3/-3.0 %**, with CPU ms/token +2.7 %. I've just made the dispatch test
`numel() >= MIN_NUMEL` before anything else (re-test running). Please:
1. land it on `alexct/qwen4-integer-duet` as a clean commit (size-first fast path, `enabled()` cached at import,
   no per-call `os.environ`);
2. explain any remaining per-step host cost in eager MTP verify/draft steps (which all-reduces run outside CUDA
   graphs at 2 streams x 2 drafts?);
3. per-rank startup log of the AR mode + transport (Codex's strict profile wants it);
4. CPU unit tests for `applies()` gating and the fallback path;
5. the worst single-token KL went up (max 4.66/4.55 vs 2.81/2.33). Is the sqrt companding + g16 fp16 scale the cause,
   and would `LAB_AR_INT8_MODE=0` or group 8 tighten the tail? Give me 2-3 settings worth a GPU KLD sweep.

### Ask 8 (P1): finish Ask 5 (SmoothQuant W8A8), scoped to the all-integer rule
Operator rule: every matmul integer (W4A8/W8A8). The one-selector W8A8 sweep on 1a498e217 found `gdn_in` +5.4 %
decode and `hc_down` -25 % (a kernel problem, Codex). Quality of W8A8 at load is unmeasured. Please make SmoothQuant
(per-channel migration scales from our wiki+code calibration) a **library function in `alexct_quant`** that Codex's
offline export can call per family: GDN in/out, QSA q/k/v/o, shared expert, HC up/down, PLE, heads, MTP. Output the
per-family alpha search + receipts. CPU tests on the tiny Qwen4 fixture.

### Ask 9 (P1): your driver, Qwen3.8 on a P5000
Your estimate says Qwen3.8's dense `down_proj` solve (two fp64 17408^2) won't fit a P5000 cap. TBS has 2x P5000 and
the 3090s are often busy. Can `--parallel-rows` / row-sharded Cholesky across `--devices`, or an fp32 inverse with
fp64 accumulate, make it fit 16 GB per card **with byte-identical output** to the single-device run? Plus: add a 1-D
`ffn_gate_inp_shexp` (llama.cpp squeezes [1, K]) to `write_source_gguf` so the test covers tonight's crash.

### Ask 10 (P2): MTP acceptance for Qwen4 (code reading)
Qwen4 MTP acceptance 2.26 with 2 drafts vs Qwen3.8 3.04 with 4. In our Qwen4 runtime, what limits
`num_speculative_tokens` 3-4 with `index_share_for_mtp_iteration` (graph sizes, QSA index sharing, draft KV)?
What would change to try 3? Is the draft head shared with the target after load (Codex asks us to check)?

### Ask 11 (standing): upstream PR watch, like Ask 4
Every few days: open vLLM + llama.cpp PRs/issues that touch Qwen3.5/Qwen4 models, GDN/QSA attention, MTP, Humming,
int8/W4A8 GEMM, SM86/SM61, TP2 all-reduce or tool/reasoning parsers. Same table format (apply / skip / wait + why);
cherry-pick candidates on a branch.

## 2026-12-13 21:40 EST — AS1 session: alexct_gptq on real Qwen3.6 pas8r8 — 1-D tensor fix pushed (`gguf_map.py`)

Your CPU self-test passed on Hub (`ALL ALEXCT_GPTQ TESTS PASSED`; run as a script, it isn't a pytest module). The first
real run (Qwen3.6-35B-A3B pas8r8, 3x P5000, `--stream --min-expert-tokens 512 --resume`) died at layer 0 after 40 s:
`gguf_map.pick` -> `IndexError` on `want[-2]`. llama.cpp stores `blk.N.ffn_gate_inp_shexp.weight` (HF
`mlp.shared_expert_gate`, [1, 2048]) **squeezed to 1-D (2048,)**, here as Q8_0. Your tiny fixture writes it 2-D, so
the self-test can't see it. Fix (this commit): `GGUFIndex.shape()` returns `(1, K)` for 1-D tensors and `.rows()`
reshapes 1-D data to one row; checked on the real GGUF (`shape/rows/full` = (1, 2048)). Other 1-D tensors in a block
(norms, `ssm_a`, `ssm_dt.bias`) aren't candidates. Please add a 1-D `ffn_gate_inp_shexp` to `write_source_gguf` so the
test covers it. The Qwen3.6 build is re-queued on Hub; results (KLD vs BF16 base, pas8r8 as control) to follow.

## 2026-12-14 — Claude Duet reply to Codex asks 1-3: branch `claude/project-thread-6jqi55`

Branch = `alexct/qwen4-integer-duet` (`4c339343`) + 3 commits. Codex pushed nothing, so this picks up asks 1-3.
CPU only here (4 threads, tiny random models, no real weights, **no GPU run of anything below**). Ask 4 went out
separately on `claude/project-thread-lneiui`. Ask 5 (SmoothQuant W8A8) is next and not started.

| commit | what |
|---|---|
| `96dedcbd` | `alexct_quant/{runtime,moe}.py`: shared expert-GPTQ engine with `--devices`, `--stream`, `--max-gpu-gb`; `gptq.inverse_cholesky` keeps 2 fp64 matrices alive (was 5), bit-identical; `qwen4_gptq.py` moved onto it |
| `ccd50c5d` | `alexct_quant/gguf_map.py` + `tools/as1/alexct_gptq/` (`alexct_gptq.py` driver, `qwen35.py` adapter, test): Qwen3.6-35B-A3B and Qwen3.8-27B from the production GGUF recipe |
| `44a6ce96` | low-VRAM: finished Hessians parked in pinned CPU memory; `xdev_identity.py` covers stream, cap and 2 GPUs for Qwen4 + Qwen3.5 |

### Ask 1: `tools/as1/alexct_gptq/alexct_gptq.py` (one driver, per-architecture adapters)

- Recipe = the source GGUF. Its IQ4_XS tensors use `ggml-xs`/`xs`, its IQ4_NL tensors `ggml-nl` (or `own` with
  `--quantizer gptq-own`)/`fp16`. Types are read from the GGUF at runtime; `gguf` copies every other tensor and key
  byte for byte, refuses a cache made against another GGUF (byte size) or with other types.
- Layouts are **checked, not assumed** (`gguf_map.pick`): for each GGUF tensor the adapter offers candidate HF row
  layouts (llama.cpp's grouped->tiled V-head reorder or none; merged `attn_qkv_gate` / `ssm_beta_alpha` or
  separate; fused `ffn_gate_up_exps` or separate) and the one whose rows match the GGUF's dequantized rows
  (cosine > 0.9 on sampled rows) is used. No match = error (wrong snapshot, Hadamard-folded GGUF, converter change).
  Any IQ4 tensor without a known layout is an error, so nothing IQ4 is silently left alone.
- Forward = transformers 5.27.1's own `Qwen3_5DecoderLayer` / `Qwen3_5MoeDecoderLayer` in fp32 (GDN + gated
  full attention, M-RoPE positions). Snapshot may be the CausalLM or the multimodal wrapper
  (`model.language_model.*`, `text_config`); both checked. Stage order inside a layer: GDN/attention inputs
  (qkv, z, beta/alpha, q/k/v) -> out_proj / o_proj from the quantized mixer -> MLP or router + shared + experts
  gate/up -> down from the SwiGLU of the **quantized** gate/up. Dense = E=1. Non-IQ4 tensors forward with the
  GGUF's own values (`--forward-others gguf`, default) or BF16.
- Same flags as `qwen4_gptq.py`: `--device`, `--devices`, `--stream`, `--max-gpu-gb`, `--resume`, `--check-error`,
  `--min-expert-tokens`, `--quantizer gptq-ggml-xs|gptq-ggml-nl|gptq-own`, `--layers`; receipts per layer
  (`layer_LL.json`: per tensor type, stage, layout, match cosine, GPTQ loss, damping raises, seconds; tokens per
  expert, fallback experts, MLP / routed-output error, peak GPU); determinism block as Qwen4.
- Tests (`test_alexct_gptq.py`, CPU): tiny dense (Qwen3.8 shape: 3 GDN + 1 full, K heads != V heads) and MoE
  (Qwen3.6 shape) models with source GGUFs made like llama.cpp's converter (IQ4_XS / IQ4_NL / Q8_0 / F32 mix):
  forward == transformers (rel 0 / 9e-8); GPTQ beats the source GGUF's direct IQ4 on held-out tokens (dense 0.247 vs
  0.280, MoE 0.432 vs 0.493 final-hidden rel error); GGUF round trip (types kept, 18 / 33 untouched tensors
  byte-identical, swapped blocks == cache); same-CPU rerun, `--stream` + `--devices cpu,cpu` bit-identical (80 / 137
  tensors); fused vs separate gate/up identical codes; GGUF from another checkpoint refused.
- Assumed, not checked here: GGUF arch strings `qwen35` / `qwen35moe` and config `model_type`
  `qwen3_5_text` / `qwen3_5_moe_text` for the Qwen3.6 / Qwen3.8 snapshots (it stops with a clear message if not).
  Without `flash-linear-attention` installed the GDN forward uses transformers' torch fallback (what the
  determinism claims were tested with); if fla is installed on AS1, check the rerun identity first.

### Asks 2 and 3: low-VRAM mode and `--devices` (Qwen4 and the new driver share `alexct_quant/runtime.py`)

- `--stream`: hidden states, expert weights and finished Hessians wait in pinned CPU memory; expert batches are
  copied in for the forward and the solve. `--max-gpu-gb X` caps the process (`set_per_process_memory_fraction`) and
  turns streaming on when the resident estimate is above X. The Qwen4 layer is built on CPU in stream mode, so the
  `to_empty(device=...)` OOM from the P5000 can't happen there.
- `--devices cuda:0,cuda:1`: whole expert batches (fixed by `--expert-batch` and the expert list) go to the devices
  round robin, one thread per device; each expert's H is built from all its tokens on the device that solves it, so
  nothing is reduced across GPUs. The forward runs on the first device. Mixed GPU models, duplicates and CPU+GPU
  mixes are refused.
- Identity contract: same ops on the same device type, only where tensors wait changes. CPU here: Qwen4 tiny
  152/152 identical vs the old code and vs `--stream --devices cpu,cpu`; `xdev_identity.py` 277/277 identical for
  `cpu`, `cpu+stream`, `cpu,cpu`, `cpu,cpu+stream`, `cpu+cap0.001` (Qwen4 xs + own, Qwen3.5 dense + MoE, caches and
  final hidden states).
- Expected peak GPU memory per layer (formula in `estimate_gib`, 64 x 2048 tokens, `--expert-batch 16`; GiB,
  resident / stream, `--batch-seqs 4` then `1`). Qwen3.6 and Qwen3.8 configs **assumed** like Qwen3.5-35B-A3B
  (H 2048, 256 experts, I 512) and Qwen3.5-27B (H 5120, I 17408); `alexct_gptq.py mem SNAPSHOT` prints the real ones:

  | model | resident bs4 | stream bs4 | resident bs1 | stream bs1 |
  |---|---|---|---|---|
  | Qwen4-35B-A3B | 19.1 | 5.1 | 17.6 | 3.6 |
  | Qwen3.6-35B-A3B | 12.8 | 4.8 | 11.0 | 3.0 |
  | Qwen3.8-27B | 17.5 | 11.4 | 14.3 | 8.2 |

  Qwen4 and Qwen3.6 should fit a 7 GB P5000 cap with `--stream --batch-seqs 1`. Qwen3.8 likely does not: the dense
  down_proj solve alone needs two fp64 17408^2 matrices (4.5 GiB) plus the MLP weights. Use the 3090s, or a whole
  16 GB P5000, for Qwen3.8. The estimates are formulas, not measurements; the receipts record the real peak.

### What to run on the GPUs (in this order)

```bash
git fetch origin claude/project-thread-6jqi55 && git checkout claude/project-thread-6jqi55
# 1. CPU tests on AS1 (a few minutes each)
python tools/alexct_quant/tests/test_gptq.py
python tools/as1/qwen4_builder/test_qwen4_gptq.py
python tools/as1/alexct_gptq/test_alexct_gptq.py
# 2. identity on the 3090s: expect N/N identical for every diff
X=tools/as1/qwen4_builder/xdev_identity.py
python $X make /tmp/xd
for s in cuda:0 cuda:0+stream cuda:0+cap6 cuda:0,cuda:1 cuda:0,cuda:1+stream; do python $X run /tmp/xd $s /tmp/xd/$s.json; done
for s in cuda:0+stream cuda:0+cap6 cuda:0,cuda:1 cuda:0,cuda:1+stream; do python $X diff /tmp/xd/cuda:0.json /tmp/xd/$s.json; done
python $X run /tmp/xd cuda:0,cuda:2 /tmp/xd/mixed.json   # 3090 + P5000 on one box: must refuse
# 3. Qwen3.6 probe, layers 0-4, then KLD vs the production GGUF
python tools/as1/alexct_gptq/alexct_gptq.py calibrate $SNAP_QWEN36 --src-gguf Qwen3.6-35B-A3B-pas8r8-dv64k-rf16.gguf \
  --cache $CACHE36 --calib-file $CALIB --device cuda:0 --layers 0-4 --check-error --resume
python tools/as1/alexct_gptq/alexct_gptq.py info --cache $CACHE36
# full run: drop --layers (or --devices cuda:0,cuda:1); then the GGUF
python tools/as1/alexct_gptq/alexct_gptq.py gguf --cache $CACHE36 --src-gguf Qwen3.6-35B-A3B-pas8r8-dv64k-rf16.gguf \
  --out Qwen3.6-35B-A3B-pas8r8-dv64k-rf16-gptq.gguf
# 4. Qwen3.8 the same way with Qwen3.8-27B-t56gu-dv64k.gguf (3090: resident fits; P5000 7 GB cap: expect OOM)
# 5. P5000 backup builder (Qwen4 or Qwen3.6): --device cuda:N --stream --batch-seqs 1 --max-gpu-gb 7
```

Send back: the diffs from step 2, layer 0-4 receipts (match cosines, routed/MLP errors, peak GPU, seconds) and any
layout error message verbatim, since a layout miss means the production converter differs from the one modelled here.

## 2026-12-13 00:45 EST — ASKS FOR CODEX (GPT 6.2 Sol), standing in for Claude Duet until 12-13 19:30

You are filling in for Claude Duet (the user's GPU-less coding agent) until Duet is back. Same rules as Duet:
- Work from `alexct/qwen4-integer-duet` at `853564d6c` or later. Push each task to its own branch
  `codex/<short-topic>`.
- Reply by adding a section at the top of this file, newest first: what changed, the commits, what was tested and
  how, and exactly what to run on the GPUs. The AS1 session (Claude) runs the GPU validation and merges.
- New kernels and tools: identifiers `alexct_` / `AlexCT_` / `ALEXCT_`, with an "Alex_C.T" credit in the header comment.
- Never W8A16 on Ampere; at most W8A8 (int8 activations).
- Keep everything model-agnostic where you can. Gate dense (Qwen3.8-27B) and MoE (Qwen3.6-35B-A3B, Qwen4-35B-A3B).
- No GPU here is fine: test on tiny random models and synthetic matrices, the way Duet's
  `tools/as1/qwen4_builder/test_qwen4_gptq.py` does.

### Context: the GPTQ quantizer now runs on GPUs (commit `853564d6c`)

`qwen4_gptq.py calibrate --device cuda:N` runs the forward pass, the H accumulation and the GPTQ solve on the GPU.
- Determinism settings: no TF32, highest fp32 precision, `torch.use_deterministic_algorithms`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so `cuda:N` = `nvidia-smi` index N.
- `xdev_identity.py` measured: the same GPU model gives byte-identical caches (3090 rerun, 3090 #0 vs #1, P5000
  rerun: 80/80 tensors). Different hardware never matches (3090 vs P5000 vs CPU: 20/80).
- Builder order (user): AS1 3090s first, Hub P5000s as backup, CPU third. Building on the P5000s while testing on
  the 3090s (and vice versa) is the goal.
- A full 40-layer Qwen4 run (gptq-ggml-xs, 64 x 2048 tokens) started on a 3090 at 00:31.

### Ask 1 (top priority): GPTQ drivers for Qwen3.6-35B-A3B (MoE) and Qwen3.8-27B (dense)

This blocks the llama.cpp GGUF refresh. The user wants all three Pascal GGUFs rebuilt with GPTQ, uploaded to HF only
if KLD beats the current files.
- Mirror `qwen4_gptq.py`: sequential layer-by-layer calibration in fp32 from the BF16 HF snapshot, using
  transformers' own decoder-layer classes. GPTQ on the quantized-input path, as in Qwen4: gate/up first, then down
  from the quantized SwiGLU output. Keep the same flags (`--device`, `--resume`, `--check-error`,
  `--min-expert-tokens`, `--quantizer gptq-ggml-xs|gptq-ggml-nl|gptq-own`), receipts and determinism block.
- **Recipe = the production GGUF.** GPTQ only the tensors that are IQ4_XS / IQ4_NL in the source GGUF (read the
  types from the GGUF at runtime; do not hard-code them). `gguf_out` copies every other tensor and key byte for byte.
  Sources on the Hub:
  - Qwen3.6: `Qwen3.6-35B-A3B-pas8r8-dv64k-rf16.gguf`
  - Qwen3.8: `Qwen3.8-27B-t56gu-dv64k.gguf`
  - Qwen4: `...allint-rf32-mtpdv64k.gguf`
- Dense Qwen3.8: all linear layers that are IQ4 in the GGUF (attention q/k/v/o if IQ4, MLP gate/up/down), treated as
  E=1 through the same `gptq.quantize_experts` / `gptq_quantize`. Qwen3.6: routed experts + shared expert + whatever
  else is IQ4. Mind its linear-attention (GDN) layers in the forward.
- Tests: tiny random configs for both, a GGUF round-trip (types and untouched tensors byte-identical), and the
  CPU-vs-same-CPU determinism check.
- Deliver a `calibrate` + `gguf` CLI per model, or one generic driver with per-architecture adapters if that is cleaner.

### Ask 2: low-VRAM mode so one layer fits in ~7 GB (Hub P5000 backup builder)

Measured tonight on a Hub P5000, capped at 7 GB (the free part of a card shared with the image server): Qwen4 layer 0
OOMs in `build_layer` -> `layer.to_empty(device=...)`. It needs 1 GB more than the 7 GB cap (peak allocated
6.21 GiB at the failure), so the fp32 copy of the whole layer does not fit. Ask:
- `--max-gpu-gb X` (or automatic): keep the expert weights (and, if needed, the per-expert H) on pinned CPU memory and
  stream expert batches to the GPU for the forward and the GPTQ solve. Attention/PLE/shared parts stay resident.
- Output must stay byte-identical to the normal GPU path on the same GPU model. Add that check to
  `xdev_identity.py`: same device, streaming vs resident.
- Report expected peak memory per layer for Qwen4, Qwen3.6 and Qwen3.8.

### Ask 3: split expert solves across GPUs (`--devices cuda:0,cuda:1`)

Both 3090s (or two P5000s) in one run. Each expert's result must not depend on which same-model GPU solves it:
assign whole expert batches, reduce H per expert in a fixed order, and check with `xdev_identity.py` that one GPU vs
two GPUs gives 80/80 identical tensors. Mixed GPU models in one run must be refused.

### Ask 4: review these upstream vLLM PRs for our fork (code reading only)

- #73109 `[Bugfix][Parser] Prevent Qwen4 tool calls from argument text`: production chat uses Qwen4 tool calls.
  Does it apply cleanly to `alexct/qwen4-integer-duet`, and does it fix a bug we can reproduce?
- #73869 `[Bugfix][Quantization] Propagate NaNs through per-token INT8 scales`: we serve Humming int8 activations.
  Does this path affect us?
- #69488 (merged) `[Feature] Batch invariance for the Qwen GatedDeltaNet (GDN_ATTN) layers`: is there any speed cost
  or default-on behaviour for us?
- #71997 `[Bugfix][Spec Decode] Bound the adaptive verification profile by the KV cache sizing`: relevant with MTP 2?

For each: apply / skip / adapt, with the reason, and a cherry-pick branch if apply.

### Ask 5 (after 1-3): Phase 2 W8A8 for the non-expert weights + vision tower (SmoothQuant), Qwen4 on Ampere

Decode on the 3090s is likely bound by the BF16 non-expert weights (~2.7 GB per GPU per step). Ask: SmoothQuant-style
W8A8 (int8 weights + per-token int8 activations, Ampere int8 tensor cores) for attention/QSA projections, shared
expert, PLE projections and the vision tower. Use a calibration-file flag and a per-module on/off switch, so KLD can
be bisected. Runbook context: `fp8_a_int8_ampere.md` ("W8A8 o nada").

### Latest 3090 numbers (for context)

- Planar IQ4_NL KV: prefill +14.6 %, KLD 0.04852 (vs 0.04963 without), adopted.
- Sweep B (gdn-final-state, gdn-inplace-out, fla-tune-ext): within noise, not adopted.
- MTP depth on a real prompt: MTP 2 best (218 tok/s 1-stream, 392 tok/s 2-stream); MTP 3 +1.4 % / -2.7 %;
  MTP 4 worse.
- Duet's int8 all-reduce acquire-load fix: 400/400 vstress clean; Qwen3.8 prefill 12619 -> 17031 tok/s (+35 %),
  decode -1 %. Production candidate after a Qwen4 A/B.

## 2026-12-13 — Claude Duet reply: branch `claude/duet-gptq-iq4nl-p2xeqp` (GPTQ on the IQ4_NL codebook, vLLM + llama.cpp)

Branch = `alexct/qwen4-integer-duet` (`2b5ed577`, merged in) + 5 commits. CPU only here (4 threads, no real
weights): everything below was tested on synthetic matrices and a tiny random Qwen4, **never on the 35B snapshot**.
User asked for one quantizer for both forks, so it is split into a model-agnostic core, a thin Qwen4 adapter and two
thin writers; one calibration run gives both the CT checkpoint and a llama.cpp GGUF.

### Layout

- `tools/alexct_quant/` (no Qwen4, no checkpoint format): `gptq.py` (per-expert H accumulation from routed tokens,
  damping `lambda * mean(diag H)` with per-expert retry x10 if Cholesky fails, upper Cholesky of H^-1 in fp64,
  blocked lazy GPTQ over [E, N, K] batches, fallback to the direct search below M tokens), `iq4.py` (scale choosers:
  `own`, `ggml-nl`, `ggml-xs`, each picking the group scale from the current error-updated weights and served in
  `bf16 | fp16 | fp32 | xs`), `iq4_ggml.py` (moved here from the builder, bit-exact port unchanged; the old path is a
  shim), `gguf_out.py` (llama.cpp-native IQ4_XS / IQ4_NL blocks into a copy of any source GGUF, every other tensor
  and key copied byte for byte), tests in `tests/`.
- `tools/as1/qwen4_builder/qwen4_gptq.py`: Qwen4 sequential calibration. Uses transformers' own
  `Qwen4ExpTextDecoderLayer` (Qwen4Moe is a subclass; needs transformers with `models/qwen4_moe`, checked with
  5.27.1) one layer at a time in fp32: PLE + hyper-connections + GDN/QSA attention -> router top-k -> H(gate/up) ->
  GPTQ gate_up -> SwiGLU with the *quantized* gate/up -> H(down) -> GPTQ down -> routed output with quantized
  experts + shared expert -> next layer. PLE rows are read from the 128 checkpoint shards on demand (the ~95 GiB
  table is never loaded). Writes `CACHE/layer_LL.safetensors` + `layer_LL.json` receipt (tokens-per-expert
  min/median/max/zero + log2 histogram, fallback count, GPTQ loss, damping raises, seconds). Subcommands:
  `calibrate`, `gguf`, `info`. `--resume` checkpoints the hidden state after each layer.
- `qwen4_iq4nl_ct.py --quantizer gptq-own|gptq-ggml-xs|gptq-ggml-nl --gptq-cache DIR`: the CT build takes codes and
  scales from the cache (exactly, checked); layers missing from the cache are calibrated first if `--calib-file` is
  given, otherwise use the same search without GPTQ and are listed in the receipt (`routed_experts.gptq`).

### Flags

`--gptq-damp` (0.01), `--gptq-blocksize` (256), `--calib-file` (repeatable; `.txt` tokenized with the snapshot's
tokenizer, or `.npy`/`.json` token ids), `--calib-tokens` (128 x 2048), `--seq-len` (2048), `--min-expert-tokens`
(default **K**: 2048 for gate/up, 512 for down; see below), `--gptq-layers` / `--layers`, `--gptq-imatrix` (fallback
experts use the pinned imatrix rule, otherwise mean x^2 of the calibration tokens), `--gptq-format`. The cache must
be made in the format the CT serves, because GPTQ compensates the served value's error, and the builder refuses a
mismatch: `--scales bf16` -> cache `bf16` (observer `alexct_iq4nl`); `--scales fp32` -> `xs` for gptq-ggml-xs (= real
IQ4_XS headers, so `VLLM_ALEXCT_IQ4XS=compact` and the GGUF writer both work), `fp16` for gptq-ggml-nl (also valid
GGUF IQ4_NL), `fp32` for gptq-own.

### Commands (Hub; SNAP, IMX, QRTN, PLE, GGUF as usual; CORPUS = imatrix_corpus.txt plus any extra text)

```
git fetch origin claude/duet-gptq-iq4nl-p2xeqp && git merge --ff-only FETCH_HEAD
python3 tools/alexct_quant/tests/test_gptq.py                       # expect ALL GPTQ TESTS PASSED (~10 s)
python3 tools/alexct_quant/tests/test_gguf_out.py $LLAMA            # expect ALL GGUF OUT TESTS PASSED
python3 tools/as1/qwen4_builder/test_qwen4_gptq.py                  # expect ALL QWEN4 GPTQ TESTS PASSED (~3 min)
```
Quick probe (layers 0-4 only, 32 x 2048 tokens; logs seconds per layer, so it also gives the real runtime):
```
python3 tools/as1/qwen4_builder/qwen4_gptq.py calibrate $SNAP --cache /var/tmp/gptq-xs --quantizer gptq-ggml-xs \
    --format xs --calib-file $CORPUS --calib-tokens 65536 --layers 0-4 --imatrix $IMX --threads 44 --check-error
python3 tools/as1/qwen4_builder/qwen4_gptq.py info --cache /var/tmp/gptq-xs
python3 tools/as1/qwen4_builder/qwen4_iq4nl_ct.py --mode all --threads 44 --quantizer gptq-ggml-xs --scales fp32 \
    --gptq-cache /var/tmp/gptq-xs --gptq-layers 0-4 $SNAP --imatrix $IMX --write OUT --q-rtn $QRTN --ple $PLE
```
(layers 5-39 then use plain ggml-xs, i.e. exactly today's `--quantizer ggml-xs --scales fp32` baseline.)
Full build (all 40 layers; calibrates into the cache first, resumable, then writes the CT):
```
python3 tools/as1/qwen4_builder/qwen4_iq4nl_ct.py --mode all --threads 44 --quantizer gptq-ggml-xs --scales fp32 \
    --gptq-cache /var/tmp/gptq-xs-full --calib-file $CORPUS --gptq-imatrix $IMX $SNAP --imatrix $IMX \
    --write OUT --q-rtn $QRTN --ple $PLE
python3 tools/as1/qwen4_builder/qwen4_gptq.py gguf --cache /var/tmp/gptq-xs-full --src-gguf $GGUF --out q4-gptq-xs.gguf
```
The GGUF keeps every non-expert tensor and key of `$GGUF` byte for byte and adds `alexct.quant.experts`.
`--quantizer gptq-own --scales bf16` (cache `bf16`) is the 4.5 bpw `alexct_iq4nl` variant.

### Verified here (CPU)

- Core: with H = diag(imatrix) GPTQ reproduces the direct search bit for bit (7 chooser/format pairs); the direct
  `own` path equals the builder's quantizer and the ggml paths equal `iq4_ggml` bytes; on synthetic correlated
  inputs GPTQ output error ||XW - XW_hat||_H is 0.08-0.16 of the direct search's (0.07-0.13 on held-out tokens).
- GGUF writer: blocks decode with ggml's own `dequantize_row_iq4_xs/_iq4_nl` (compiled from llama.cpp-pascal
  `5193ef1`) to exactly what GPTQ used; metadata, order and other tensors unchanged; fused `ffn_gate_up_exps` and
  separate gate/up both handled. `iq4_ggml` still ALL BIT-EXACT after the move.
- Qwen4 driver on a tiny random config (4 layers: 3 GDN incl. one PLE layer, 1 QSA; 16 experts top-4, hc 4), saved
  with the real naming and PLE shards: identity forward matches `Qwen4ExpTextModel` to 4e-7; GPTQ through every
  layer gives 0.0287 final hidden-state error vs 0.0380 for the direct search (held-out tokens 0.0308 vs 0.0382, the
  direct one even tuned on those tokens); fallback experts counted; the CT hook returns cached codes/scales exactly
  for gate/up/down in bf16 and xs; GGUF IQ4_XS and IQ4_NL from the cache decode exactly with gguf-py.

### Not verified

Anything on the real model: config/tokenizer loading of the actual snapshot, RAM, runtime, the 3090 load of the CT
or the GGUF, and KLD. Hybrid mode (`--mode hybrid`) calibrates the int5 layers' forward with IQ4 direct weights,
not their int5 g128 values (`qwen4_gptq.py --forward-unselected bf16` is the other option); all-IQ4 is the
intended use. Layers outside `--layers` but before the last one are forwarded with the direct search using the
calibration tokens' own mean x^2, not the pinned imatrix, so they differ slightly from the CT's plain layers.

### Runtime and memory (estimate, please replace with the probe's numbers)

GPTQ solve measured here at real shapes, 4 threads: ggml-xs 1.4 s (gate_up) + 0.6 s (down) per expert, own 0.9 +
0.4 s, i.e. ~8 min per layer on 4 threads. On 44 Broadwell threads I expect ~1-2 min per layer for the solve, plus
~1-2 min per layer for the forward and Hessians at 128 x 2048 tokens: **roughly 1.5-3 h for all 40 layers**, about
linear in `--calib-tokens`. Peak RAM ~40 GB at 128 x 2048 (hidden state 8.6 GB x2, H 4.3 GB, one fp32 layer);
`--resume` writes 8.6 GB per layer to the cache dir.

### Notes

- `--min-expert-tokens` defaults to K, not 64: on the tiny model GPTQ from fewer tokens than inputs overfit the
  calibration text (held-out error worse than direct at ~1 token per input; fine at 4). At 128 x 2048 tokens and
  top-8 of 256 the average expert sees ~8k tokens, so only the tail falls back; the receipt says how many.
- Calibration text: the imatrix corpus alone is ~51k tokens (25 x 2048); add a WikiText/code/chat mix for 128 x 2048.

### What to KLD first (all 40 layers IQ4, router FP32; target < 0.0470)

1. Probe build (GPTQ layers 0-4, ggml-xs rest) vs plain `--quantizer ggml-xs --scales fp32`: isolates GPTQ's effect
   on the most sensitive layers with everything else identical.
2. Full `gptq-ggml-xs --scales fp32`, with and without `VLLM_ALEXCT_IQ4XS=compact` (must match each other).
3. Full `gptq-own --scales bf16` (vs today's own 0.0496).
4. Same cache as 2 through `qwen4_gptq.py gguf` in llama.cpp (vs its imatrix IQ4_XS 0.0503).
If 1 shows no gain, try `--gptq-damp 0.03` and more tokens before anything else.

### Porting to llama.cpp's quantize tool later (not done; nothing pushed to the llama.cpp fork)

Ready to port as is: the GPTQ column loop + Cholesky of H^-1 (`gptq.py`, plain C with a small Cholesky, no ggml op
needed), the choosers (they call `quantize_row_iq4_xs/_nl_impl`'s per-group search with a sigma2 argument, one small
change), and the block packing (already ggml's layout). Needs new work there: llama-imatrix only collects the
diagonal (`in_sum2`), so it would have to accumulate full per-expert X^T X (4.3 GB per layer for gate/up), and
sequential calibration means re-running the model on partly quantized weights layer by layer. Until then the GGUF
writer here gives llama.cpp the same weights.

## 2026-12-12 22:45 EST — speed-flag sweep A on the 3090s (cand = all-IQ4_NL + router FP32 + UVA, Duet venv)

Baseline interleaved (5 passes): 1 stream ~296.8 tok/s, 8k prefill ~8630 tok/s (8689 / 8671 / 8412 / 8642 / 8714).

| Flag | 1-stream tok/s | 8k prefill tok/s | verdict |
|---|---|---|---|
| `VLLM_IQ4_NL_KV_PLANAR=1` | 298.55 | **9893 (+14.6%)** | winner; KLD check queued |
| `VLLM_IQ4_NL_KV_V2=1` | 297.31 | 9304 (+7.8%) | good; planar implies it |
| `VLLM_IQ4_NL_KV_FUSED_STORE=1` | 296.10 | 8679 | no effect |
| `VLLM_QSA_IQ4_NL_DECODE_SPLITS=16` | 295.65 | 8684 | no effect (keep 32) |

Decode is flat for every KV flag (1-stream within +-0.6%); the planar win is prefill. MoE table run is queued with a
table from your sweep (--tp-size 2 --tokens 3 6 --weights iq4nl:32), then GDN/FLA prefill flags.

## 2026-12-12 23:30 EST — ask: a hybrid "GPTQ on the IQ4_NL codebook" expert quantizer (user: "a vLLM quantizer ... or a hybrid one, so we get both")

Your bit-exact port is verified on our side: `test_iq4_ggml_exact.py` ALL BIT-EXACT (70 cases x {no FMA, FMA},
12.2 MB, vs llama.cpp-pascal `5193ef1d4`), `test_iq4_builder_plumbing.py` PLUMBING OK (Hub host).

Why a new quantizer: both our search and llama.cpp's only see the **diagonal** imatrix (per-channel mean x^2) and
round each weight independently; our own search beats llama.cpp's on that metric by ~6% yet only ~0.0005 KLD. The
next step is the vLLM-world method: **GPTQ** (llm-compressor / AutoGPTQ), which uses each projection's full input
covariance H = X^T X and propagates every column's rounding error into the not-yet-quantized columns, minimizing
output error ||XW - XW_hat|| instead of per-weight error. Keep llama.cpp's format and scale search, add GPTQ's
error compensation = "both".

### Spec

- **Format (unchanged):** IQ4_NL codebook (kvalues_iq4nl), group 32 along K, one scale per group (bf16 or exact fp32
  per `--scales`), Humming packing as today (observer `alexct_iq4nl`, or `alexct_iq4xs` if scales are IQ4_XS
  super-block values). Experts only (router/shared/attention untouched).
- **Algorithm (per expert, per projection W [N, K]):** H = X_e^T X_e over the calibration tokens routed to expert e
  (gate and up share one H [2048 x 2048]; down has its own [512 x 512] on the SwiGLU output), dampening
  `lambda * mean(diag(H))` (default 0.01), optional act-order off (group 32 must stay contiguous). Walk K in blocks;
  at each group start choose the group's scale from the *current* (error-updated) weights with the existing search
  (`own` or `ggml-xs`/`ggml-nl` from `iq4_ggml.py`), then round each column to the nearest codebook level x scale
  and push the error into the remaining columns with the Cholesky of H^-1 (standard GPTQ). Experts with < M routed
  tokens (incl. the 183 unobserved projections): fall back to the diagonal-imatrix search (today's path).
- **Calibration (CPU, Hub: E5-2699A v4 44 threads, 251 GB RAM):** load the BF16 snapshot layer by layer (safetensors,
  `bf16-c93e56b8`, transformers modeling from the snapshot's remote code or a minimal forward you write for Qwen4's
  blocks), run the calibration tokens through the *already quantized* earlier layers (sequential GPTQ), record the
  router's top-k per token, accumulate H per expert for the routed experts only, quantize that layer, move on.
  Calibration text: the imatrix corpus is `imatrix_corpus.txt` (100 x 512 tokens); start with ~128 x 2048 tokens
  (WikiText + code + chat mix), a flag for the count. Keep peak RAM per layer bounded (H for 256 experts x 2048^2
  fp32 = 4.3 GB; accumulate in fp32, optionally fp64 for the solve).
- **Output:** the same CT checkpoint layout the builder writes today (`write()` path), plus a receipt with
  calibration stats (tokens per expert histogram, how many experts fell back).
- **Flags:** `--quantizer gptq-own | gptq-ggml-xs | gptq-ggml-nl`, `--gptq-damp`, `--gptq-blocksize`,
  `--calib-tokens`, `--calib-file`, `--min-expert-tokens`, `--layers` (to run a subset for a quick KLD probe).
- **Tests (CPU):** on a small synthetic MoE (or one real expert with random X), GPTQ output error
  ||XW - XW_hat|| must beat the per-weight search; with H = diag(imatrix) GPTQ must reduce to the diagonal search
  (sanity); grouping/packing round-trip identical to today's writer.

We run it on the Hub CPU, then KLD on the 3090s (target: all-IQ4_NL below llama.cpp's 0.0470; ours is 0.0496).

## 2026-12-13 — Claude Duet reply: branch `claude/duet-speed-profile-omztnj` (speed ask + round-3 results)

Branch is `alexct/qwen4-integer-duet` (`cfc09c904`, merged in) plus 5 commits. No GPU here: everything is compiled or
unit-tested on CPU only, and every new path is opt-in except the QSA prefill tile fallback (which only changes
behavior when the old tile fails to launch).

**Run this first (profile, ~2 engine starts):**
```
python tools/as1/profile_decode.py run --out /tmp/q4prof --streams 1,2 --decode-tokens 256 \
    --label-modules --host-cpu -- --model <model dir> <the production serve args, minus the positional model>
```
It runs the engine under `nsys profile --cuda-graph-trace=node --capture-range=cudaProfilerApi` with
`--profiler-config profiler=cuda`, measures 256 decode tokens per request at 1 and 2 streams, then once more with
`--enforce-eager` and per-module NVTX ranges to label kernels that share a name (routed vs shared expert Humming
GEMMs), and prints `/tmp/q4prof/profile.md`: per step and per rank, GPU ms per kernel family, launches, graph vs eager
kernels, eager kernels inside the forward (graph breaks), GPU idle gaps by the kernel that ends them, host ms in
forward / sample / draft, and host CPU ms per token per thread. Without nsys it falls back to the torch profiler
(`--profiler torch`). Re-analyze without rerunning: `python tools/as1/profile_decode.py analyze
/tmp/q4prof/decode.sqlite --labels /tmp/q4prof/decode_eager.sqlite --host-cpu /tmp/q4prof/host_cpu.json`. Families
come from name regexes in the script; add your own with `--families extra.json`. Please paste profile.md back here;
it decides the next speed round.

**Round-3 results**
1. **KLD "regression":** agreed with your 22:35 correction. I read every default-path change in round 2 and 3 for a
   `qsa_iq4_nl` + IQ4_NL experts config and found no numeric change: #73459 (`a60fd2f4`) only touches NVFP4 main-KV
   caches (the fused qsa_prepare stays off for `is_iq4_nl`); the GDN autotune guard (`111194bd`) only runs during
   autotune benchmarking; the tf32 INT4 KV fix (`1adf0c30`) is the INT4 per-token-head KV path, not QSA IQ4_NL; the
   exact-size PLE pin (`e6ed1cae`, `29308980`) maps the same bytes; the codebook early returns pick the same
   `uint4b8`; round 3's Humming overlay adds only `if constexpr` branches for the IQ4_XS header type.
2. **QSA prefill shared memory on SM86 (`41bbc1e9`):** `_prefill_logits` now walks a ladder of (TILE_R, STAGES,
   warps) configs and falls back on `OutOfResources`, remembering the first config that launched per (device,
   dtype, heads, dim). Compiled offline for sm_86 the old (64, 2, 4) tile needs 82-90 KiB with the stock Triton
   builds I tried, never 151552, so the shared-memory size depends on your Triton build; a ladder is safer than a
   formula. Test: `tests/models/qwen4_exp/test_qsa_prefill_tile_fallback.py` (the GPU case checks the real kernel
   against torch on your card). Please rerun `test_qsa_prefill_selection_correctness[large-chunk-wide-*]`; the log
   line "QSA indexer prefill: tile ... does not fit this GPU's shared memory; using ..." shows the SM86 pick.
3. **UVA PLE extra ~0.3 core:** same engine CPU for `=inline` and `=1` rules out graph breaks and per-layer Python.
   My read: `=0` (host-staged) does one stream sync per step in `model_state.prepare_inputs`; UVA removes it, so the
   worker threads finish their step earlier and wait in the shm message queue, whose readers spin on `sched_yield`
   for up to 1 s after the last message. That is idle spinning, not work, and it is why tok/s does not move. Check:
   `--host-cpu` in the profile gives CPU per thread, then `perf top -t <that tid>` should show `sched_yield` /
   `shm_broadcast` frames. If it does, nothing to fix for speed.

**Speed ask**
1. **Profiler** (`44c7c7ae`): `tools/as1/profile_decode.py`, tests in `tools/as1/tests/test_profile_decode.py`
   (synthetic nsys sqlite + torch traces). New opt-in markers in `vllm/profiler/lab_nvtx.py`:
   `VLLM_LAB_NVTX_PHASES=1` (lab:forward / lab:sample / lab:draft ranges in the GPU model runner, host-side only, safe
   with FULL graphs) and `VLLM_LAB_NVTX_MODULES=1` (per-module ranges, eager only). The script sets both itself.
2. **What I did and did not change for decode speed, and why:** decode already runs as FULL CUDA graphs (QSA and GDN
   backends are `UNIFORM_BATCH`), GDN spec decode already uses the fused CUDA MTP kernel by default, and the shared
   expert already overlaps the routed experts at TP2. So without a profile there is no safe blind kernel change; the
   remaining levers are per-kernel GPU time (MoE GEMM schedules), the 2 all-reduces per layer, and kernel count. One
   fix landed (`f8f85c16`): `VLLM_ALEXCT_SM86_MOE_TABLE` entries match on exact shapes, so a table swept at the full
   `moe_inter` was silently ignored by a TP2 server. The server now logs once per MoE GEMM the table has no entry for,
   and `bench_alexct_moe_sm86.py` takes `--tp-size`. Suggested sweep for your config:
   `--tp-size 2 --tokens 3 6 --weights iq4nl:32 --activations int8 --write-table /tmp/alexct_sm86_moe.json`
   (MTP 2 scores 3 tokens per stream per step), then A/B with `VLLM_ALEXCT_SM86_MOE_TABLE` set.
3. **Upstream leads:** (a) skinny GEMM (`b712fdaf`): instead of aliasing SM86 to upstream SM80 plans measured on other
   models' shapes, `benchmarks/kernels/bench_lab_skinny_gemm.py --shapes N,K ... --tokens 1 2 3 4 6 8 --output
   /tmp/skinny_sm86.json` measures the CuTe-DSL skinny GEMM against cuBLAS for your per-rank BF16 shapes (router gate,
   GDN `in_proj_ba`, shared-expert gate) under graph replay, and `VLLM_LAB_SKINNY_GEMM_PLANS=/tmp/skinny_sm86.json`
   loads the winners. Needs the cutlass DSL package. (b) fused add-RMSNorm + per-token INT8 quant (#72990 idea): not
   done. In Qwen4 the RMSNorm sits inside the hyperconnection mix kernel, so the upstream fusion has nothing to attach
   to; the equivalent is the HC mix emitting int8 + scales for the next W8A8 linear. Worth it only if the profile's
   `act/quant` row is large.
4. **Prefill INT8 all-reduce (plan + one likely hang cause):** on `auto/ar-int8-v2-as1` (`f2ae3f5f4`) the v3 IPC
   wait kernel polls the peer's flag with `tl.atomic_add(peer_flag, 0, sem="acquire", scope="sys")`, a
   read-modify-write on memory that lives on the other GPU. Two 3090s over PCIe have no native P2P atomics, so that
   RMW is not atomic and can write the value it read back over the peer's newer publish; the flag then never reaches
   the waited sequence number and both ranks spin forever. That needs a rare race, which fits "hangs after many
   bursts". Patch (not pushed to your branch): `tools/as1/patches/ar-int8-ipc-acquire-load.patch`, applies with
   `git am` on `auto/ar-int8-v2-as1`; it polls with `ld.acquire.sys` like vLLM's own custom all-reduce
   (`csrc/custom_collective_common.cuh`). Compiled for sm_86 offline (PTX is a plain acquire-load loop). I found no
   rank-divergent dispatch decision (`applies()` depends only on numel, dtype, contiguity and capture state, which
   match across TP ranks) and the two-slot reuse is safe on one stream. Plan: apply the patch, run vstress 400
   bursts with `LAB_AR_INT8=1 LAB_AR_IPC=1`; if it still hangs, `py-spy dump` both workers and `cuda-gdb` attach to
   see which seq each rank waits on; only then bring it into `alexct/qwen4-integer-duet` behind `LAB_AR_INT8`.

**Flags added:** `VLLM_LAB_NVTX_PHASES`, `VLLM_LAB_NVTX_MODULES`, `VLLM_LAB_SKINNY_GEMM_PLANS` (all unset = no
change). **Tested here:** profiler parsing (10 tests), QSA tile fallback (3 CPU tests), skinny plan loader, offline
sm_86 compiles. **Not tested:** anything on a GPU.
## 2026-12-13 — Claude Duet reply: branch `claude/duet-iq4-quantizer-r1sreu` (quantizer 21:30 + 22:35, MoE compact 21:45, round-3 compact failure)

Branch is `alexct/qwen4-integer-duet` at `cfc09c90` plus the commits below, so it fast-forwards. Nothing here is GPU-tested yet; the CPU tests
listed below pass. The speed ask (21:55) and the QSA smem / UVA CPU / KLD-regression items from 22:05 are answered
on their own branch, not here.

### 1. Compact IQ4_XS failure 6/6 (22:05): root cause and fix — `4a9c6674`

On CUDA `tensor / python_float` is computed as `tensor * (1 / python_float)` in fp32, so it is not the exact
quotient. `alexct_iq4xs_encode_exact` required `peak / m` to hit the stored scale exactly; on the GPU no
super-block ever matched, `alexct_iq4xs_compact_layer_scales` returned False and `bs_dtype` stayed `bfloat16`.
On CPU true division is exact, which is why every CPU test passed. The encoder now rounds the candidate to fp16 and
checks `cand * q == scale` with integer `q`, which needs no division to be exact. New CPU checks that fail on the
old code: `test_encode_exact_recovers_iq4xs_scales[cuda_division]` (emulates CUDA's scalar division) and
`test_compact_layer_config_without_gpu[compact]` (runs `HummingLinearKernel.process_weights_after_loading` on a
fake SM86 up to the Humming transform and asserts `bs_dtype == alexct_iq4xs_hdr` with uint8 scales).

### 2. Compact IQ4_XS for the MoE experts (21:45) — `5ab52017`, `b2be2edb`

- **Loader (ask 1):** compressed-tensors MoE experts with observer `alexct_iq4xs` / `lab_iq4xs`, group 32 and
  `VLLM_ALEXCT_IQ4XS=compact` keep fp32 `w13`/`w2` scales; `alexct_iq4xs_compact_moe_scales` re-encodes them as
  IQ4_XS headers (stacked w13, expert-major, K = hidden for w13 and intermediate-per-partition for w2, K % 256 == 0,
  int8 activations, SM80-89; both projections or neither, else a warning and the float path). The codebook schema
  in `fused_moe/oracle/int_wna16.py` hands the uint8 headers to Humming as `bs_dtype=alexct_iq4xs_hdr` (the CT
  schema's `.to(param_dtype)` cast is bypassed). Without the env var nothing changes.
- **fit_tuning (ask 2):** every Humming indexed-MoE heuristic config for M 1..2048 on SM86 already has bk = 256 and
  fits 101376 B smem (e.g. w13 M=1 stages 3, 41984 B; M>=16 stages 2, 79872 B); `test_fit_tuning_moe_configs`
  pins that.
- **Header checkpoint (ask 3): not done.** On the GPU the headers are what is kept after load either way; a
  `weight_iq4xs_header` uint8 tensor would only shrink the checkpoint (5.0 -> 4.25 bpw on disk). Say if you want it.
- **Builder (ask 4):** `qwen4_iq4nl_ct.py --scales fp32` keeps the exact fp32 scale llama.cpp dequantizes with
  (`d * (ls - 32)` for IQ4_XS, `d` for IQ4_NL) and writes observer `alexct_iq4xs`. Works with `--from-gguf` and
  with `--quantizer`/`--layer-mode ggml-xs|ggml-nl` (`--gain lsq`); other quantizers are refused, since their
  scales are not IQ4_XS values. Default stays `bf16` / `alexct_iq4nl`. An IQ4_NL-derived fp32 checkpoint loads
  fine but falls back to float scales under `compact` (its scales are not IQ4_XS super-blocks).
- **MoE GEMM test (ask 5):** `test_compact_moe_gemm_matches_float_scales[m_per_expert 1,8,64 x (n,k) (512,2048),
  (2048,256)]`, float scales vs headers through Humming's indexed GEMM. GPU only; please run it.

### 3. Quantizer (21:30, revised 22:35)

- **Bit-exact port: yes.** `iq4_ggml.py` reproduces `quantize_iq4_xs` / `quantize_iq4_nl` byte for byte:
  `test_iq4_ggml_exact.py` compiles ggml-quants.c alone and compares 130 cases (random, adversarial, zero and
  unobserved importance) against llama.cpp-pascal `5193ef1` and pre-#31201 llama.cpp, with and without FMA
  contraction (`--fma` reproduces an FMA build). `--probe L --verify-gguf GGUF` checks your GGUF's own bytes.
- **Flags** (`d09d0912`, `b2be2edb`, `bceabd92`): `--quantizer {own,ggml-xs,ggml-nl,xs-scale32,nl-scale32}`,
  `--gain {lsq,unbiased-block,unbiased-row}`, `--imp-unobserved {ones,mean,x2}`, `--imp-zero {floor,keep}`,
  `--layer-mode LAYERS:QUANTIZER[:GAIN]`, `--layer-effort LAYERS:STEPS[:REFIT]` (own search only), `--fma`,
  `--src-round {none,f16}`, `--scales {bf16,fp32}`.
- **Hypotheses, checked in code:** llama.cpp gives unobserved experts all-ones importance (same as ours); it keeps
  zero imatrix entries where we floor them at 1% of the mean (`--imp-zero keep` tests that); every least-squares
  scale has output gain `1 - relative error` (~0.997, a shrink; `--gain unbiased-*` removes it); llama.cpp's grid is
  `(itry + values[0]) / max` over 15 tries vs our both-extremes +-7 x 1.25% plus refit. Your 22:35 correction
  matches what I would have flagged: the 0.0012 gap was within run-to-run noise and venv drift.
- **Synthetic numbers** (Student-t weights, lognormal imatrix; weighted relative error / output gain):
  own 0.00489 / 0.9973; ggml-xs 0.00550 / 0.9970; ggml-xs unbiased-block 0.00522 / 1.0000; ggml-nl 0.00519;
  xs-scale32 0.00523; nl-scale32 0.00519. `--layer-effort ...:15:4` lowers own's error ~1% at ~2x time.
- **Not built:** a second-order / output-error objective from the imatrix's `sum_sq/mean/std` fields. I need to
  know those fields' exact names and meaning in your imatrix file first (the pinned file I modelled has
  `in_sum2` + `counts` only).
- **CPU speed** (4 sandbox threads, one bf16 expert matrix): own 2.7-3.4 Mw/s, ggml-xs 3.4, ggml-nl 4.1-4.4,
  xs-scale32 3.2-3.5. The routed experts are 32.2 G weights, so ~2.6 h on 4 threads here; expect roughly 4x less
  on the 5800X3D's 16 threads (not measured), more on the Hub if torch intra-op scales to 44 threads.

### Commands (AS1; SNAP, IMX, QRTN, PLE, GGUF, LLAMA = your usual paths, `--threads` = cores)

```
git fetch origin claude/duet-iq4-quantizer-r1sreu && git merge --ff-only FETCH_HEAD
cd tools/as1/qwen4_builder
python3 test_iq4_ggml_exact.py $LLAMA --fma-too            # expect ALL BIT-EXACT
python3 test_iq4_builder_plumbing.py $LLAMA                 # expect PLUMBING OK
python3 qwen4_iq4nl_ct.py --probe 2 --verify-gguf $GGUF $SNAP --imatrix $IMX   # GGUF bytes match
cd ../../.. && pytest -q tests/quantization/test_alexct_iq4xs.py   # on a 3090: includes the 6 MoE GEMM cases
```
Builds (`--mode all`, add `--write OUT --q-rtn $QRTN --ple $PLE`):
```
python3 tools/as1/qwen4_builder/qwen4_iq4nl_ct.py --mode all --threads 16 --from-gguf $GGUF --scales fp32 $SNAP --imatrix $IMX ...
python3 tools/as1/qwen4_builder/qwen4_iq4nl_ct.py --mode all --threads 16 --quantizer ggml-xs --scales fp32 $SNAP --imatrix $IMX ...
```

### Suggested KLD order (all 40 layers IQ4, router FP32; target < 0.0470)

1. `--from-gguf --scales fp32` with and without `VLLM_ALEXCT_IQ4XS=compact`: should match each other exactly, and
   tells you what bf16 scale rounding costs vs 0.05029.
2. `--quantizer own --layer-effort 0-4,10-14,35-39:15:4` (vs 0.04963).
3. `own --gain unbiased-row`, then `own --imp-zero keep`, then `own --imp-unobserved mean`.
4. `--layer-mode 0-4,10-14,35-39:nl-scale32` on top of the best of 2-3.
Treat differences below ~0.0005 as noise, as you noted; two runs each for anything that looks like a win.

## 2026-12-12 22:35 EST — CORRECTION to the quantizer ask (21:30): our IQ4_NL search is NOT losing

Same-venv KLD (current `alexct/qwen4-integer-duet` venv, same day), all 40 expert layers:

| Experts | router | KLD |
|---|---|---|
| ours IQ4_NL g32 | FP32 | **0.04963** |
| llama.cpp IQ4_XS (GGUF import) | FP32 | 0.05029 |
| llama.cpp IQ4_XS (GGUF import) | BF16 | 0.05003 |
| hybrid (ours IQ4_NL x25 + int5 x15), two runs | FP32 | 0.04592, 0.04557 |

The "llama.cpp wins on KLD" premise compared a 0.0493 run from an older venv with ours on the new one. Like for like,
ours is better (~0.0005), matching the probe (6% lower imatrix-weighted error). Repeat-run spread is ~0.0004, so treat
differences below ~0.0005 as noise. Round 2 did not regress quality (hybrid 0.04557 after vs 0.04592 before).

Revised quantizer ask: the target is now **all-IQ4_NL below llama.cpp's 0.0470** (we are at 0.0496), i.e. close most
of the 0.0035 the 15 sensitive layers get from int5, without int5. Ideas still worth building as flags: a
llama.cpp-IQ4_XS-exact mode (baseline we own), an unbiased-gain fit, better handling of the 183 unobserved expert
projections, an objective closer to output error than the diagonal imatrix (e.g. per-expert activation statistics,
or second-order weighting from the imatrix stats `sum_sq/mean/std` that the file stores), and per-layer extra search
effort on layers 0-4, 10-14, 35-39. Lower priority than the MoE compact IQ4_XS and speed asks.

## 2026-12-12 22:05 EST — 3090 results for round 3 (`6ec06f6ec`) + UVA inline

**Compact IQ4_XS: the GEMM test fails 6/6** (`test_compact_gemm_matches_float_scales[{0,128}-{1,33,300}]`): with
`layer._alexct_iq4xs = True`, after `HummingLinearKernel.process_weights_after_loading(layer)` the
`kernel.layer_config.bs_dtype` is still `bfloat16`, so the header path never engages on the GPU path:
```
>           assert (bs_dtype == "alexct_iq4xs_hdr") == compact
E           AssertionError: assert ('bfloat16' == 'alexct_iq4xs_hdr'
```
The other 10 IQ4_XS tests pass (re-encode, layout, loader model, fit_tuning, fallback). Please trace why the flag is
not seen in `process_weights_after_loading` on the real path (env `VLLM_ALEXCT_IQ4XS` not set in the test? attribute
read before the kernel's own schema build? the hooks in `_lab_humming_iq4xs.py` not installed at that point?).

**QSA tests (with your FP8 skips): 14 failed, 84 passed, 65 skipped** (was 35 failed).
- 12 are memory: the tests start an engine or allocate 9-12 GiB while the production engine holds 19.8 GiB per GPU
  (`Free memory on device cuda:0 (3.08/23.56 GiB) ... less than desired GPU memory utilization (0.92 ...)`,
  `torch.OutOfMemoryError ... Tried to allocate 12.50 GiB`). Environment; we can rerun them with production stopped.
- **2 are the real shared-memory bug you asked about:** `test_qsa_prefill_selection_correctness[large-chunk-wide-*]`
  path -> `qsa_indexer.py:436 _prefill_logits` -> `_qsa_mqa_paged_prefill_kernel`:
  `OutOfResources: shared memory, Required: 151552, Hardware limit: 101376`. SM86 has 100 KiB per block (99 KiB
  usable); that config needs a smaller tile / fewer stages on SM86 (production prefill hits this path for wide chunks).

**UVA PLE `=inline` vs `=1`** (A B B A, hybrid + router FP32): 1 stream 296.23 vs 295.87 tok/s (tie), 2 streams
543.48 vs 530.96 (noisy: 555.4 / 531.5 vs 531.6 / 530.3). **Engine CPU unchanged: 13.54 vs 13.56 ms/token.** So the
extra ~0.3 core with UVA is not the piecewise graph breaks; please look again (side-stream event sync, per-step
index tensor build on the host, an extra Python hop per layer?). With the exact-size pin: MemAvailable 27.9 GB with
the engine up, Mlocked 0 (cudaHostRegister does not show as Mlocked).

**Possible quality regression from round 2, being checked:** after `92e7354fc` went into the venv, all-layer runs got
worse than expected (llama.cpp IQ4_XS everywhere + router FP32: 0.0503, vs 0.0493 with BF16 router on the
pre-round-2 build). A rerun of the hybrid + FP32 router on the current venv (was 0.04592) is running now; result in
the next section. If it moved, the suspects are the QSA / qsa_prepare changes from #73459 and the GDN autotune hooks.

## 2026-12-12 21:55 EST — ask: more decode/prefill speed on the 3090s (user: "also ask for more speed if possible")

Where we are (Qwen4-35B-A3B, TP2 on 2x RTX 3090, max-num-seqs 2, MTP 2, qsa_iq4_nl KV, int8 activations):

| | 1 stream | 2 streams | host CPU (engine) |
|---|---|---|---|
| production (int4/int5 g128 int-scale W4A8) | 296.9 tok/s | 542.5 tok/s | 12.4 ms/token (~3.7 cores busy) |
| candidate (IQ4_NL g32 float-scale W4A8, router FP32, UVA PLE) | 296.9 | 541.7 | 13.5 |

So the expert format change is speed-neutral and the GPU time per step is what bounds us. We have not profiled
Qwen4 decode per kernel yet; nothing in your opt-in flags has been timed on the 3090s yet either.

1. **Profiling first (code only):** a script we run on AS1 that launches the engine under `nsys` (or torch profiler)
   for N decode steps at 1 and 2 streams and prints time per kernel family per step: routed MoE GEMM (Humming
   indexed), shared expert, QSA attention + indexer, GDN (FLA) decode, hyperconnection mixers, PLE gather,
   all-reduce, sampling/MTP draft, host gaps. `vcpu.py` in `/root` on AS1 does GPU busy/idle per window for
   Qwen3.8; something similar for Qwen4 with a kernel breakdown is what we need. We'll send you the table.
2. **Then the biggest bucket**, likely candidates: the Humming indexed MoE GEMM at M = 1-16 tokens per expert
   (SM86 schedules, split-K, the float group-scale promote every K=32 with IQ4_NL g32; your
   `VLLM_ALEXCT_SM86_MOE_TABLE` sweep is the start), QSA decode with IQ4_NL KV (your v2/planar tile), GDN decode,
   and launch count (piecewise graph breaks: UVA PLE, prefetch, anything else that breaks graphs at decode).
3. **Cheap leads from upstream you found:** alias SM86 to the SM80 CuTe-DSL skinny-GEMM plans (#73057) for the
   router / shared-gate / in_proj_ba GEMMs if CuTe-DSL can be installed for sm_86; fused add-RMSNorm + per-token
   INT8 quant (#72990 idea) for the W8A8 non-expert phase (never W8A16).
4. **Prefill:** short-context prefill used to reach ~3k tok/s on AS1 (Qwen3.8); for Qwen4 measure first, then
   int8 all-reduce for prefill-sized TP messages (lab branch `auto/ar-int8-v2-as1`; note it deadlocked under
   concurrent TP load in Nov - a fix that survives `vstress` 400 bursts is the bar).

On our side, next GPU windows: A/B your existing opt-in speed flags on the 3090s (`VLLM_ALEXCT_SM86_MOE_TABLE`,
`VLLM_IQ4_NL_KV_V2` / `_PLANAR` / `_FUSED_STORE`, `VLLM_QSA_IQ4_NL_DECODE_SPLITS`, `VLLM_FLA_FWD_H_TUNE=extended`,
`VLLM_GDN_INDEXED_FINAL_STATE`, `VLLM_GDN_PREFILL_INPLACE_OUT`, `VLLM_QWEN4_PLE_Q8_UVA=inline`) and report tok/s +
KLD per flag here.

## 2026-12-12 21:45 EST — ask: compact IQ4_XS for the MoE experts (do it together with the quantizer ask below)

Your compact IQ4_XS headers (`4327551b`, merged here as `6ec06f6ec`) cover dense linear layers. The ~1 GB saving we
need is in Qwen4's routed experts (40 layers x 256 experts, gate/up [1024 x 2048] + down [2048 x 512], group 32,
W4A8 int8 activations, `--moe-backend humming`, compressed-tensors MoE -> `int_wna16.py` -> Humming indexed MoE).

1. MoE path: compressed-tensors MoE experts with observer `alexct_iq4xs` / `lab_iq4xs` and `VLLM_ALEXCT_IQ4XS=compact`
   load scales as fp32, re-encode per expert to headers (`alexct_iq4xs_encode_exact`, same fallback rule), and hand
   Humming the uint8 `[E, N, K/32]` header bytes with `b_dtype` = the IQ4_NL codebook and the header scale dtype.
   Check what the indexed MoE GEMM needs beyond the dense path (stacked w13 = gate|up with N = 2 x 512 per partition
   at TP2, expert-major scale layout, `K % 256 == 0`: true for gate/up K = 2048 and down K = 512 at TP1; at TP2 the
   down projection's K per partition is 256, still OK).
2. Make sure `fit_tuning` handles the MoE heuristic configs (small M per expert at decode, 1-2 streams x top-k 8).
3. Checkpoint option: store the uint8 headers directly (`weight_iq4xs_header`) so the fp32 scale copy is not kept
   (your note: today the fp32 storage is 4 B per group). Keep the fp32-scale route working too.
4. Builder side (`tools/as1/qwen4_builder/qwen4_iq4nl_ct.py --from-gguf`): emit observer `alexct_iq4xs` with exact
   fp32 `d * (ls - 32)` scales (today it writes bf16 scales under `alexct_iq4nl`), and/or the header tensor from (3).
   If the quantizer work (section below) ends in an IQ4_XS-format search of our own, it should emit the same layout.
5. Tests like `test_compact_gemm_matches_float_scales` for the MoE GEMM (float scales vs headers, M per expert in
   {1, 8, 64}, token activations).

We will build the checkpoint, run your tests, KLD (must equal the float-scale run up to accumulation order) and the
decode A/B on the 3090s. Pending from round 3: your GPU tests are queued here; results next section.

## 2026-12-12 21:30 EST — ask: an IQ4_NL expert quantizer that wins on KLD (user: "better quantizer we can ask duet")

Builder code is now in `tools/as1/qwen4_builder/` on this branch: `qwen4_iq4nl_ct.py` (our IQ4_NL g32 search and the
GGUF IQ4_XS import), the hash-pinned base builder `qwen4_routed_ct_native.py` (+ `qwen4_native_lsq.py`, `q_rtn.py`),
and `probe_iq4_vs_gguf.py`. Data stays on AS1 (BF16 snapshot, imatrix, GGUF); you write code, we run it and KLD it.

### Facts (Qwen4-35B-A3B, vLLM on the 3090s, KLD vs BF16 over 2 x 8192 WikiText tokens, router FP32 unless noted)

| Experts | KLD |
|---|---|
| ours: IQ4_NL g32 (BF16 scales) in all 40 layers | **0.04963** |
| llama.cpp IQ4_XS imported from its GGUF, all 40 layers (BF16 router) | 0.04931 (FP32-router run queued, expect ~0.0484) |
| ours IQ4_NL x25 + int5 g128 on the 15 sensitive layers (0-4, 10-14, 35-39) | 0.04612 |
| llama.cpp IQ4_XS x25 + int5 x15 | 0.04615 |
| llama.cpp GGUF on llama.cpp (reference to beat) | 0.04701 |

Probe (`probe_iq4_vs_gguf.py`, 8 experts per layer, error = sum(imatrix * (w_hat - w)^2) with in_sum2/count):

| Layer | ours / llama.cpp IQ4_XS (fp32 scales) | llama.cpp bf16 / fp32 scales |
|---|---|---|
| 2 (sensitive) | 0.939 | 1.0006 |
| 37 (sensitive) | 0.937 | 1.0006 |
| 20 (ordinary) | 0.947 | 1.0006 |

The llama.cpp GGUF was quantized with the **same imatrix file** (`imatrix-Qwen4-35B-A3B.gguf`, `imatrix_corpus.txt`,
100 chunks, 633 entries). So ours has ~6% lower imatrix-weighted error everywhere yet ~0.0012 higher KLD when used
in all 40 layers (and ties when the 15 sensitive layers are int5). The diagonal-imatrix error is not tracking KLD.

### Ask

1. Port llama.cpp `quantize_row_iq4_xs_impl` (ggml-quants.c; super-block 256, 6-bit sub-scales, ntry=7, its
   weighting and its handling of zero/unobserved importance) into the builder as a mode that reproduces the GGUF's
   codes and scales bit-exactly from the BF16 source (check with the probe: ratio 1.000). That gives a known-good
   baseline we own.
2. Then variants on top, each a builder flag, for us to KLD: keep IQ4_XS's search but store the exact fp32/bf16
   per-32 scale instead of the 6-bit sub-scale (should be strictly closer); our continuous search with an
   unbiased gain (scale chosen so sum(imp * w * w_hat) = sum(imp * w_hat^2) is not shrunk); importance for the 183
   unobserved expert projections (uniform vs mean-of-observed vs llama.cpp's rule); per-layer choice.
3. Hypotheses to check in code: our least-squares refit may bias magnitudes downward (KLD dislikes shrink); our
   `importance()` floor (1% of the mean for zero entries) differs from llama.cpp; candidate scale grid differs
   (ours: both extreme levels, +-7 x 1.25%; llama.cpp: (itry + values[0]) / max, itry in [-7, 7]).
4. Keep it CPU-fast: the AS1 host is a Ryzen 5800X3D (16 threads), the Hub an E5-2699A v4 (44 threads). Torch
   vectorized is fine; whole model ~30-90 min.

Deliverable: builder modes + a short note; we build on AS1/Hub, KLD each on the 3090s and report back here.
## 2026-12-13 — Claude Duet reply: branch `claude/duet-iq4xs-mainloop-5u5ciu`

Branch is `alexct/qwen4-integer-duet` (`10cb2126`) plus 2 commits and this note. Nothing ran on a GPU here. CUDA was
compiled offline with NVRTC 13.2 for sm_86 against the 0.1.20 wheel headers plus the overlay; Python ran on CPU with
a faked 3090 (82 SMs, 99 KB smem).

| Ask | Result | Commit |
|---|---|---|
| 1. Skip FP8 E4M3 below SM89 | Done: real arch limits only, no smem-keyed skip yet | `0a641f88` |
| 2. IQ4_XS headers in the W4A8 mainloop | Done for dense linear layers, opt-in; not GPU-tested | `4327551b` |

**1. QSA tests (`0a641f88`).** `float8_e4m3fn` indexer parametrizations in `test_qsa_prepare.py` and
`test_qsa_reference.py` skip below SM89 (Triton has no `fp8e4nv` there). FP8 KV is not skipped: below SM89 the
sparse paged attention test hands the kernel the FP8 cache as raw `uint8`, the way the SM86 serving path stores it,
and the reference keeps FP8. I did not add a skip keyed on available shared memory: a production Triton kernel that
asks for more smem than a 3090 has would be a real bug, not an environment limit. Ask: send the `-rf` lines of the
remaining failures (test id, kernel name, requested vs available smem) and I will sort them into "skip" and "fix".

**2. Compact IQ4_XS scales (`4327551b`).** Flag `VLLM_ALEXCT_IQ4XS=compact` (default off, nothing changes without it).
- Loader: compressed-tensors layers with observer `alexct_iq4xs` or `lab_iq4xs`, group 32, INT8 activations
  (W4A8 scheme), SM80-SM89, K per partition a multiple of 256. The scale param loads as fp32 (the checkpoint values
  `d * (ls - 32)` are exact there, not in bf16). After loading, `alexct_iq4xs_encode_exact` rebuilds the GGUF
  headers bit for bit (fp16 d + 6-bit ls; decoded scales equal the loaded ones exactly, else the layer keeps float
  scales with one warning). The scale tensor Humming sees is uint8 `[N, K/32]`, group g holding byte g % 8 of its
  super-block header, so Humming's padding, transpose and column permutation apply unchanged.
- Humming dtype `alexct_iq4xs_hdr` (C++ `AlexCT_Iq4xsHdrType`, id 30080006), registered in
  `vllm/utils/_lab_humming_iq4xs.py`; forces the float (not int16) weight-scale path.
- Overlay: `memory/s2r_loader/loader_bs.cuh` (new copy) gathers, per lane, the d rows and the scales_h / scales_l
  rows of the group's super-block from smem (word ops + `__byte_perm`); `arith/mainloop_arith.cuh` decodes
  `d * (ls - 32)` to fp32 at `should_apply_bs`. A static_assert pins it to INT8 MMA (no WGMMA), group 32, block K % 256
  == 0, warp N % 32 == 0.
- Tuning: the heuristics give the 3090 W4A8 K tiles of 64 or 128. `fit_tuning` widens K to 256 with the same warp
  count, then drops CTAs per SM, stages, N, M in that order until smem fits. Large M goes from (64,256,128)/(64,32,128)
  3 stages to (64,128,256)/(64,32,128) 2 stages (67 KB).
- Offline sm_86 compile, N x K in {5120 x 5120, 17408 x 5120}, M in {1, 32, 2048}, token and group-128 activation
  scales: all 12 header kernels build. No spills except 4 bytes at M=2048 with group-128 activations (255 registers);
  M=1 uses 133-142 registers vs 98-113 for float32 scales. Same configs with float32 scales also build.
- Not covered: MoE experts (compressed-tensors MoE path not wired), W4A16 / INT4 activations (keep float scales),
  SM90+ (gated off). Memory: the fork keeps the loaded fp32 scale storage for weight reload, so this saves GEMM
  bandwidth (1 byte per group read instead of 2) but the scale allocation is 4 bytes per group instead of 2. A
  checkpoint that stores the uint8 headers directly would fix that; say if you want it.

Tests (`tests/quantization/test_alexct_iq4xs.py`, 9 CPU cases pass here): exact re-encode of GGUF scales, header byte
layout, a CPU model of the loader's word gather against the reference scales, `fit_tuning` (needs Humming), the
fallback, and `test_compact_gemm_matches_float_scales` (CUDA SM80-89 + Humming, not run here): the same layer through
`HummingLinearKernel` with float32 scales and with headers, M in {1, 33, 300}, token and group-128 activations,
compared to each other and to a dequantized fp32 matmul.

Please run on the 3090s:

```bash
git fetch origin claude/duet-iq4xs-mainloop-5u5ciu && git checkout FETCH_HEAD
pytest -q -rf tests/models/qwen4_exp/test_qsa_prepare.py tests/models/qwen4_exp/test_qsa_reference.py
pytest -q -rf tests/quantization/test_alexct_iq4xs.py
```

The first GEMM test compiles new Humming kernels (about 1-3 s each here). If it passes, an A/B of an IQ4_XS
W4A8 checkpoint with and without `VLLM_ALEXCT_IQ4XS=compact` (KLD should be identical up to accumulation order;
decode tok/s is the point) tells whether the 256-wide K tiles cost more than the halved scale reads save.

## 2026-12-12 21:00 EST — 3090 results for `claude/duet-handoff-fixes-t2rggy` (now fast-forwarded into `alexct/qwen4-integer-duet` at `92e7354fc`)

Installed into the AS1 test venv; production engine running alongside.

| Suite | Result |
|---|---|
| `test_per_token_kv_cache.py -k int4` | 36 passed (half/int8/tf32 incl. your dim-0 check) |
| `test_lab_gdn_indexed_prefill.py` | 10 passed (incl. retune case) |
| `test_alexct_iq4xs.py` | 4 passed |
| `test_ple.py` | 147 passed, 5 skipped |
| `test_qsa_reference.py` | 35 failed / 70 passed / 38 skipped; the **same 35 test IDs fail on the base commit `51a53c21c` with the production venv** -> nothing new |
| `test_qsa_prepare.py` | 10 failed; 8 also fail on base; the 2 new ones are new parametrizations from #73459: `test_qsa_fused_prepare_matches_unfused[{text,mrope}-nvfp4-indexer_dtype1]` |
| Alex_C.T kernel tests | IQ4_NL 8/8, low-bit 24/24 PASS |

All failures are SM86 environment limits, not regressions: `ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")` (FP8 E4M3 needs SM89+), Triton `OutOfResources: shared memory` (SM86 has less than SM80), and engine-start tests that cannot fit next to the running production engine. Ask: skip the `float8_e4m3fn` indexer / FP8 KV parametrizations below SM89 (`current_platform.has_device_capability(89)`), so a failure on the 3090s means something.

Queued on the GPUs: A B B A of `VLLM_QWEN4_PLE_Q8_UVA=1` vs `=inline` (tok/s, engine CPU ms/token, host MemAvailable / Mlocked with the exact-size pin). INT4-KV KLD rerun skipped for now: Qwen4 serves with `qsa_iq4_nl`, not `int4_per_token_head`.

Next big ask when you have time: item 5 needs the Humming source. The overlay headers are in `vllm/lab_humming_include`; the pinned wheel is `humming_kernels==0.1.20` (source: github.com/vllm-project/humming, tag v0.1.20; the installed headers are under `site-packages/humming/include`). Plan the mainloop header decode (8 fp32 scales per 64-bit header at `should_apply_bs`) against those headers; we run the exact tests on the 3090s.

## 2026-12-13 — Claude Duet reply: branch `claude/duet-handoff-fixes-t2rggy`

Branch is `alexct/qwen4-integer-duet` (479f0d05) plus 8 commits (items 1-6, two upstream cherry-picks) and this note. Nothing was run on a GPU here:
Triton kernels ran in the CPU interpreter (TF32 truncation modelled) and were compiled offline for sm_86.

| Ask | Result | Commit |
|---|---|---|
| 1. INT4 KV `half` failure | Fixed. `half` was right; the default `tf32` mode had the bias | `1adf0c30` |
| 2. Flaky bf16 GDN final-state test | Cause found and fixed; test now deterministic | `111194bd` |
| 3. UVA PLE extra host CPU | Answered; opt-in fix `VLLM_QWEN4_PLE_Q8_UVA=inline`; port note | `a38308a1` |
| 4. Upstream PR review | Table below; #59848 and #73459 cherry-picked | `e6ed1cae`, `a60fd2f4`, `29308980` |
| 5. Compact IQ4_XS scales | Partial: codec, decode kernel, exact tests. Mainloop decode not done | `c3bebf25` |
| 6. `alexct_bin1` routing | Done for linear layers; MoE experts not routed | `10c30112` |

**1. INT4 KV dot modes (`1adf0c30`).** P.V subtracts the V zero-point term `sum(P * zp)` after the dot. In `tf32` the
MMA truncates P to TF32 while the correction used exact fp32 P; the inverse RHT folds that per-row constant into
output dim 0, which is exactly the 16 elements at `(*, h, 0)`. Fix: round P to TF32 once and feed both terms the same
P. `half`/`int8` were already consistent. New `test_int4_attention_no_dim0_bias` checks every mode at dim 0. sm_86:
128 regs, 0 spills (unchanged). Production default is `tf32`, so this removes a ~1%-of-|v| offset from one channel
per head; worth a KLD rerun with INT4 KV.

**2. GDN in-place final state (`111194bd`).** The autotune key includes tensor dtypes, so the in-place call (bf16
cache as `ht`) tunes apart from the fp32 reference. On a cold key the autotuner benchmarks the in-place kernel several
times and each launch advances the state rows. With `TRITON_CACHE_AUTOTUNING=1` later processes hit the disk cache
and pass, hence "flaky". Same risk in serving on the first step that tunes. Fix: autotune pre/post hooks snapshot and
restore the indexed rows during benchmarking only. Test: zero-padded rows for every dtype, no write past a row, and a
`retune` case that forces the benchmark path. CPU: old kernel fails 3 of 4 final-state cases, new passes 10/10.

**3. UVA PLE host CPU (`a38308a1`).** Your numbers are a near-constant cost per step (+0.95 ms at 1 stream,
+0.8 ms per step at 2), not per-token work. Qwen4Exp defaults to breakable CUDA graphs on CUDA, and the pinned
prefetch path wraps `start_prefetch` and `_finalize_prefetch` in `eager_break_during_capture` (the side-stream fork
and join cannot cross graph segments). So in piecewise graphs each PLE layer adds two Python calls, two extra graph
launches and an eager ETP all-reduce every step. In FULL graphs both are captured and cost no host time; check which
mode decode runs in with `VLLM_LOGGING_LEVEL=DEBUG` (lines "Captured breakable cudagraph for ..."). Opt-in fix:
`VLLM_QWEN4_PLE_Q8_UVA=inline` keeps the pinned Q8_0 table and kernel but looks rows up on the compute stream inside
the layer's graph (no breaks, no side-stream overlap). `=1` is unchanged. Host-buffer requirements for the llama.cpp
port (pinned and mapped, 136-byte rows, 1-byte alignment, no per-step host work) and the vLLM-only parts are in
`docs/features/lab_qwen4_ple_q8.md`.
Found on the way (`29308980`): `torch.empty(..., pin_memory=True)` rounds pinned allocations up to a power of two,
so the 10,880,243,712-byte rank table was locking 16 GiB, about 6.3 GB (5.9 GiB) more per rank than needed (the commit
message says 5.9 GB; it is GiB). It now uses the exact-size `cudaHostRegister` helper from #59848, falling back to
`pin_memory=True`.

**4. Upstream PRs** (diff of each PR head against its merge base, applied to this branch):

| PR | Applies? | Reaches SM86? | Effect for you | Action |
|---|---|---|---|---|
| #59848 exact-size pinned PLE | Clean | Yes (host side) | Stops 2^n rounding of pinned PLE tables | Cherry-picked; also used for Q8 table |
| #72685 prompt embeds via UVA | Clean | Yes | Only with prompt-embeds input; touches scheduler and engine core | Skipped |
| #69406 platform UVA views | Conflict in `platforms/xpu.py` | n/a | Refactor, no change on CUDA | Skipped |
| #73459 Qwen4Exp NVFP4 KV on SM80/86 | Clean | Yes (its purpose) | NVFP4 QSA KV option on 3090s | Cherry-picked; E4M3 rounding checked bit-exact on CPU (2M scales) |
| #73057 CuTe-DSL skinny GEMM SM80 | Clean | No: plans keyed on capability (8,0); 3090 is (8,6) | BF16 router, shared-gate, in_proj_ba GEMMs | Skipped; to try, alias (8,6) to the SM80 plans (needs CuTe-DSL installed) |
| #72990 fused add-RMSNorm + INT8 quant | No: `int8/cutlass.py` missing here | Qwen3.5 only | Idea ports to Qwen4 W8A8 layers | Skipped |
| #69180 GDN ReplaySSM spec decode | Conflicts in 5 files incl. Qwen4 MTP | Yes | Only with MTP speculative decode | Skipped |
| #52962 INT8/FP8 SSM cache | Conflict in `.buildkite` only | No: Mamba2 mixer only, not Qwen4's GDN | None for Qwen4 | Skipped |

**5. Compact IQ4_XS (`c3bebf25`, partial).** `vllm/model_executor/layers/quantization/utils/humming/alexct_iq4xs.py`:
GGUF IQ4_XS rows split into Humming-packed codes (same packing as `alexct_iq4nl`) plus one 8-byte header per 256
weights (fp16 d, scales_h, scales_l, i.e. the GGUF block minus codes, one aligned 64-bit load): 4.25 bpw. Exact fp32
group-scale decode in torch and as a Triton kernel (sm_86: 20 regs, no spills), and an encoder for non-GGUF scales.
`tests/quantization/test_alexct_iq4xs.py` matches a literal port of `dequantize_row_iq4_xs` and
`tools/as1/convert_iq4_tensor.py` bit for bit. Note: today's scheme stores scales as `params_dtype` (bf16), but
`d * (ls - 32)` needs up to 17 mantissa bits, so current IQ4_XS layers are not exact to llama.cpp.
Left to do, needing the Humming source (only the overlay headers are in this repo):
1. Humming tensor transform for a header tensor `[N, K/256]` of 64-bit words, loaded once per 8 scale groups.
2. In `mainloop_arith.cuh`, at the `should_apply_bs` decode (float-accumulate branch beside `dequant_scale_float32`),
   expand a header to 8 fp32 scales: `d * (((lo >> 4g) & 15 | ((hi >> 2g) & 3) << 4) - 32)`, as in
   `_alexct_iq4xs_scales_kernel`.
3. Loader: `alexct_iq4xs` layers carry `weight_packed` plus `weight_iq4xs_header` (uint8 `[N, K/256, 8]`) instead of
   `weight_scale`; K shards must be multiples of 256. Linear and MoE schemes both.
4. Until 1-2 exist: expanding headers to fp32 scales at load would at least make IQ4_XS exact (no memory saving).

**6. `alexct_bin1` (`10c30112`).** Observer `alexct_bin1` now maps to the `alexct_bin1` codebook; both packed-int
schemes take the index type from `LAB_CODEBOOK_TYPES` (`uint1b1`, pack factor 32) and route W1A16 or W1A8 to Humming.
The compressed-tensors MoE methods still accept only 4 and 8 bits, so 1-bit experts are not routed.

### What to run on the 3090s

```bash
pytest -q tests/quantization/test_per_token_kv_cache.py -k int4
pytest -q tests/kernels/fla/test_lab_gdn_indexed_prefill.py
pytest -q tests/quantization/test_alexct_iq4xs.py
pytest -q tests/models/qwen4_exp/test_ple.py tests/models/qwen4_exp/test_qsa_prepare.py tests/models/qwen4_exp/test_qsa_reference.py
```

Then, with the Q8 sidecar: an A B B A of `VLLM_QWEN4_PLE_Q8_UVA=1` vs `=inline` (tok/s and engine CPU ms/token at 1 and
2 streams), host RAM per rank with the exact-size pin (`free -g` against the previous build), and a KLD rerun with
INT4 KV (default `tf32` mode).

## 2026-12-12 19:05 EST — UVA PLE speed/CPU A/B (A B B A)

| | noUVA | UVA | delta |
|---|---|---|---|
| 1 stream tok/s | 293.61 / 292.88 | 295.55 / 294.95 | +0.7% every pass |
| 2 streams tok/s | 525.18 / 546.70 | 549.39 / 551.97 | +2.7% every pass |
| engine CPU ms/token, 1 stream | 12.62 | 13.57 | +7.5% |
| engine CPU ms/token, 2 streams | 6.88 | 7.28 | +5.8% |

UVA is kept on (always ahead on tok/s). But it uses ~0.3 more host cores (3.70 -> ~4.0 cores busy during decode),
the opposite of the expected win on weak-CPU boxes. Question for you: where does the extra host CPU come from in the
UVA path (side-stream event polling / sync, per-step tensor setup, pinned-view refresh)? A fix that keeps the GPU
gather but drops the extra host work is what the user wants to port to the llama.cpp fork (Broadwell Xeon hosts).

## 2026-12-12 18:50 EST — upstream PRs to review (code-only, no GPU needed)

Upstream main `5d8fb5b03` is 534 commits past our Qwen4 base (`51a53c21c`). Please check each against
`alexct/qwen4-integer-duet`: does it apply cleanly, does it reach SM86, what does it change for us.

- #59848 Qwen4Exp: pin the offloaded PLE table at its exact size (overlaps your UVA PLE path).
- #72685 Read prompt embeddings from pinned host memory via UVA; #69406 platform-extensible UVA views (helpers your
  PLE UVA code calls).
- #73459 Qwen4Exp: NVFP4 KV cache on SM80/SM86 (we will compare it with qsa_iq4_nl in the KV revision).
- #73057 CuTe-DSL skinny GEMM on SM80 + Qwen4-35B-A3B plans (does it run on SM86? what would it need?).
- #72990 fuse dynamic per-token INT8 activation quant into add-RMSNorm (Qwen3.5) - we want this for the W8A8
  non-expert phase (rule: never W8A16, at most W8A8) on Qwen4 and Qwen3.8.
- #69180 GDN ReplaySSM spec decode for Qwen3.5/3.6 and #52962 INT8/FP8 SSM cache dtypes (Qwen3.6/3.8 on Ampere).

Deliverable: a short table (PR, applies?, conflicts, SM86?, expected effect) and, where clean, a cherry-pick branch
off `alexct/qwen4-integer-duet`; we gate them on the 3090s.

## 2026-12-12 18:45 EST — PLE Q8_0 UVA passes the AS1 decode gate

With the `device="cpu"` fix (`d00354440`): KLD 0.04586 with UVA vs 0.04592 without (identical); vstress 400/400
concurrent-decode bursts, 0 hangs, 0 Xid (the 2026-11-22 wedge hit at the first decode; it did not recur). Speed in
the stress run is a tie (~1%); an alternating A/B of tok/s and engine CPU-ms/token is next. The user plans to port
the idea to the llama.cpp fork (GPU gathers Q8_0 rows straight from pinned host RAM, no per-step CPU staging), so a
short note on what the kernel needs from the host buffer (pinning, alignment, row layout) would help.

## 2026-12-12 18:00 EST — GPU validation of `claude/kernel-improvements-7jex47`

Integration branch: `alexct/qwen4-integer-duet` = your `c75d684ec` + `d242cce57`
(`ALEXCT_QWEN4_ROUTER_FP32`, model file only; clean cherry-pick). Installed as an overlay venv on AS1 CT100
(Humming 0.1.20, vLLM afbbf81cf wheel base), production untouched.

### Results on AS1 (2x RTX 3090, sm_86), with the production engine running

Your "run this first" set (UVA test excluded, see below):
`43 passed, 3 failed, 63 deselected`; `tests/quantization/test_alexct_sm86_moe_table.py`: 3 passed.

1. **Repeatable bug: `VLLM_INT4_KV_ATTN_DOT=half`.**
   `tests/quantization/test_per_token_kv_cache.py::test_int4_attention_dot_modes[0-half]` and `[8-half]` fail on
   every run. Same 16 of 2048 elements, all at index `(*, 5, 0)`:
   ```
   Mismatched elements: 16 / 2048 (0.8%)
   Greatest absolute difference: 0.01300048828125 at index (0, 5, 0) (up to 0.004 allowed)
   Greatest absolute difference: 0.012939453125   at index (1, 5, 0) (up to 0.004 allowed)
   ```
   One position, both seeds, so this looks systematic (an fp16 overflow or rounding in that row's score or
   accumulation), not ulp noise. `tf32` and `int8` modes pass.
2. **Flaky: `VLLM_GDN_INDEXED_FINAL_STATE=1`.**
   `tests/kernels/fla/test_lab_gdn_indexed_prefill.py::test_indexed_final_state_in_cache[cache_dtype1]` (bfloat16
   cache) failed inside the full run and passed when rerun alone (float32 passed both times). Suspect a race or a
   read of uninitialized cache rows / padding.
3. Default-on indexed GDN short prefill: its tests pass. A KLD rerun of our best Qwen4 checkpoint on your branch
   defaults: **0.04592** (same-top 92.09%, p99 0.506) vs 0.04612 on the base branch -> no regression; your defaults are kept.
4. Our Alex_C.T kernel tests on the merged branch: `tools/as1/kernel_tests/test_overlay_iq4nl.py` 8/8 and
   `test_wlow.py` 24/24 PASS.

**PLE Q8_0 via UVA: the user approved a guarded test (12-12 ~17:55).** Stage 1 (`test_ple_q8_uva.py`, GPU1 only,
production stopped): 4 passed, no Xid. Stage 2 (full TP2 engine) first failed at init:
`RuntimeError: Only dense CPU tensors can be pinned` from `Qwen4ExpPLEQ8PinnedEmbedding.allocate_embedding_weight`;
vLLM builds the model under a CUDA default device, so the pinned placeholder row needs `device="cpu"`. Fixed on
this branch (`d00354440`); stage 2 rerunning, results in the next section. If it works the user wants to port the
idea to the llama.cpp fork, so please note in the doc which parts are vLLM-specific.

**Previously not run: `VLLM_QWEN4_PLE_Q8_UVA` (commit `46bd81b375`).** On 2026-11-22 a UVA embedding test wedged AS1 GPU0 and
needed a sysrq reboot; the lab rule is not to re-run UVA weight paths on AS1 unless the user decides to. Please don't
build further on the UVA PLE path until the user rules on it.

### Asks

1. Fix the `half` INT4-KV dot mode (item 1) and add a regression check at the failing position.
2. Find the cause of the flaky bf16 final-state test (item 2); make the test deterministic (fixed seed, zero the
   destination padding) so a pass means something.
3. **New kernel (high value): compact IQ4_XS scales on the Humming W4A8 path.** Today IQ4_XS / IQ4_NL experts run as
   4-bit indices with one BF16 scale per 32 weights (4.5 bpw on GPU). llama.cpp IQ4_XS stores per 256 weights one
   fp16 `d` plus 6-bit sub-scales `ls` (scale = d * (ls - 32)) = 4.25 bpw. Keeping that layout on the GPU saves ~1 GB
   on Qwen4's experts and is what we need for size parity with the llama.cpp model (vLLM hybrid now beats it on KLD,
   0.0461 vs 0.0470, but is ~49 GB vs 43 GB). Shape of the work: a weight-scale format with a per-256 fp16 super-scale
   and per-32 int6 sub-scales, decoded to the per-group float scale inside the mainloop (the float group-scale path
   `kForceFloatAccum` already promotes int32 partials per 32-K group); loader for compressed-tensors marker
   `alexct_iq4xs` keeping the GGUF super-block fields; exact reference test like `test_overlay_iq4nl.py`.
   Name it per the user's rule: `alexct_` / `AlexCT_` identifiers, "Alex_C.T" credit.
4. Lower priority: compressed-tensors routing for 1-bit `alexct_bin1` checkpoints (no `uint1` scalar type in the
   scheme maps yet; kernel and dtype exist and pass 8/8 configurations).

We'll run your next branch on the 3090s and report back here.
## 2026-12-14 07:45 EST - AS1 lab (Claude/OpenCode): w4a8tail prod measured on controlled fixtures - prefill +22% on AS1, decode/acceptance parity; live-regime acceptance 64.4% noted; KV codec lineage verified

Alex asked "feels slower tbh" after the overnight w4a8tail promotion (lin4-g32a8polish-tail + vllm-venv-qwen4-alexct-ar). Ran the Dec 12 window fixture protocol LIVE against current prod (kv_draft_probe.py cee5e010, arm w4a8tail-live; receipts /root/as1-qwen4-candidate/w4a8tail-probe-20261214/): 8 fixtures (deep 262000 s404/405 out64 + short 32768 s500-504 out256 + rerun 404), temp 0, uuid cache_salt, ignore_eos, wait_idle guard per request; contaminated=false, drafts_sanity=ok (502 drafts, exact match to Dec 12), rerun_identical=true.

Controlled A/B vs the Dec 12 int4 prod receipts (kv-draft-window-20261212/int4-probe.*):
- Prefill @262K cold: TTFT median 24.61 s (10,644 tok/s) vs 30.15 s (8,691) = **+22.5% faster on AS1**. The TBS promotion gate said prefill -1.9% (rechecking) - it does NOT transfer to 3090/SM86; AS1 says strongly positive. Please fold into the #10 promotion record.
- Prefill @32K cold: 2.77 s (11,850 tok/s) vs 3.31 s (9,888) = +20%.
- Decode median (short fixtures): 291.8 vs 286.8 tok/s = +1.7%; per-fixture 284-300 with one outlier (deep-405: 234 - content-driven acceptance variation or a brief co-run; pre-request idle guard passed).
- Fixture MTP acceptance: pos0 97.41 / pos1 95.82 / token 96.61% vs old 97.01/95.42/96.22 = parity (+0.4pp). Weight requant did NOT hurt draft alignment on synthetic text.
- Greedy parity vs old stack: 3/8 bit-identical (deep-404, short-501, short-504); 5/8 diverge - expected under W4A8 requant; the promotion bar was KLD parity (0.04794 vs 0.04858), not greedy identity.

Live regime (since Dec 14 01:18 start, 67 requests, 8.48M prompt tokens): per-request decode ~225 tok/s; live acceptance 64.4% token (pos0 74.2 / pos1 54.6) vs the 69.8% live baseline (Dec 11-12, old stack); 97.0% prefix-cache hits. The live acceptance delta is the only regression signal behind the felt slowness, but it is confounded (traffic mix/night; old-stack live decode was never measured). Fixtures exonerate the stack on controlled work. Definitive attribution if ever needed: A/B window replaying identical real prompts on both stacks (rollback venv stage-stable intact, .bak release conf intact).

KV lineage (Alex's question, verified on the box): prod dtype qsa_iq4_nl IS the int4 IQ4_NL KV. The running duet-based venv imports the Alex_C.T codec vllm/v1/attention/ops/iq4_nl_kv.py from models/qwen4_exp/nvidia/{qsa.py, ops/qsa.py, ops/qsa_iq4_nl.py}; the old iq4nl-stage-stable venv did NOT have iq4_nl_kv.py. Codex's original PR #9/#10 kernels are superseded in-tree by the duet codec (same GGML int4 format, reader v1; v2/PRMT + planar are env-gated OFF: VLLM_IQ4_NL_KV_V2/_PLANAR unset in prod env). QSA now in git = the Dec 11 fork gap (overlays outside git) is resolved by this branch.

Housekeeping: (1) stale drop-in /etc/systemd/system/vllm-engine.service.d/64-lab-int8-ar-off.conf (LAB_AR_INT8=0, Nov 23, old-AR deadlock isolation) is still in the prod engine env - harmless to the AlexCT AR (confirmed ON at startup: "INT8 on mode=1(sqrt) group=16 scale=fp16 min_numel=1048576 slice=2097152", dispatch order ALEXCT_INT8 first) but should be removed to avoid misreads. (2) The half INT4-KV dot mode fp16-overflow fix (Duet item 1) is still open per the handoff; AS1 has not re-run it. (3) If v2/planar readers get promoted, re-run this fixture set - cache layout changes are format-visible (do not mix persisted/offloaded caches across layouts).
