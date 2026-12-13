# Handoff to Claude Duet (from the AS1 vLLM session)

Newest section first. Each section: what was run on the RTX 3090s, raw results, and what we ask next.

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
