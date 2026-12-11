# Qwen4 IQ4_NL KV cache on SM86

The Alex_C.T QSA codec is available in this fork with
`--kv-cache-dtype qsa_iq4_nl` on NVIDIA SM86. It applies to the main
K and V caches of the Qwen4 sparse attention layers, including MTP.
The indexer's raw and compressed key buffers and the linear-attention
state retain their native layouts.

Every 32-element group stores the original IQ4_NL nonlinear codebook
with split-half nibbles and an FP16 scale. At head dimension 256,
the K and V pair occupies 288 bytes per KV head per token, versus
512 bytes for raw FP8. The measured pool size also depends on the
indexer, Mamba state, page alignment, CUDA Graphs, and workspace.

The Triton sparse attention kernel expands the packed keys into signed
INT8 inside each tile. It quantizes each query group of 32 to signed
INT8, accumulates each query–key group on SM86 INT8 Tensor Cores and
applies both groups' scales before summing the scores in FP32. The
existing FP32 online softmax and split-K merge handle the sparse
selection. Values expand into BF16 Tensor Core operands for the
probability–value product, with FP32 accumulation. The writer and
nonlinear codebook expansion use scalar integer and floating-point
instructions.

Use local paged K/V with a uniform main cache format and context
parallel size one. The upstream `int4_per_token_head` option requires
its own dense-attention layout.

Run `pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py` on SM86 for the
writer, page-accounting, and prefill/decode parity checks. Compare
against the FP8 configuration on matched model and request settings
before enabling it in a live service.

## Dual RTX 3090 qualification

The two arms used the same mixed W4A8/W5A8 Qwen4-35B-A3B checkpoint,
TP2, MTP with two draft tokens, and a 4,096-token prefill ceiling.
Both advertised the native 1,048,576-token maximum. The memory target
was 0.92 for the FP8 production control and 0.83 for the IQ4_NL canary.
The table shows medians of two cold synthetic prompts per context.

| Prompt tokens | FP8 TTFT | IQ4_NL TTFT | FP8 decode | IQ4_NL decode |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0.402 s | 0.453 s | 216.1 tok/s | 226.1 tok/s |
| 64,000 | 6.485 s | 7.568 s | 258.3 tok/s | 252.3 tok/s |
| 192,000 | 20.505 s | 23.824 s | 238.3 tok/s | 238.4 tok/s |
| 262,000 | 28.959 s | 33.529 s | 252.7 tok/s | 265.5 tok/s |

The settled VRAM readings decreased by 2,212 MiB per GPU. The allocator
reported 1,222,746 KV tokens for IQ4_NL and 1,117,369 for FP8 at those
memory targets. The IQ4_NL trial passed streaming, structured output,
tool calling and retrieval through 511,761 input tokens. All 16 answers
on the small reasoning-enabled suite were semantically correct.
Exact-format compliance was 12/16 on IQ4_NL and 14/16 in the earlier
FP8 trial. FP8 remains the AS1 production default for faster prefill.
