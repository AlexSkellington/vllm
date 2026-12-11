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

The Triton sparse attention kernel expands K and V inside each tile.
Both attention matrix products use BF16 Tensor Core instructions on
SM86 with FP32 accumulation and the existing split-K softmax merge.
The writer and nonlinear codebook expansion use scalar integer and
floating-point instructions. This cache implementation uses BF16
attention operands even when the routed experts use INT8 Tensor Cores.

Use local paged K/V with a uniform main cache format and context
parallel size one. The upstream `int4_per_token_head` option requires
its own dense-attention layout.

Run `pytest tests/models/qwen4_exp/test_qsa_iq4_nl.py` on SM86 for the
writer, page-accounting, and prefill/decode parity checks. Compare
against the FP8 configuration on matched model and request settings
before enabling it in a live service.
