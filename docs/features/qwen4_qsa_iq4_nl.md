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
