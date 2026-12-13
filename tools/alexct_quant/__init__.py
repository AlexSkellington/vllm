"""alexct_quant (Claude Duet, 2026-12-13): model-agnostic weight quantizers shared by Alex's vLLM fork and the
llama.cpp-pascal fork.

  iq4_ggml.py   bit-exact torch port of llama.cpp's IQ4_XS / IQ4_NL search and GGUF block packing
  iq4.py        group-scale choosers (own, ggml-nl, ggml-xs) and scale formats (bf16, fp32, fp16, IQ4_XS)
  gptq.py       GPTQ on a codebook: Hessian accumulation, damping, Cholesky, column walk with error propagation,
                batched over experts; falls back to the diagonal (imatrix) search for experts with few tokens
  gguf_out.py   llama.cpp writer: replace expert tensors of a source GGUF with IQ4_NL / IQ4_XS blocks, copy the rest

Nothing here knows about a model or a checkpoint layout; adapters (tools/as1/qwen4_builder/qwen4_gptq.py for
Qwen4) feed it weights, Hessians and importance and take codes and scales back."""
