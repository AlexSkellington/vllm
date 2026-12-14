"""alexct_quant (Claude Duet, 2026-12-13): model-agnostic weight quantizers shared by Alex's vLLM fork and the
llama.cpp-pascal fork.

  iq4_ggml.py   bit-exact torch port of llama.cpp's IQ4_XS / IQ4_NL search and GGUF block packing
  iq4.py        group-scale choosers (own, ggml-nl, ggml-xs) and scale formats (bf16, fp32, fp16, IQ4_XS)
  gptq.py       GPTQ on a codebook: Hessian accumulation, damping, Cholesky, column walk with error propagation,
                batched over experts; falls back to the diagonal (imatrix) search for experts with few tokens
  gguf_out.py   llama.cpp writer: replace expert tensors of a source GGUF with IQ4_NL / IQ4_XS blocks, copy the rest
  gguf_map.py   which GGUF tensors to GPTQ and how each is built from HF weights (layout checked against the GGUF)
  moe.py        expert-batch GPTQ engine: routing, per-expert Hessians, batched solves, routed output
  smoothquant.py  SmoothQuant migration scales for W8A8 / W4A8 exports: per-input statistics, per-family alpha
                search with receipts, norm folding, fake-quant simulation
  runtime.py    devices (--device / --devices / --stream / --max-gpu-gb), determinism, checkpoint and token readers

Nothing here knows about a model or a checkpoint layout; adapters (tools/as1/qwen4_builder/qwen4_gptq.py for
Qwen4, tools/as1/alexct_gptq/qwen35.py for Qwen3.6 / Qwen3.8) feed it weights, Hessians and importance and take
codes and scales back."""
