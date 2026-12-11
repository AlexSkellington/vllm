# Lab context-aware prefill profiles

Set `VLLM_LAB_AMPERE_PREFILL_PROFILE` to an explicitly validated JSON profile
for the serving model, kernel configuration, tensor-parallel topology and
memory envelope. Omit the variable to use standard vLLM scheduling.

Each stage selects a maximum scheduler prefill chunk based on the number of
already computed prompt tokens, including an admitted cache hit. The same
selection applies to initial admission and later chunks. When the paged KV
pool is below the profile's low watermark, the pressure cap can reduce that
chunk. The profile applies to singleton, decoder-only text prefill with local
KV and is applied before the model's existing prefix alignment and lookahead
constraints. Multi-request, encoder, decode, and normal admission behavior
continue through the existing scheduler.

Example syntax for exercising the selector on a 4096-token allocation
envelope. The numbers are illustrative.

```json
{
  "version": 1,
  "chunk_alignment": 16,
  "stages": [[0, 2048], [32768, 4096], [65536, 1024]],
  "kv_low_watermark_blocks": 128,
  "kv_pressure_chunk_tokens": 512
}
```

Use `chunk_alignment` to constrain the profiled chunk sizes independently of
the KV cache page geometry. Its default is one token.
Profiles may lower the scheduled chunk per request. Workers still profile
peak workspace and CUDA Graph allocations for the configured
`max_num_batched_tokens`, and the existing allocator enforces block
availability. A profile cannot raise either the scheduler or worker token
ceiling. It does not turn on physical microbatching, modify attention tiles,
or allocate additional VRAM. Qualify the worker's configured envelope on
each GPU with the exact model, parallelism, KV format, and graph settings.

Build a profile from matched cold and warmed sweeps of fixed configurations.
Include per-stage prompt progress, TTFT, stage and cumulative throughput,
per-rank peak memory and quality results. Select only shapes inside the
qualified envelope, then measure the combined profile against the best
fixed configuration. Keep the profile disabled if that comparison fails.
