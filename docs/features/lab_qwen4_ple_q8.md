# Qwen4 Q8_0 PLE host storage

This development path is specific to the official Qwen/Qwen4-35B-A3B BF16
revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`. It stores the PLE embedding
table as GGML-compatible groups of 32 signed INT8 values and one FP16 scale.

Build the sidecar on Linux using the official pinned safetensors snapshot and
the lab's standalone quantizer. Keep the model index and configuration next to
the unmodified input shards.

```bash
python qwen4_ple_q8.py build "$BF16_DIR" "$PLE_Q8_DIR"
python qwen4_ple_q8.py verify "$BF16_DIR" "$PLE_Q8_DIR"
```

Use `VLLM_QWEN4_PLE_Q8_SIDECAR=/absolute/sidecar/path` with
`--engram-config '{"cpu_offload":true}'` and the auto or safetensors loader.
The serving checkpoint can omit the 128 BF16 table tensors. Keep the other
PLE parameters and tokenizer unchanged. This sidecar is separate from the
model's MTP speculative drafter.

Each ETP rank verifies the files it reads and keeps only its packed rows in
anonymous host memory. For TP2 with two ETP ranks, the table requires
10,880,243,712 bytes of host RAM per rank. Runtime dequantization is limited
to requested rows, reusing the upstream bounded host and device staging.
Preload, cross-replica PLE sharing, and disk offload are outside this path.
A worker restart is required to replace its table.

Before deployment, verify each rank's resident table and VRAM from a live
GPU run. Compare logits, long-context retrieval, structured output, tool
calling, and prefill and decode against the BF16 reference.

## GPU lookup through UVA (opt-in)

Set `VLLM_QWEN4_PLE_Q8_UVA=1` with the sidecar to pin the rank-owned Q8_0 rows
and decode the requested rows on the GPU through UVA, on the same side-stream
prefetch path that the BF16 CPU-offload table uses. This removes the per-step
device synchronization and CPU dequantization of the host-staged path, and
cuts the bytes read over PCIe from 256 to 136 per row. It needs the same
10.9 GB of host RAM per rank, but pinned. Without the variable, or without
UVA, the host-staged path is used as before.

    pytest -q tests/models/qwen4_exp/test_ple_q8_uva.py

`VLLM_QWEN4_PLE_Q8_UVA=inline` uses the same pinned table but runs the lookup
on the compute stream inside the layer's CUDA graph. The default prefetch
path wraps its start and finish in eager breaks, so in piecewise (breakable)
CUDA graphs each PLE layer adds two Python calls, two extra graph launches
and an eager all-reduce every step. That is a fixed host cost per step, which
fits the extra engine CPU measured with `=1` (about 0.95 ms per step at one
stream and 0.8 ms per step at two). Inline mode removes it but gives up the
overlap with the previous layer. In FULL CUDA graphs both modes are captured
whole and differ only on the GPU side.

## What the GPU gather needs from the host buffer

The kernel (`_lookup_q8_0_ple_kernel`) is a plain gather and does not depend on
vLLM. To reuse it elsewhere, for example in llama.cpp:

- **Pinned and mapped.** The rows must be page-locked and mapped into the
  device address space: `cudaHostAlloc(..., cudaHostAllocMapped)` or
  `cudaHostRegister(..., cudaHostRegisterMapped)` on an existing buffer, then
  `cudaHostGetDevicePointer`. With UVA (any 64-bit Linux CUDA) the device
  pointer equals the host pointer. Registering an mmap of the file is not
  enough on its own; pages must be resident and locked, so copy into anonymous
  memory or lock the mapping first.
- **Row layout.** One row per ID, rows back to back with no padding:
  `dim / 32` GGML Q8_0 blocks of 34 bytes (fp16 scale, then 32 int8), so 136
  bytes per 128-wide row. Row `i` starts at `i * 136`.
- **Alignment.** None beyond 1 byte. Blocks are 34 bytes, so the fp16 scales
  are only 2-byte aligned and rows are 8-byte aligned; the kernel reads bytes
  and assembles the scale, which keeps PCIe reads to the row itself.
- **No host work per step.** The GPU reads only the IDs it is given; the host
  does not touch the table after setup, so the CPU cost is one kernel launch
  per table and step.

The vLLM-specific parts are the ETP sharding (each rank pins only its
vocabulary range and writes zeros for rows it does not own, then the ranks
all-reduce), the n-gram ID hashing, the side stream with its CUDA-graph
breaks, and the sidecar manifest and checksum loader.
