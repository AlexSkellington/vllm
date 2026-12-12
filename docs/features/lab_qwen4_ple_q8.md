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
