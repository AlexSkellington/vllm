# SM86 kernel qualification on AS1

Standalone device checks ran on the first RTX 3090 during the approved
December 11 window. The packed IQ4_NL W4A8 kernel produced exact FP32
outputs for the tested aligned and tail cases. The paged IQ4_NL DP4A
kernel passed dense and sparse causal GQA parity against the numerical
reference at dimensions 32, 64, 128, 192, and 256. The tests exercise
prototype kernels and do not establish integrated model coverage.

## Fixed-work arithmetic comparison

The run used 82 SMs, 328 CTAs, 8 warps per CTA, 4 chains, 128 rounds,
and 9 repetitions per split after numerical smoke. All rows represent
the same arithmetic workload. Times are CUDA-event medians.

| DP4A work | Time (ms) | TMAC/s |
|---:|---:|---:|
| 0% | 0.035840 | 153.54 |
| 4.99% | 0.039936 | 137.79 |
| 9.98% | 0.039936 | 137.79 |
| 20.01% | 0.069632 | 79.03 |
| 29.99% | 0.084992 | 64.75 |
| 50% | 0.070368 | 78.20 |
| 100% | 0.130048 | 42.31 |

Pure IMMA won this fixture. The best mixed fixture retained 89.74% of
the pure IMMA throughput. Useful throughput overlap has not been
demonstrated on an inference workload. Keep hybrid dispatch disabled
unless a real shape-specific inference comparison wins.

Values and test stdout are in `overlap-times.txt`, `overlap-smoke.txt`,
`iq4nl-kv-smoke.txt`, and `w4a8-smoke.txt`.
