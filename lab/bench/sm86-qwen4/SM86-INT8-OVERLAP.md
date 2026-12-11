# GA102 INT8 arithmetic overlap check

`sm86_int8_overlap.cu` assigns each full warp the same 16×8×32 signed INT8 matrix tile and checks INT32 results against a scalar CPU reference. The two paths use the same source operands and output layout. Every timed kernel performs 4,096 MACs per tile. Each warp has four independent accumulator chains. The DP4A fraction is measured in tiles, including when the requested percentage rounds to a whole number of warps.

The CUDA event timings compare pure IMMA, pure DP4A, and mixed warps in the same CTA. Mixed cases include 5%, 10%, 20%, 30%, and 50% DP4A work. The benchmark warms each configuration and rotates the execution order. It reports median, minimum, maximum, and useful TMAC/s, counting one multiply-accumulate as one MAC.

## Compile and inspect without a GPU run

```bash
CUDA=/usr/local/cuda/bin
"$CUDA/nvcc" -std=c++17 -O3 -arch=sm_86 -lineinfo -Xptxas=-v sm86_int8_overlap.cu -o sm86_int8_overlap
"$CUDA/nvcc" -std=c++17 -O3 -arch=sm_86 -lineinfo -ptx sm86_int8_overlap.cu -o sm86_int8_overlap.ptx
"$CUDA/cuobjdump" -lelf sm86_int8_overlap
"$CUDA/cuobjdump" -sass sm86_int8_overlap > sm86_int8_overlap.sass
grep -E 'Function :.*overlap_tiles|IMMA\.16832\.S8\.S8|IDP\.4A\.S8\.S8' sm86_int8_overlap.sass
```

AS1 CUDA 13.4.59 compiled all three `sm_86` entry points. The pure IMMA entry uses 31 registers and contains only IMMA arithmetic among those two opcode families. The pure DP4A and mixed entries each use 54 registers. The DP4A entry contains only IDP and the mixed entry contains both. All three compiled with zero spill loads, spill stores, stack, and barriers. The PTX uses `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` and `dp4a.s32.s32`. Static sites include compiler loop unrolling and are distinct from executed instruction counts.

AS1 scratch build `/var/tmp/as1-sm86-int8-overlap.ErwzNG1i/sm86_int8_overlap`. Source SHA-256 `d32347d2a88c75c78b8e81287a9b4072a758a4e6d71a3ac27c758f133a2e9ea0` and binary SHA-256 `17581962e3c6993d87fc01d30e6a08ec5bb0b21b0701b1edf50afe8defff8798`. The scratch validation invoked only the compiler, disassembler, metric discovery, and the executable help. Device numerical checks and timing are pending a controlled GPU window.

## Controlled GPU run

Run inside an approved Lab GPU window. Record the GPU, temperature, clocks, and power limits with each run. Use the same conditions for all arms. The second and third tuning arguments set the warps per CTA and grid CTAs per SM respectively. Actual resident CTA count depends on the kernel resources.

```bash
./sm86_int8_overlap --smoke 0
./sm86_int8_overlap --run 0 4 4 128 9
./sm86_int8_overlap --run 0 8 4 128 9
./sm86_int8_overlap --run 0 16 4 128 9
```

Repeat on GPU 1 and compare each mixed case with the fastest pure IMMA and pure DP4A geometries, alongside its own matched geometry. The default sweep is register-resident synthetic arithmetic. The CTA can wait for slower DP4A warps at completion, so geometry and work balance matter. The test excludes quantized operand expansion, paged loads, scale conversion, and softmax. A negative result bounds this scheduling approach for regular tiles. A positive result warrants a second fixed-work trial with compressed operands and real model shapes.

## Confirm which pipelines were active

```bash
NCU=/opt/nvidia/nsight-compute/2026.3.0/ncu
"$NCU" --query-metrics --chip ga102
METRICS=smsp__cycles_elapsed.sum,smsp__pipe_tensor_op_imma_cycles_active.sum,smsp__pipe_fmaheavy_cycles_active.sum,smsp__inst_executed_pipe_tensor_op_imma.sum,smsp__inst_executed_pipe_fmaheavy.sum,smsp__inst_executed_pipe_alu.sum,smsp__warps_eligible.sum
for ratio in 0 50 100; do
  "$NCU" --clock-control none --cache-control none --kernel-name 'regex:overlap_tiles' \
    --launch-skip 2 --launch-count 1 --metrics "$METRICS" \
    --export "sm86-int8-path-${ratio}" ./sm86_int8_overlap --run 0 8 4 128 1 "$ratio"
done
```

The AS1 NCU query confirms the IMMA, FMA-heavy, ALU, elapsed-cycle, and warp-eligibility counters on GA102. SASS isolates signed INT8 MMA from binary MMA, and signed DP4A from other instructions on the FMA-heavy pipe. Integer multiply and dot-product share NVIDIA's FMA-heavy metric family. Compare instruction counts and kernel durations outside profiling, since replay and clock changes can perturb timing. Check replay-pass consistency before combining counters. With matching SMSP and elapsed-cycle scopes, a positive `IMMA active + FMA-heavy active − elapsed` lower-bounds cycles with both pipes active. Address arithmetic can contribute to FMA-heavy activity. Inspect the steady-state SASS, compare pure controls, and attribute only the mathematical DP4A work the experiment actually resolves.

The production FP8 comparator runs BF16 Tensor Core attention on GA102. In the mapped FlashInfer SM86 cubin for BF16 query and E4M3 KV, the causal Q64/KV4 specialization uses `LDGSTS`, `LDSM`, and `HMMA.16816.F32.BF16`. The source casts compressed K and V to BF16 fragments before the QK and probability-value matrix operations. The same mapped cubin contains no IMMA or IDP in those paged-prefill functions. Production binary SHA-256 `4888cfbb8b134f40de83417517b87edf2c3bb1c1316becf15284b18c7115aae7`.

- [NVIDIA GA102 architecture whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf)
- [NVIDIA Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/)
- [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [NVIDIA Nsight Systems metric definitions](https://docs.nvidia.com/nsight-systems/UserGuide/)
