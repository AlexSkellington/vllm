"""Run the AVX2 group-128 scale search on CPU BF16 weights."""

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import time

import torch


def make_quantizer(library, threads):
    driver = ctypes.CDLL(str(Path(library).resolve()))
    quant = driver.alexct_lsq_group128
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    quant.argtypes = [pointer, pointer, integer, integer, integer, pointer, pointer, integer]
    quant.restype = integer

    def run(matrix, bits, group_size, column_importance):
        if (matrix.device.type != "cpu" or matrix.dtype != torch.bfloat16
                or matrix.ndim != 2 or group_size != 128):
            raise ValueError("native LSQ expects a CPU BF16 matrix and 128-value groups")
        matrix = matrix.contiguous()
        rows, columns = matrix.shape
        if column_importance is not None:
            column_importance = column_importance.to(device="cpu", dtype=torch.float32).contiguous()
            if column_importance.shape != (columns,):
                raise ValueError("importance must describe one matrix column per value")
        codes = torch.empty_like(matrix, dtype=torch.int8)
        scales = torch.empty((rows, columns // group_size), dtype=torch.bfloat16)
        rc = quant(matrix.data_ptr(), column_importance.data_ptr() if column_importance is not None else None,
                   rows, columns, bits, codes.data_ptr(), scales.data_ptr(), threads)
        if rc:
            raise ValueError(f"native LSQ rejected the input or reconstruction check ({rc})")
        return codes, scales

    return run


def compare(snapshot, imatrix, q_rtn, library, threads):
    from safetensors import safe_open

    from qwen4_routed_ct import calibration, q_rtn_ops

    torch.set_num_threads(threads)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    native = make_quantizer(library, threads)
    reference, _ = q_rtn_ops(q_rtn, torch, "cpu")
    timings = {"torch": [], "avx2": []}
    cases = [(0, "gate_up_proj", "gate_proj", 5),
             (5, "gate_up_proj", "up_proj", 4),
             (5, "down_proj", "down_proj", 4),
             (39, "down_proj", "down_proj", 5)]
    with calibration(imatrix) as stats:
        for layer, kind, projection, bits in cases:
            key = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            filename = snapshot / index["weight_map"][key]
            with safe_open(filename, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(key)[0]
                matrix = tensor[512:] if projection == "up_proj" else (
                    tensor[:512] if projection == "gate_proj" else tensor)
                cols = matrix.shape[1]
                imp = stats.importance(layer, projection, 0, cols)
                importance = None if imp is None else torch.tensor(imp, dtype=torch.float32)
                x = matrix.float()
                outputs = {}
                for label, quantize in (("torch", reference), ("avx2", native)):
                    elapsed = []
                    for _ in range(3):
                        start = time.perf_counter()
                        codes, scales = quantize(matrix, bits, 128, importance)
                        elapsed.append(time.perf_counter() - start)
                    timings[label].append(statistics.median(elapsed))
                    outputs[label] = (codes.float().reshape(x.shape[0], -1, 128)
                                      * scales.float().unsqueeze(-1)).reshape_as(x)
                old, new = outputs["torch"], outputs["avx2"]
                base_rmse = (old - x).square().mean().sqrt().item()
                new_rmse = (new - x).square().mean().sqrt().item()
                delta = (new - old).square().mean().sqrt().item()
                print(f"L{layer} {projection} W{bits}, Torch {timings['torch'][-1]:.4f}s, "
                      f"AVX2 {timings['avx2'][-1]:.4f}s, RMSE {base_rmse:.7g}/{new_rmse:.7g}, "
                      f"delta {delta:.7g}", flush=True)
                assert new_rmse <= 1.001 * base_rmse and delta <= 0.05 * base_rmse
    print(f"combined matrix time speedup {sum(timings['torch']) / sum(timings['avx2']):.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("imatrix", type=Path)
    parser.add_argument("q_rtn", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    compare(args.snapshot, args.imatrix, args.q_rtn, args.library, args.threads)
