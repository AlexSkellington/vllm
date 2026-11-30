#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the AS1 FP8 page16 module from a pinned FlashInfer SM86 JIT build."""

import argparse
import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

URI = (
    "batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_e4m3_dtype_o_bf16"
    "_dtype_idx_i32_head_dim_qk_256_head_dim_vo_256_posenc_0_use_swa_False"
    "_use_logits_cap_False_f16qk_False_kv_stride_equal"
)
HEADER = Path("flashinfer/attention/prefill.cuh")
HEADER_SHA256 = "ad8be30492fb04131edc25b539ae77e911177af8647c7e2007cf172a4a69d029"
PATCH = Path(__file__).with_name("flashinfer-sm86-fp8-page16.diff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-build", type=Path, required=True,
                        help="Directory containing the pinned FlashInfer JIT build.ninja")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the linked module")
    args = parser.parse_args()
    stock_build = args.stock_build.resolve(strict=True)
    if stock_build.name != URI:
        parser.error("Expected the equal-stride SM86 BF16/E4M3 head-256 JIT module")
    commands = subprocess.check_output(["ninja", "-t", "commands"], cwd=stock_build, text=True)
    rows = [shlex.split(line) for line in commands.splitlines()]
    compile_argv, = [
        argv for argv in rows
        if any(value.endswith("/batch_prefill_paged_kernel_mask_1.cu") for value in argv)
    ]
    link_argv, = [argv for argv in rows if argv[0] == "c++"]
    include_dir, = [
        Path(arg) for arg in compile_argv if arg.endswith("/flashinfer/data/include")
    ]
    original = include_dir / HEADER
    if hashlib.sha256(original.read_bytes()).hexdigest() != HEADER_SHA256:
        parser.error("FlashInfer header differs from the audited AS1 build")
    if "-gencode=arch=compute_86,code=sm_86" not in compile_argv:
        parser.error("Stock kernel was not built for SM86")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="as1-page16-", dir=output.parent) as workdir:
        work = Path(workdir)
        includes = work / "include"
        shutil.copytree(include_dir, includes, symlinks=True)
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", "--output", str(includes / HEADER), str(original)],
            input=PATCH.read_bytes(), check=True, cwd=work,
        )
        stock_obj = compile_argv[compile_argv.index("-o") + 1]
        candidate_obj = str(work / "paged_causal.o")
        compile_argv = [
            str(includes) if arg == str(include_dir) else arg.replace(stock_obj, candidate_obj)
            for arg in compile_argv
        ]
        subprocess.run(compile_argv, cwd=work, check=True)
        library = work / "sm86-fp8-page16.so"
        link_argv = [candidate_obj if arg == stock_obj else arg for arg in link_argv]
        link_argv[link_argv.index("-o") + 1] = str(library)
        subprocess.run(link_argv, cwd=work, check=True)
        library.replace(output)
    print(output)


if __name__ == "__main__":
    main()
