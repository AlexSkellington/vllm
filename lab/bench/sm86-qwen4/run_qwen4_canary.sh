#!/usr/bin/env bash
# Start a loopback-only candidate after the lab window has released both GPUs.
set -euo pipefail

venv=/root/vllm-venv-qwen4-afbbf81cf
model=${1:?provide a fully staged Qwen4 candidate checkpoint}
mode=${2:-wna16}
sidecar=/root/models-vllm/qwen4-ple-q8_0-c93e56b8
port=18200
context=32768
spec=()

test -f "$model/qwen4-routed-receipt.json"
test -f "$model/model.safetensors.index.json"
test -f "$sidecar/ple-q8_0.json"
test -f "$venv/share/vllm-lab-runtime/source.json"

if systemctl is-active --quiet vllm-engine.service; then
    echo "AS1 production engine still owns the GPUs" >&2
    exit 1
fi
mapfile -t memory < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( ${#memory[@]} != 2 || memory[0] < 21504 || memory[1] < 21504 )); then
    echo "Canary requires at least 21 GiB free per RTX 3090" >&2
    exit 1
fi

export VLLM_QWEN4_PLE_Q8_SIDECAR="$sidecar"
case "$mode" in
    wna16) unset VLLM_HUMMING_INPUT_QUANT_CONFIG ;;
    wna8|wna8-long-mtp)
        export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8","allow_fallback":false}'
        if [ "$mode" = wna8-long-mtp ]; then
            context=262144
            spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}')
        fi
        ;;
    *) echo "Unknown candidate mode $mode" >&2; exit 2 ;;
esac

exec "$venv/bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen4-35B-A3B-AS1-Canary \
    --tensor-parallel-size 2 --distributed-executor-backend mp \
    --trust-remote-code --dtype bfloat16 --language-model-only \
    --max-model-len "$context" --max-num-batched-tokens 4096 --max-num-seqs 2 \
    --gpu-memory-utilization 0.83 --kv-cache-dtype fp8 \
    --disable-extensible-kv-cache --moe-backend humming \
    --engram-config '{"cpu_offload":true}' --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 "${spec[@]}"
