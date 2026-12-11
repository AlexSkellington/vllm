#!/usr/bin/env bash
set -euo pipefail

root=/root/as1-qwen4-candidate
receipt=$root/first-gpu-window
model=/root/models-vllm/qwen4-routed-avx2-w4w5-g128-q8ple-c93e56b8
production=/root/vllm-venv-lab-6fe0822fb/bin/python
service=as1-qwen4-loopback-canary.service
units=(vllm-engine vllm-direct)
guard=70-manual-stop-guard.conf

if [ "${1:-}" = restore ]; then
    test -e "$receipt/armed" || exit 0
    systemctl stop "$service" || true
    for unit in "${units[@]}"; do
        dst=/etc/systemd/system/$unit.service.d/$guard
        install -m 0644 "$receipt/$unit.guard" "$dst"
    done
    systemctl daemon-reload
    systemctl start --no-block vllm-engine.service
    for _ in $(seq 1 80); do
        if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null; then
            systemctl start --no-block vllm-direct.service
            break
        fi
        sleep 3
    done
    for _ in $(seq 1 20); do
        if curl -fsS --max-time 3 http://127.0.0.1:8081/health >/dev/null; then
            touch "$receipt/restored"
            echo "Qwen3.8 production health restored on both listeners"
            exit 0
        fi
        sleep 3
    done
    exit 1
fi

exec 9>/run/lock/lab-heavy.lock
flock -n 9
test -s "$model/qwen4-routed-receipt.json"
test ! -e "$receipt"
test "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | xargs)" = '8.6 8.6'
"$production" - <<'PY'
import re
import time
import urllib.request
for _ in range(3):
    with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=3) as r:
        stats = r.read().decode()
    active = re.findall(r"^vllm:num_requests_(?:running|waiting)\{[^\n]*\} (\S+)", stats, re.M)
    if len(active) < 2 or any(float(value) != 0 for value in active):
        raise SystemExit("Waiting for the existing AS1 request to finish")
    time.sleep(1)
PY
install -d -m 0700 "$receipt"
for unit in "${units[@]}"; do
    src=/etc/systemd/system/$unit.service.d/$guard
    grep -qx 'RefuseManualStop=yes' "$src"
    cp -p "$src" "$receipt/$unit.guard"
done
touch "$receipt/armed"
for unit in "${units[@]}"; do
    mv "/etc/systemd/system/$unit.service.d/$guard" "$receipt/$unit.lifted"
done
systemctl daemon-reload
systemctl stop vllm-direct.service vllm-engine.service
echo "Released both RTX 3090 GPUs for the Qwen4 canary"

overlap=/var/tmp/as1-sm86-int8-overlap.ErwzNG1i/sm86_int8_overlap
w4a8=/var/tmp/as1-sm86-iq4nl-w4a8.wgTjlfuk/iq4nl_w4a8_sm86
if [ -x "$overlap" ]; then
    timeout 15 "$overlap" --smoke 0 >"$receipt/overlap-smoke.txt" 2>&1 || true
    timeout 30 "$overlap" --run 0 8 4 128 9 >"$receipt/overlap-times.txt" 2>&1 || true
fi
if [ -x "$w4a8" ]; then
    timeout 15 "$w4a8" --gpu-check >"$receipt/w4a8-smoke.txt" 2>&1 || true
fi
if [ -f "$root/libiq4nl.so" ]; then
    timeout 25 "$production" "$root/test_iq4nl_paged.py" --cuda-lib "$root/libiq4nl.so" \
        >"$receipt/iq4nl-kv-smoke.txt" 2>&1 || true
fi

systemd-run --unit=as1-qwen4-loopback-canary --property=RuntimeMaxSec=8m \
    "$root/run_qwen4_canary.sh" "$model" wna16
sleep infinity
