# AS1 Ampere release gate

The weekly nightly job and the deploy job compare the exact candidate venv to the serving release on both RTX 3090s. They require four completed A/B/B/A legs and successful restoration of the serving venv. The trial engine binds to localhost port 18080 and uses a disposable KV tier. Start it while AS1 is idle. Serving resumes after the benchmark restores the engine and gateway.

The gate checks the native FlashInfer FP8 KV path, the INT8 IPC prefill route, at least 524,288 GPU KV tokens, short cold prefill, cold prefill at 64K and 200K, cache hits and warm single/dual decode at 200K, production-style sampled decode, MTP acceptance, and deterministic single-session greedy continuations. Each metric has an independent candidate-to-control tolerance in `ampere_canary.py`. A failed nightly stays on the host. A failed deploy keeps the current serving release. The deploy job marks measured rejections by commit and tries again when the head changes.

Install `lab/sbin/lab-fork-vllm` to `/usr/local/sbin/lab-fork-vllm`. Install `venv_ab.py` and `ampere_canary.py` to `/root/vllm-upgrade/`. Provision `checkpoints-manifest.json`, `reference.u32le.gz`, and `records.u32le.gz` from the AS1 token checkpoint archive under `/opt/vllm/ampere-canary/`. The benchmark verifies both token fixtures against the manifest. Keep the original host scripts until the installed guard passes its checks.

Run `python -m unittest test_ampere_canary` in this directory to check baseline acceptance and rejection of regressions, changed greedy output, invalid data, or missing Ampere backend evidence. Per-leg measurements and the gate decision are written under `/root/vllm-upgrade/venv-ab-ampere-*/`.
