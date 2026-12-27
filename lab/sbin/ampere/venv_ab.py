#!/usr/bin/env python3
"""venv_ab.py CAND_VENV TAG (AS1 CT100, 2026-11-08, Alex_C.T): production venv vs a candidate venv under production-style
SAMPLING (not greedy), legs A B B A. Each candidate leg: the production engine script with only the venv path swapped. Load: 16 varied prompts, thinking on, temperature 1.0 / top_p 0.95 / top_k 20 (the
router's Qwen3.8 'general' profile), fixed seeds, 400 tokens; single stream, then 8 pairs of concurrent requests
(the 2-slot case). Reports output tok/s and the engine's own spec-decode acceptance. Always restores production and
the user's manual-stop guards."""
import concurrent.futures as cf, json, os, re, shutil, statistics, subprocess, time, urllib.request
from pathlib import Path

ENG = "http://127.0.0.1:8000"; MODEL = "Qwen3.8-27B-INT4"
import sys
CAND, TAG = sys.argv[1], sys.argv[2]
AMPERE = sys.argv[3:] == ["--ampere"]
RECOVER = sys.argv[3:] == ["--restore-ampere"]
LIVE_ENGINE = ENG
if AMPERE:
    import ampere_canary

    ENG = "http://127.0.0.1:18080"
# 2026-11-14: production venv = whatever the engine script runs (deploys switch venvs; no longer always vllm-venv-main)
PROD = re.search(r"exec\s+(/root/vllm-venv[\w.-]*)/bin/vllm", Path("/opt/vllm/vllm-engine.sh").read_text()).group(1)
ROOT = Path("/root/vllm-upgrade/venv-ab-" + TAG); ROOT.mkdir(parents=True, exist_ok=True)
GUARDS = ["/etc/systemd/system/vllm-engine.service.d/70-manual-stop-guard.conf", "/etc/systemd/system/vllm-direct.service.d/70-manual-stop-guard.conf"]
DROP = "/run/systemd/system/vllm-engine.service.d/zz-venv-ab.conf"
PROMPTS = ["Explain how a hash map handles collisions.", "Write a Python function that merges overlapping intervals.",
           "What caused the fall of the Western Roman Empire?", "Write a bash script that rotates the last 7 backups.",
           "Compare TCP and UDP for a multiplayer game.", "Prove that the square root of 2 is irrational.",
           "Refactor this into a class: def add(a,b): return a+b\ndef sub(a,b): return a-b", "Plan a 3-day trip to Kyoto.",
           "Explain gradient descent to a beginner.", "Write a SQL query for the second highest salary per department.",
           "Summarize the causes of inflation.", "Write a Rust function that reverses words in a string.",
           "How does public-key cryptography work?", "Write a short story about a lighthouse keeper.",
           "Explain big-O notation with examples.", "Describe how a CPU executes an instruction."]


def sh(*a, check=True):
    return subprocess.run(list(a), check=check, capture_output=True, text=True)


def api(path, body=None, timeout=900, engine=None):
    r = urllib.request.Request((engine or ENG) + path, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def spec_counters():
    txt = urllib.request.urlopen(ENG + "/metrics", timeout=10).read().decode()
    get = lambda n: sum(float(l.split()[-1]) for l in txt.splitlines() if l.startswith(n) and not l.startswith(n + "_created"))
    return get("vllm:spec_decode_num_draft_tokens_total"), get("vllm:spec_decode_num_accepted_tokens_total")


def render_engine_script(n, script):
    launcher = re.compile(r"(?m)^\s*exec\s+" + re.escape(PROD + "/bin/vllm") + r"(?=\s|$)")
    if len(launcher.findall(script)) != 1:
        raise RuntimeError("Expected exactly one production vLLM entry point")
    if n == "B":
        script = script.replace(PROD + "/", CAND.rstrip("/") + "/")
    if AMPERE:
        script, ports = re.subn(r"--port 8000\b", "--port 18080", script)
        script, tiers = re.subn(r'"root_dir":"[^"\n]+"',
                                f'"root_dir":"{ROOT / "kv-tier"}"', script)
        if ports != 1 or tiers != 1:
            raise RuntimeError("Could not isolate the Ampere canary server and KV tier")
        if n == "B":
            script = script.replace("\n", f"\nexport FLASHINFER_WORKSPACE_BASE={ROOT / 'flashinfer'}\n", 1)
    elif n == "B":
        replacement = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("VAB_REPLACE", "")
        if replacement == "noextkv":
            replacement = "--disable-uvicorn-access-log|||--disable-uvicorn-access-log --no-enable-extensible-kv-cache"
        if replacement:
            old, new = replacement.split("|||")
            if script.count(old) != 1:
                raise RuntimeError(f"Expected exactly one candidate replacement for {old!r}")
            script = script.replace(old, new)
    return script


def engine(n):
    rendered = None
    if AMPERE or n == "B":
        script = Path("/opt/vllm/vllm-engine.sh").read_text()
        rendered = render_engine_script(n, script)
    sh("systemctl", "stop", "vllm-direct", "vllm-engine")
    os.makedirs(os.path.dirname(DROP), exist_ok=True)
    if rendered is None:
        Path(DROP).unlink(missing_ok=True)
    else:
        if AMPERE:
            tier = ROOT / "kv-tier"
            if tier.is_dir():
                shutil.rmtree(tier)
            tier.mkdir()
        p = ROOT / "engine-cand.sh"
        p.write_text(rendered)
        p.chmod(0o755)
        Path(DROP).write_text(chr(10).join(["[Service]", "ExecStart=", "ExecStart=%s" % p, "ExecStartPost=", ""]))
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    sh("systemctl", "daemon-reload"); sh("systemctl", "start", "vllm-engine")
    for _ in range(144):
        try:
            models = api("/v1/models", timeout=5)["data"]
            if models and (not AMPERE or models[0]["id"] == MODEL):
                break
        except Exception:
            pass
        time.sleep(5)
    else:
        raise RuntimeError("engine did not start")
    log = sh("journalctl", "-u", "vllm-engine", "--since", since, "--no-pager", "-o", "cat", check=False).stdout
    if AMPERE:
        return ampere_canary.capacity(log)
    return [l.split("GPU KV cache size:")[1].strip()[:40] for l in log.splitlines() if "GPU KV cache size:" in l][:1]


def one(i, seed):
    t = time.time()
    r = api("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": PROMPTS[i]}], "max_tokens": 400,
                                     "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed, "cache_salt": "g%d-%d" % (seed, time.time_ns())})
    return r["usage"]["completion_tokens"], time.time() - t


def measure(tag):
    api("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "warm up"}], "max_tokens": 32})
    d0, a0 = spec_counters()
    single = [one(i, 1000 + i) for i in range(16)]
    d1, a1 = spec_counters()
    pairs = []
    with cf.ThreadPoolExecutor(2) as ex:
        for k in range(8):
            t = time.time()
            res = list(ex.map(lambda i: one(i, 2000 + i), (2 * k, 2 * k + 1)))
            pairs.append((sum(r[0] for r in res), time.time() - t))
    out = {"single_tok_s": round(sum(x[0] for x in single) / sum(x[1] for x in single), 1),
           "pair_aggregate_tok_s": round(sum(x[0] for x in pairs) / sum(x[1] for x in pairs), 1),
           "acceptance": round((a1 - a0) / max(1.0, d1 - d0), 4)}
    print("[%s] %s" % (tag, out), flush=True)
    return out


def restore(lifted, verify=False):
    try:
        if os.path.exists(DROP):
            sh("systemctl", "stop", "vllm-direct", "vllm-engine")
            os.remove(DROP)
        sh("systemctl", "daemon-reload")
        sh("systemctl", "start", "vllm-engine")
        for _ in range(180):
            try:
                if api("/v1/models", timeout=5, engine=LIVE_ENGINE)["data"]:
                    break
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(5)
        else:
            raise RuntimeError("Original AS1 engine did not become ready")
        sh("systemctl", "start", "vllm-direct")
    finally:
        for guard in lifted:
            shutil.copy2(ROOT / (Path(guard).parent.name + ".guard"), guard)
        sh("systemctl", "daemon-reload")
    pid = sh("systemctl", "show", "-p", "MainPID", "--value", "vllm-engine").stdout.strip()
    cmdline = (Path("/proc") / pid / "cmdline").read_bytes().split(b"\0")
    original = os.fsencode(PROD + "/")
    restored = any(arg.startswith(original) for arg in cmdline)
    print(f"production venv check: {'OK' if restored else 'NOT PRODUCTION'} ({PROD})", flush=True)
    print("restored: engine=%s gateway=%s guards=%d" % (
          sh("systemctl", "is-active", "vllm-engine", check=False).stdout.strip(),
          sh("systemctl", "is-active", "vllm-direct", check=False).stdout.strip(), len(lifted)), flush=True)
    if verify:
        if not restored:
            raise RuntimeError("Original AS1 venv was not restored")
        for url in (LIVE_ENGINE, "http://127.0.0.1:8081"):
            with urllib.request.urlopen(url + "/health", timeout=10) as response:
                if response.status != 200:
                    raise RuntimeError(f"Production restore failed on {url}")
        (ROOT / "restored-ok").touch()
        if (ROOT / "kv-tier").is_dir():
            shutil.rmtree(ROOT / "kv-tier")
        if (ROOT / "flashinfer").is_dir():
            shutil.rmtree(ROOT / "flashinfer")


if RECOVER:
    if not (ROOT / "restored-ok").exists():
        backups = [guard for guard in GUARDS
                   if (ROOT / (Path(guard).parent.name + ".guard")).is_file()]
        if os.path.exists(DROP):
            for guard in backups:
                Path(guard).unlink(missing_ok=True)
            sh("systemctl", "daemon-reload")
        restore(backups, verify=True)
    sys.exit(0)

if AMPERE:
    caps = sh("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader").stdout.split()
    if caps != ["8.6", "8.6"]:
        raise RuntimeError(f"AS1 Ampere qualification requires the SM86 pair, found {caps}")
    fixtures = ampere_canary.read_fixtures(MODEL)
    if api("/v1/models", engine=LIVE_ENGINE)["data"][0]["id"] != MODEL:
        raise RuntimeError("Live AS1 model differs from the Ampere canary")
    with urllib.request.urlopen(LIVE_ENGINE + "/metrics", timeout=10) as response:
        metrics = response.read().decode()
    active = re.findall(r"^vllm:num_requests_(?:running|waiting)(?:\{[^\n]*\})? (\S+)",
                        metrics, re.MULTILINE)
    if len(active) < 2 or any(float(value) != 0 for value in active):
        raise RuntimeError("Ampere qualification requires an idle AS1")
    launcher = Path("/opt/vllm/vllm-engine.sh").read_text()
    for arm in ("A", "B"):
        render_engine_script(arm, launcher)
    recovery_unit = f"vllm-ab-restore-{TAG}"
    sh("systemd-run", f"--unit={recovery_unit}", "--on-active=65m",
       sys.executable, str(Path(__file__).resolve()), CAND, TAG, "--restore-ampere")

lifted = []
res = {}
gate = None
try:
    for g in GUARDS:
        if os.path.exists(g):
            shutil.copy2(g, str(ROOT / (Path(g).parent.name + ".guard"))); os.remove(g); lifted.append(g)
    sh("systemctl", "daemon-reload")
    order = (("B1", "B"), ("A1", "A"), ("A2", "A"), ("B2", "B")) if (sys.argv[3] if len(sys.argv) > 3 else os.environ.get("VAB_ORDER")) == "BAAB" else         (("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A"))
    for tag, n in order:
        kv = engine(n)
        res[tag] = dict(measure(tag), kv=kv)
        if AMPERE:
            res[tag].update(ampere_canary.long_context(ENG, MODEL, fixtures))
            res[tag]["capacity"] = kv
            (ROOT / "report.json").write_text(json.dumps(res, indent=2) + "\n")
            print("AMPERE", tag, json.dumps(res[tag]), flush=True)
    for k in ("single_tok_s", "pair_aggregate_tok_s", "acceptance"):
        a = (res["A1"][k] + res["A2"][k]) / 2; b = (res["B1"][k] + res["B2"][k]) / 2
        print("SUMMARY %s %s: A %.4g B %.4g  B/A %+.2f%%" % (TAG, k, a, b, 100 * (b / a - 1)), flush=True)
    json.dump(res, open(ROOT / "report.json", "w"), indent=1)
    print("REPORT", json.dumps(res), flush=True)
    if AMPERE:
        gate = ampere_canary.evaluate(res)
finally:
    restore(lifted, verify=AMPERE)
    if AMPERE:
        sh("systemctl", "stop", recovery_unit + ".timer", check=False)

if AMPERE:
    receipt = {"candidate": CAND, "control": PROD, **gate}
    (ROOT / "ampere-gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("AMPERE_GATE", json.dumps(receipt), flush=True)
    sys.exit(0 if gate["passed"] else 2)
