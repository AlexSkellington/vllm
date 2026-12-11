"""Check isolated Qwen4 inference, streaming, tool JSON, and context retrieval."""

import json
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


URL = "http://127.0.0.1:18200"
MODEL = "Qwen4-35B-A3B-AS1-Canary"


def response(path, payload=None, timeout=20):
    data = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request(URL + path, data=data, headers={"Content-Type": "application/json"}),
                   timeout=timeout)


def chat(prompt, **kwargs):
    return {
        "model": MODEL, "temperature": 0, "max_tokens": 80,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    } | kwargs


def complete(payload, timeout=60):
    with response("/v1/chat/completions", payload, timeout) as reply:
        result = json.load(reply)
    assert result["model"] == MODEL
    return result


def wait_ready(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with response("/health", timeout=3) as reply:
                assert reply.status == 200
            with response("/v1/models", timeout=5) as reply:
                return next(row for row in json.load(reply)["data"] if row["id"] == MODEL)
        except (URLError, TimeoutError, StopIteration):
            time.sleep(3)
    raise TimeoutError("Qwen4 candidate did not become healthy inside the startup budget")


def main():
    model = wait_ready(float(sys.argv[1]) if len(sys.argv) > 1 else 480)
    print(json.dumps({"check": "load", "model": model["id"],
                      "context": model.get("max_model_len")}), flush=True)

    payload = chat("Print the integer 73481. Your reply should contain only the digits.",
                   stream=True, stream_options={"include_usage": True})
    start = time.monotonic()
    first = None
    parts = []
    done = False
    with response("/v1/chat/completions", payload, 70) as reply:
        for raw in reply:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                done = True
                break
            if not line.startswith("data: "):
                continue
            packet = json.loads(line[6:])
            assert packet["model"] == MODEL
            for choice in packet.get("choices", ()):
                if content := choice.get("delta", {}).get("content"):
                    if first is None:
                        first = time.monotonic()
                    parts.append(content)
    assert done and first is not None and "73481" in "".join(parts)
    print(json.dumps({"check": "stream", "ttft_s": first - start}), flush=True)

    tool = {"type": "function", "function": {
        "name": "lookup_ticket", "description": "Look up a single ticket by its exact ID.",
        "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}},
                       "required": ["ticket_id"], "additionalProperties": False},
    }}
    result = complete(chat("Call lookup_ticket with ticket_id AS1-36 now.",
                           tools=[tool], tool_choice="auto", max_tokens=128))
    calls = result["choices"][0]["message"].get("tool_calls") or []
    assert len(calls) == 1 and calls[0]["function"]["name"] == "lookup_ticket"
    assert json.loads(calls[0]["function"]["arguments"]) == {"ticket_id": "AS1-36"}
    print(json.dumps({"check": "tool_call", "parsed": True}), flush=True)

    records = [
        f"Routine log {n:04d}. The laboratory completed a regular calibration run."
        for n in range(850)
    ]
    records[580] += " The current sample label is BOREALIS-7421."
    marker = "Records follow.\n" + "\n".join(records) + "\nWhat is the current sample label?"
    start = time.monotonic()
    result = complete(chat(marker), 200)
    prompt_tokens = result["usage"]["prompt_tokens"]
    assert prompt_tokens >= 8192
    assert "BOREALIS-7421" in result["choices"][0]["message"]["content"]
    print(json.dumps({"check": "context_retrieval", "tokens": prompt_tokens,
                      "total_s": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
