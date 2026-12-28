#!/usr/bin/env python3
"""Measure a loaded Strata model through its local OpenAI-compatible API.

No model installation, downloads, or GPU power/clock changes. Run on the Docker
host (where nvidia-smi is also available), or point --url at an authorized host.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import threading
import time
import re
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def api_request(url, path, *, key="", body=None, timeout=300.0):
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url.rstrip("/") + path, data=data, headers=headers)
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def _error_code(error):
    # Report only a recognized classification, never arbitrary server text.
    if not isinstance(error, dict):
        return "server_error"
    code = str(error.get("code") or error.get("type") or "").lower()
    msg = str(error.get("message") or "").lower()
    if "out of memory" in msg or code in ("oom", "cuda_out_of_memory"):
        return "explicit_oom"
    if code in ("queue_wait_timeout", "rate_limit_error", "engine_died", "server_error"):
        return code
    return "server_error"


def stream_request(url, model, key, prompt, max_tokens, timeout, start):
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    req = Request(url.rstrip("/") + "/v1/chat/completions",
                  data=json.dumps(body).encode(), headers=headers)
    first, first_answer, usage, timings, finish, done = None, None, {}, {}, None, False
    answer = []
    with urlopen(req, timeout=timeout) as response:
        for raw in response:
            if time.perf_counter() - start > timeout:
                raise TimeoutError("request deadline exceeded")
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            item = json.loads(data)
            if not isinstance(item, dict):
                raise ValueError("invalid stream chunk")
            if item.get("error"):
                return {"ok": False, "error": _error_code(item["error"]),
                        "wall_s": time.perf_counter()-start, "ttft_s": first}
            if isinstance(item.get("usage"), dict):
                usage = item["usage"]
            if isinstance(item.get("timings"), dict):
                timings = item["timings"]
            for choice in item.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(content, str) and content:
                    if first_answer is None:
                        first_answer = time.perf_counter() - start
                    answer.append(content)
                if first is None and (content or reasoning):
                    first = time.perf_counter() - start
                finish = choice.get("finish_reason") or finish
    if not done or not finish:
        return {"ok": False, "error": "incomplete_stream",
                "wall_s": time.perf_counter()-start, "ttft_s": first}
    return {"ok": True, "wall_s": time.perf_counter()-start,
            "ttft_s": first, "first_answer_s": first_answer,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "decode_tps": timings.get("predicted_per_second"),
            "prefill_tps": timings.get("prompt_per_second"),
            "finish_reason": finish, "_answer": "".join(answer)}


def one_request(url, model, key, max_tokens, timeout, request_id, stream=False, echo=False):
    start = time.perf_counter()
    # Vary the first message so a repeated run is not merely a cached answer.
    sentinel = "STRATA-" + re.sub(r"[^a-zA-Z0-9-]", "", str(request_id))
    prompt = (f"Reply with only this exact text: {sentinel}" if echo else
              f"Benchmark case {request_id}. List and briefly explain 50 different "
              "practical ways to reduce wasted work in a computer program. "
              "Use one numbered line per idea; continue until the output limit.")
    try:
        if stream:
            out = stream_request(url, model, key, prompt, max_tokens, timeout, start)
            answer = out.pop("_answer", "")
        else:
            data = api_request(url, "/v1/chat/completions", key=key, timeout=timeout,
                               body={"model": model, "messages": [{"role": "user", "content": prompt}],
                                     "temperature": 0, "max_tokens": max_tokens, "stream": False})
            if not isinstance(data, dict) or not data.get("choices"):
                raise ValueError("response has no choices")
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            answer = (data["choices"][0].get("message") or {}).get("content", "")
            out = {"ok": True, "wall_s": time.perf_counter() - start,
                   "prompt_tokens": usage.get("prompt_tokens"),
                   "completion_tokens": usage.get("completion_tokens"),
                   "decode_tps": timings.get("predicted_per_second"),
                   "prefill_tps": timings.get("prompt_per_second")}
        if echo and out["ok"]:
            out["echo_exact"] = isinstance(answer, str) and answer.strip() == sentinel
        return out
    except (OSError, ValueError, HTTPError, URLError) as exc:
        # Keep prompts, API keys and response content out of the report.
        err = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        if isinstance(exc, HTTPError):
            try:
                payload = json.loads(exc.read(65536))
                classification = _error_code(payload.get("error"))
                if classification != "server_error":
                    err += ":" + classification
            except (OSError, ValueError, AttributeError):
                pass
        return {"ok": False, "wall_s": time.perf_counter() - start, "error": err}


def _p95(values):
    values = sorted(x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool))
    return values[max(0, (95 * len(values) + 99) // 100 - 1)] if values else None


def native_instance(url, key, instance_id, timeout=2.0):
    """The desktop/Docker gateway uses its own cached engine metrics.
    Do not access or combine another model's records or invent a missing slot.
    """
    state = api_request(url, "/api/native", key=key, timeout=timeout)
    items = [i for i in state.get("instances", []) if isinstance(i, dict)
             and i.get("id") == instance_id and i.get("status") == "ready"]
    return items[0] if len(items) == 1 else None


class LoadTelemetry:
    """Poll the authorized server's read-only metrics; keep only numeric load data."""
    def __init__(self, url, key, interval=0.5, native_id=None):
        self.url, self.key, self.interval = url, key, interval
        self.native_id = native_id
        self.source = "native_cached" if native_id else "engine_metrics"
        self.last_time = None
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def start(self):
        self.thread.start()

    def _sample(self):
        while not self.stop.is_set():
            try:
                if self.native_id:
                    instance = native_instance(self.url, self.key, self.native_id)
                    data = instance.get("metrics") if instance else None
                else:
                    data = api_request(self.url, "/metrics", key=self.key, timeout=2.0)
                if not isinstance(data, dict):
                    self.stop.wait(self.interval)
                    continue
                stamp = data.get("time")
                if stamp is not None and stamp == self.last_time:
                    self.stop.wait(self.interval)
                    continue
                self.last_time = stamp
                live, hw = data.get("live") or {}, data.get("hardware") or {}
                slots = live.get("slots")
                cards = hw.get("gpus")
                item = {k: live[k] for k in ("queued", "waiting", "running", "parallel", "admitting")
                        if type(live.get(k)) is int}
                if isinstance(slots, list):
                    item["slots_busy"] = sum(isinstance(x, dict) and x.get("state") not in (None, "idle") for x in slots)
                if isinstance(cards, list):
                    item["gpu_used_mib"] = {str(c["index"]): round(c["mem_used"] / (1<<20), 1)
                                            for c in cards if isinstance(c, dict) and type(c.get("index")) is int
                                            and type(c.get("mem_used")) in (int, float)}
                if item:
                    self.samples.append(item)
            except (OSError, ValueError, AttributeError, HTTPError, URLError):
                pass
            self.stop.wait(self.interval)

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=3)
        samples = list(self.samples)
        peak = {}
        for x in samples:
            for card, value in x.get("gpu_used_mib", {}).items():
                peak[card] = max(peak.get(card, 0), value)
        return {"source": self.source if samples else None,
                "samples": len(samples), "peak_gpu_used_mib": peak or None,
                **{"peak_" + k: max((x[k] for x in samples if k in x), default=None)
                   for k in ("queued", "waiting", "running", "parallel", "slots_busy", "admitting")}}

def summarize(results, wall_s):
    good = [item for item in results if item["ok"]]
    counts = [item.get("completion_tokens") for item in good]
    complete = bool(counts) and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts)
    latencies = sorted(item["wall_s"] for item in good)
    # Nearest-rank p95, well-defined even for a single request.
    percentile = latencies[max(0, (95 * len(latencies) + 99) // 100 - 1)] if latencies else None
    rates = [item["decode_tps"] for item in good
             if isinstance(item.get("decode_tps"), (int, float)) and item["decode_tps"] > 0]
    return {"requests": len(results), "succeeded": len(good), "failed": len(results) - len(good),
            "wall_s": wall_s, "completion_tokens": sum(counts) if complete else None,
            "aggregate_completion_tps": sum(counts) / wall_s if complete and wall_s > 0 else None,
            "median_engine_decode_tps": statistics.median(rates) if rates else None,
            "p95_request_wall_s": percentile,
            "p95_ttft_s": _p95(item.get("ttft_s") for item in good),
            "p95_first_answer_s": _p95(item.get("first_answer_s") for item in good),
            "echo_exact": sum(item.get("echo_exact") is True for item in good) if any("echo_exact" in item for item in good) else None,
            "results": results}


def run_batch(url, model, key, concurrency, max_tokens, timeout, run_id, *, stream=False, telemetry=False, echo=False, native_id=None):
    monitor = LoadTelemetry(url, key, native_id=native_id) if telemetry else None
    if monitor:
        monitor.start()
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            barrier = threading.Barrier(concurrency)
            def run(i):
                barrier.wait(timeout=10)
                return one_request(url, model, key, max_tokens, timeout, f"{run_id}-{i}", stream, echo)
            futures = [executor.submit(run, i) for i in range(concurrency)]
            results = [f.result() for f in futures]
        elapsed = time.perf_counter() - start
    finally:
        metrics = monitor.finish() if monitor else None
    return {"concurrency": concurrency, **summarize(results, elapsed), "telemetry": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8791")
    parser.add_argument("--model", default=None, help="active model id from /v1/models")
    parser.add_argument("--concurrency", default="1,2,4,8,16,32")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-stream", action="store_true", help="legacy non-streaming (TTFT unavailable)")
    parser.add_argument("--no-telemetry", action="store_true", help="do not poll read-only /metrics")
    parser.add_argument("--echo-check", action="store_true", help="separate exact per-client sentinel test instead of throughput prompt")
    args = parser.parse_args()
    try:
        levels = [int(x) for x in args.concurrency.split(",")]
    except ValueError:
        parser.error("--concurrency must be a comma-separated list of integers")
    if not levels or any(n < 1 or n > 64 for n in levels):
        parser.error("--concurrency must be 1..64")
    if not (1 <= args.repeat <= 20 and 1 <= args.max_tokens <= 4096 and 0 < args.timeout <= 3600):
        parser.error("repeat, max-tokens or timeout out of bounds")
    key = os.environ.get("STRATA_BENCH_API_KEY", "")
    try:
        loaded = api_request(args.url, "/v1/models", key=key, timeout=args.timeout)
        rows = [m for m in loaded.get("data", []) if isinstance(m, dict) and isinstance(m.get("id"), str)]
        models = [m["id"] for m in rows]
        canonical = [m["id"] for m in rows if not m.get("alias_of") and not (m.get("meta") or {}).get("pool")]
    except (OSError, ValueError, HTTPError, URLError) as exc:
        parser.exit(2, f"Could not list loaded models: {type(exc).__name__}\n")
    model = args.model or (canonical[0] if len(canonical) == 1 else None)
    if not model or model not in models:
        parser.error("load a model first and select its id with --model; available: " + ", ".join(models))
    row = next(m for m in rows if m["id"] == model)
    native_id = (row.get("meta") or {}).get("instanceId")
    # /api/native is specific to the Strata UI. Never query it by guessing at a
    # foreign API; the /v1/models metadata identifies the exact loaded instance.
    if not isinstance(native_id, str):
        native_id = None
    warmup = one_request(args.url, model, key, min(args.max_tokens, 16), args.timeout, "warmup", not args.no_stream)
    if not warmup["ok"]:
        parser.exit(2, f"Warmup failed: {warmup['error']}\n")
    runs = []
    for level in levels:
        for attempt in range(args.repeat):
            result = run_batch(args.url, model, key, level, args.max_tokens, args.timeout, f"{level}-{attempt}",
                               stream=not args.no_stream, telemetry=not args.no_telemetry, echo=args.echo_check, native_id=native_id)
            runs.append(result)
            tps = result["aggregate_completion_tps"]
            print(f"C={level} run={attempt + 1}: {result['succeeded']}/{level} OK, "
                  f"{tps:.2f} tok/s" if tps is not None else
                  f"C={level} run={attempt + 1}: {result['succeeded']}/{level} OK, tokens unavailable", flush=True)
    try:
        if native_id:
            inst = native_instance(args.url, key, native_id, timeout=min(5,args.timeout)) or {}
            live = (inst.get("metrics") or {}).get("live") or {}
            capacity = {"requested": inst.get("parallel"), "serving": live.get("parallel")}
            capacity = {k:v for k,v in capacity.items() if type(v) is int}
        else:
            status = api_request(args.url, "/v1/status", key=key, timeout=min(5, args.timeout))
            capacity = {k: v for k,v in (status.get("concurrency") or {}).items() if k in ("serving","requested") and type(v) is int}
    except (OSError, ValueError, AttributeError, HTTPError, URLError):
        capacity = None
    report = {"model": model, "max_tokens": args.max_tokens, "stream": not args.no_stream,
              "echo_check": args.echo_check, "server_capacity": capacity, "warmup": warmup, "runs": runs}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 1 if any(run["failed"] or (args.echo_check and run["echo_exact"] != run["requests"]) for run in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
