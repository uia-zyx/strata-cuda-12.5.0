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
import time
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


def one_request(url, model, key, max_tokens, timeout, request_id):
    start = time.perf_counter()
    # Vary the first message so a repeated run is not merely a cached answer.
    prompt = (f"Benchmark case {request_id}. List and briefly explain 50 different "
              "practical ways to reduce wasted work in a computer program. "
              "Use one numbered line per idea; continue until the output limit.")
    try:
        data = api_request(url, "/v1/chat/completions", key=key, timeout=timeout,
                           body={"model": model, "messages": [{"role": "user", "content": prompt}],
                                 "temperature": 0, "max_tokens": max_tokens, "stream": False})
        if not isinstance(data, dict) or not data.get("choices"):
            raise ValueError("response has no choices")
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        return {"ok": True, "wall_s": time.perf_counter() - start,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "decode_tps": timings.get("predicted_per_second"),
                "prefill_tps": timings.get("prompt_per_second")}
    except (OSError, ValueError, HTTPError, URLError) as exc:
        # Keep prompts, API keys and response content out of the report.
        err = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        return {"ok": False, "wall_s": time.perf_counter() - start, "error": err}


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
            "p95_request_wall_s": percentile, "results": results}


def run_batch(url, model, key, concurrency, max_tokens, timeout, run_id):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one_request, url, model, key, max_tokens, timeout, f"{run_id}-{i}")
                   for i in range(concurrency)]
        results = [f.result() for f in futures]
    return {"concurrency": concurrency, **summarize(results, time.perf_counter() - start)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8791")
    parser.add_argument("--model", default=None, help="active model id from /v1/models")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path)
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
        models = [m["id"] for m in loaded.get("data", []) if isinstance(m.get("id"), str)]
    except (OSError, ValueError, HTTPError, URLError) as exc:
        parser.exit(2, f"Could not list loaded models: {type(exc).__name__}\n")
    model = args.model or (models[0] if len(models) == 1 else None)
    if not model or model not in models:
        parser.error("load a model first and select its id with --model; available: " + ", ".join(models))
    warmup = one_request(args.url, model, key, min(args.max_tokens, 16), args.timeout, "warmup")
    if not warmup["ok"]:
        parser.exit(2, f"Warmup failed: {warmup['error']}\n")
    runs = []
    for level in levels:
        for attempt in range(args.repeat):
            result = run_batch(args.url, model, key, level, args.max_tokens, args.timeout, f"{level}-{attempt}")
            runs.append(result)
            tps = result["aggregate_completion_tps"]
            print(f"C={level} run={attempt + 1}: {result['succeeded']}/{level} OK, "
                  f"{tps:.2f} tok/s" if tps is not None else
                  f"C={level} run={attempt + 1}: {result['succeeded']}/{level} OK, tokens unavailable", flush=True)
    report = {"model": model, "max_tokens": args.max_tokens, "warmup": warmup, "runs": runs}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 1 if any(run["failed"] for run in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
