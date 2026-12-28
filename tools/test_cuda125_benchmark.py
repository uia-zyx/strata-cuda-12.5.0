"""Local API test for the CUDA 12.5 concurrency benchmark (no GPU needed)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import unittest

spec = importlib.util.spec_from_file_location("benchmark_cuda125", Path(__file__).parent / "docker" / "benchmark_cuda125.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkTest(unittest.TestCase):
    def test_summary_does_not_invent_missing_tokens(self):
        results = [{"ok": True, "wall_s": 1.0, "completion_tokens": None},
                   {"ok": False, "wall_s": 0.1, "error": "HTTP 503"}]
        out = bench.summarize(results, 1.0)
        self.assertEqual(out["succeeded"], 1)
        self.assertEqual(out["failed"], 1)
        self.assertIsNone(out["aggregate_completion_tps"])

    def test_aggregate_is_not_the_sum_of_per_request_rates(self):
        results = [{"ok": True, "wall_s": 2.0, "completion_tokens": 20, "decode_tps": 11},
                   {"ok": True, "wall_s": 3.0, "completion_tokens": 30, "decode_tps": 12}]
        out = bench.summarize(results, 4.0)
        self.assertEqual(out["aggregate_completion_tps"], 12.5)
        self.assertEqual(out["median_engine_decode_tps"], 11.5)
        self.assertEqual(out["p95_request_wall_s"], 3.0)

    def test_two_requests_reach_the_local_api_concurrently(self):
        barrier = threading.Barrier(2, timeout=5)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions" or body["model"] != "example":
                    self.send_error(400)
                    return
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    self.send_error(503)
                    return
                data = json.dumps({"choices": [{"message": {"content": "ok"}}],
                                   "usage": {"completion_tokens": 10}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = bench.run_batch(f"http://127.0.0.1:{server.server_port}", "example", "", 2, 10, 10, "run")
            self.assertEqual(result["succeeded"], 2)
            self.assertEqual(result["completion_tokens"], 20)
            self.assertGreater(result["aggregate_completion_tps"], 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_streaming_many_clients_ttft_telemetry_and_echo(self):
        for concurrency in (1, 2, 4, 8, 16, 32):
            barrier = threading.Barrier(concurrency, timeout=10)
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass
                def do_GET(self):
                    data = json.dumps({"live": {"queued": 3, "waiting": 2, "parallel": 8,
                        "slots": [{"state": "decoding"}, {"state": "idle"}]},
                        "hardware": {"gpus": [{"index": 0, "mem_used": 20 << 20},
                                                 {"index": 1, "mem_used": 30 << 20}]}}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data)
                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    barrier.wait()
                    assert body["stream_options"] == {"include_usage": True}
                    answer = body["messages"][0]["content"].rsplit(": ", 1)[1]
                    self.send_response(200); self.send_header("Content-Type","text/event-stream")
                    self.end_headers()
                    items = [{"choices":[{"delta":{"role":"assistant"}}]},
                             {"choices":[{"delta":{"reasoning_content":"think"}}]},
                             {"choices":[{"delta":{"content":answer}}]},
                             {"choices":[{"delta":{},"finish_reason":"stop"}]},
                             {"choices":[],"usage":{"completion_tokens":9,"prompt_tokens":4}}]
                    self.wfile.write(b": keep-alive\n\n")
                    for item in items:
                        self.wfile.write(b"data: "+json.dumps(item).encode()+b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            class Server(ThreadingHTTPServer):
                request_queue_size = 128
            server = Server(("127.0.0.1", 0), Handler)
            t = threading.Thread(target=server.serve_forever, daemon=True); t.start()
            try:
                result = bench.run_batch(f"http://127.0.0.1:{server.server_port}", "example", "",
                                         concurrency, 32, 12, "fixture", stream=True, telemetry=True, echo=True)
                self.assertEqual(result["succeeded"], concurrency)
                self.assertEqual(result["echo_exact"], concurrency)
                self.assertEqual(result["completion_tokens"], concurrency * 9)
                self.assertIsNotNone(result["p95_ttft_s"])
                self.assertGreaterEqual(result["p95_first_answer_s"], result["p95_ttft_s"])
                self.assertEqual(result["telemetry"]["peak_gpu_used_mib"], {"0":20.0,"1":30.0})
                self.assertEqual(result["telemetry"]["peak_parallel"], 8)
            finally:
                server.shutdown(); server.server_close(); t.join(timeout=5)

    def test_native_gateway_telemetry_uses_only_selected_instance(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_GET(self):
                if self.path != "/api/native":
                    self.send_error(404); return
                payload = {"instances":[
                    {"id":"selected", "status":"ready","parallel":8,
                     "metrics":{"time":1,"live":{"queued":4,"parallel":8,"running":8},
                                "hardware":{"gpus":[{"index":0,"mem_used":20<<20},{"index":1,"mem_used":30<<20}]}}},
                    {"id":"other","status":"ready","parallel":99,
                     "metrics":{"time":1,"live":{"queued":99,"parallel":99},
                                "hardware":{"gpus":[{"index":0,"mem_used":999<<20}]}}}]}
                data=json.dumps(payload).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        try:
            url=f"http://127.0.0.1:{server.server_port}"
            mon=bench.LoadTelemetry(url,"",interval=0.01,native_id="selected")
            mon.start()
            for _ in range(50):
                if mon.samples:break
                threading.Event().wait(0.01)
            threading.Event().wait(0.05)
            result=mon.finish()
            self.assertEqual(result["source"],"native_cached")
            self.assertEqual(result["samples"],1)  # cached duplicate timestamps are not new observations
            self.assertEqual(result["peak_queued"],4)
            self.assertEqual(result["peak_parallel"],8)
            self.assertEqual(result["peak_gpu_used_mib"],{"0":20.0,"1":30.0})
            self.assertIsNone(bench.native_instance(url,"","not-found"))
        finally:
            server.shutdown();server.server_close();t.join(timeout=5)

    def test_explicit_oom_and_truncated_stream_are_not_success(self):
        for payload, expected in ((b'data: {"error":{"message":"CUDA out of memory"}}\n\n', "explicit_oom"),
                                  (b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n', "incomplete_stream")):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args): pass
                def do_POST(self):
                    self.rfile.read(int(self.headers["Content-Length"]))
                    self.send_response(200); self.end_headers(); self.wfile.write(payload)
            server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
            t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            try:
                result=bench.one_request(f"http://127.0.0.1:{server.server_port}","model","",32,5,"test",True)
                self.assertFalse(result["ok"]); self.assertEqual(result["error"],expected)
            finally:
                server.shutdown();server.server_close();t.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
