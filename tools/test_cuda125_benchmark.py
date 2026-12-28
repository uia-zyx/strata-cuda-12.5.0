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


if __name__ == "__main__":
    unittest.main()
