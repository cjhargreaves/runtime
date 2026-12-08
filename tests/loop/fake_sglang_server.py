"""A stand-in for sglang.launch_server: the endpoints the SGLang adapter calls, no model."""

from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--model-path", required=True)
parser.add_argument("--max-running-requests", type=int, default=None)
parser.add_argument("--chunked-prefill-size", type=int, default=None)
parser.add_argument("--mem-fraction-static", type=float, default=None)
args, _ = parser.parse_known_args()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_: object) -> None:
        pass

    def reply(self, payload: object, content_type: str = "application/json") -> None:
        body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.reply("ok", "text/plain")
        elif self.path == "/get_server_info":
            context = os.environ.get("FAKE_SGLANG_CONTEXT_LENGTH")
            self.reply({"version": "0.5.23", "max_running_requests": args.max_running_requests,
                        "chunked_prefill_size": args.chunked_prefill_size,
                        "mem_fraction_static": args.mem_fraction_static,
                        "context_length": int(context) if context else None})
        elif self.path == "/get_model_info":
            self.reply({"model_path": args.model_path})
        elif self.path == "/metrics":
            self.reply('sglang:num_running_reqs{tp_rank="0"} 0.0\nsglang:num_queue_reqs{tp_rank="0"} 0.0\n',
                       "text/plain")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path == "/flush_cache":
            self.reply("flushed", "text/plain")
        elif self.path == "/generate":
            ids = request.get("input_ids")
            if ids is not None and not all(isinstance(t, int) for prompt in ids for t in prompt):
                self.send_error(400, "input_ids must be lists of token ids")
                return
            received = time.time()
            self.reply([{"text": "", "meta_info": {
                "completion_tokens": params["max_new_tokens"], "request_received_ts": received,
                "first_token_latency": 0.01, "e2e_latency": 0.02}}
                for params in request["sampling_params"]])
        else:
            self.send_error(404)


HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
