# SPDX-License-Identifier: Apache-2.0
"""Local test server and client shared by the validation and benchmark commands."""

import hashlib
import json
import math
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from prepare import MODEL, check


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def digest(data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def cosine(a, b):
    dot = math.fsum(x*y for x, y in zip(a, b, strict=True))
    return min(1.0, max(-1.0, dot / (math.hypot(*a) * math.hypot(*b))))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Refusing to follow a redirect from a local endpoint")


HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


@dataclass(frozen=True)
class Engine:
    port: int
    model: str = MODEL

    def url(self, route):
        require(1 <= self.port <= 65535, "Invalid TCP port")
        return f"http://127.0.0.1:{self.port}/v1/{route}"

    def embed(self, payload, counts, dimensions=1024, *, reject=False):
        body = {"input": payload, "model": self.model}
        if dimensions != 1024:
            body["dimensions"] = dimensions
        req = urllib.request.Request(
            self.url("embeddings"),
            data=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter_ns()
        try:
            with HTTP.open(req, timeout=480) as res:
                code = res.status
                result = json.load(res)
        except urllib.error.HTTPError as err:
            if not reject or err.code != 400:
                raise
            error = json.load(err).get("error", {})
            require(error.get("type") == "finite_request_error", "Unexpected HTTP 400")
            return [], {"status": 400, "tokens": counts}
        ns = time.perf_counter_ns() - start
        require(not reject and code == 200, f"Unexpected HTTP status {code}")
        usage = result["usage"]
        require(usage["prompt_tokens"] == usage["total_tokens"] == sum(counts),
                f"Token mismatch: got {usage}, expected {counts}")
        require([x["index"] for x in result["data"]] == list(range(len(counts))),
                "Output count or order mismatch")
        vectors = [x["embedding"] for x in result["data"]]
        require(all(len(x) == dimensions and all(map(math.isfinite, x)) for x in vectors),
                "Wrong dimensions or nonfinite embedding")
        error = max(abs(math.hypot(*x) - 1) for x in vectors)
        require(error < 2e-6, f"L2 error {error}")
        return vectors, {
            "status": code, "tokens": usage["total_tokens"], "rows": len(vectors),
            "dimensions": dimensions, "norm_error": error, "ns": ns,
            "vector_sha256": digest(vectors),
        }


def wait_ready(engine, proc):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        require(proc.poll() is None, "loom-serve exited during startup")
        try:
            with HTTP.open(engine.url("status"), timeout=3) as response:
                data = json.load(response)
        except OSError:
            time.sleep(0.1)
            continue
        model = next((row for row in data["data"] if row["id"] == engine.model), None)
        if model:
            loom = model["loom"]
            require(loom["registration"] != "failed", str(loom.get("error")))
            if loom["registration"] == "ready":
                report = loom["compilation"]
                require(report["commands"] == 30 and report["errors"] == 0,
                        "Unexpected program or compiler error")
                require(proc.poll() is None, "Test listener exited")
                print(f"Ready on loopback port {engine.port}, "
                      "26 embedding stages + 4 Q8_0 placement commands", file=sys.stderr)
                return
        time.sleep(0.1)
    raise TimeoutError("Model did not become ready in 120 seconds")


def interrupt(signum, frame):
    raise KeyboardInterrupt


@contextmanager
def temporary_server(directory: Path, device: str):
    """Start one checked runtime, using no persistent system service."""
    check(directory)
    binary = Path(sys.executable).with_name("loom-serve")
    require(binary.is_file(), "Run with the Python environment that installed hrx-loom")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        engine = Engine(reservation.getsockname()[1])
    cmd = [
        str(binary), "--model=" + str(directory.resolve() / "serve.json"),
        "--device=" + device, "--pool_backing=fixed", "--workers=4",
        f"--listen=127.0.0.1:{engine.port}", "--heartbeat_ms=0",
    ]
    handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        with subprocess.Popen(cmd, stdout=sys.stderr, start_new_session=True) as proc:
            try:
                wait_ready(engine, proc)
                yield engine
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(120)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
    finally:
        for s, previous in handlers.items():
            signal.signal(s, previous)
