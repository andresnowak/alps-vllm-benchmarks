#!/usr/bin/env python3
"""Serve vLLM's Mooncake prefill/decode proxy with the endpoints this harness needs.

tools/vllm-proxy/mooncake_connector_proxy.py is a copy of vLLM v0.31.0
examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py (db9527a), with the
changes marked "alps-vllm-benchmarks:" (prefill wait and retry, decode retry); the vLLM
package does not install it. The harness also needs two endpoints that it lacks:

- GET /health: 200 once the proxy knows the prefill instances and every backend is healthy;
  serve.sbatch waits on it.
- POST /tokenize: forwarded to a decode instance; benchmark.py checks token counts with it.

Arguments are the upstream proxy's: --prefill URL BOOTSTRAP_PORT --decode URL --host --port.
PD_PROXY_WORKERS sets the number of proxy processes (default 4).
"""

from __future__ import annotations

import ctypes
import importlib.util
import multiprocessing
import os
import signal
import socket
from pathlib import Path

import uvicorn
from fastapi import Request
from fastapi.responses import JSONResponse, Response

PROXY = Path(__file__).resolve().parents[1] / "tools" / "vllm-proxy" / "mooncake_connector_proxy.py"
spec = importlib.util.spec_from_file_location("mooncake_connector_proxy", PROXY)
assert spec and spec.loader
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)
app = proxy.app

# uvicorn closes an idle client connection after 5 s by default, but the benchmark client
# (aiohttp in vllm bench serve) keeps idle connections for longer and sends on them. With
# Poisson arrivals, connections are idle often, and 33 of 1800 requests at 30 req/s failed with
# "Connection reset by peer" before any response (job 5491002). Keep idle connections open
# longer than the client does, so the client always closes them first.
CLIENT_KEEP_ALIVE_S = 75

# One proxy process is one asyncio loop on one core, and it relays every streamed token. In
# busy phases it used a full core, and Chonk PD sweeps stopped near 13k output tokens/s with
# any prefill or decode setup (jobs 5489503-5489505, 5491999). Several processes listen on the same
# port with SO_REUSEPORT, and the kernel spreads client connections across them. Each process
# has its own backend clients and round-robin; the proxy step has 8 CPUs.
WORKERS = int(os.environ.get("PD_PROXY_WORKERS", "4"))


@app.get("/health")
async def health() -> Response:
    if not app.state.ready.is_set():
        return JSONResponse({"status": "waiting for prefill instances"}, status_code=503)
    for backend in app.state.prefill_clients + app.state.decode_clients:
        try:
            response = await backend["client"].get("/health")
        except Exception as error:  # noqa: BLE001 - any backend failure means not healthy
            return JSONResponse({"status": f"backend unreachable: {error}"}, status_code=503)
        if response.status_code != 200:
            return JSONResponse({"status": "backend unhealthy"}, status_code=503)
    return JSONResponse({"status": "ok"})


@app.post("/tokenize")
async def tokenize(request: Request) -> Response:
    client = app.state.decode_clients[0]["client"]
    response = await client.post("/tokenize", content=await request.body(),
                                 headers={"Content-Type": "application/json"})
    return Response(response.content, response.status_code, media_type="application/json")


# Run one proxy process on its own SO_REUSEPORT socket.
def serve() -> None:
    args = proxy.global_args
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind((args.host, args.port))
    config = uvicorn.Config(app, timeout_keep_alive=CLIENT_KEEP_ALIVE_S)
    uvicorn.Server(config).run(sockets=[sock])


# Run an extra proxy process. uvicorn ends the parent by re-raising SIGTERM, so exit handlers
# do not stop the workers; the kernel sends them SIGTERM when the parent dies instead.
def serve_worker() -> None:
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    serve()


if __name__ == "__main__":
    # The upstream lifespan reads the module global global_args.
    proxy.global_args = proxy.parse_args()
    # Forked workers inherit global_args.
    workers = [
        multiprocessing.get_context("fork").Process(target=serve_worker)
        for _ in range(WORKERS - 1)
    ]
    for worker in workers:
        worker.start()
    serve()
