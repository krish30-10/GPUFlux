"""OpenAI-compatible WSGI gateway and predictive control-loop glue.

The gateway is intentionally single-host and local-network oriented. It routes
chat/embedding requests to configured vLLM replicas, streams responses, tracks
per-model arrivals/queue depth, and exposes fixed-window demand observations.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import ExitStack
from http import HTTPStatus
from http.client import HTTPConnection
from typing import Callable, Mapping
from urllib.parse import urlsplit

from .demand import ModelDemandForecaster
from .orchestration import (
    GPUFluxOrchestrator,
    ModelProfile,
    OrchestrationConfig,
)
from .reconciler import GPUFluxReconciler


class VLLMRequestGateway:
    """WSGI application that routes OpenAI API paths to vLLM replicas.

    Each forwarded request is wrapped in runtime.request_scope() for its full
    streamed lifetime. Queue admission is bounded per model. The gateway does
    not provide user authentication; bind to localhost or place it behind a
    trusted, authenticated reverse proxy.
    """

    def __init__(
        self,
        *,
        runtime,
        routes: Mapping[str, str],
        forecaster: ModelDemandForecaster,
        max_concurrent_requests_per_model: int = 32,
        max_queued_requests_per_model: int = 64,
        queue_wait_timeout_s: float = 5.0,
        upstream_api_key: str | None = None,
        connection_factory: Callable = HTTPConnection,
        clock: Callable[[], float] = time.monotonic,
        stream_chunk_bytes: int = 64 * 1024,
    ) -> None:
        if not routes:
            raise ValueError("at least one API path route is required")
        if set(routes.values()) != set(forecaster.model_ids):
            raise ValueError("gateway routes must cover every forecaster model exactly")
        if any(not path.startswith("/v1/") for path in routes):
            raise ValueError("routes must use OpenAI-compatible /v1/ paths")
        if max_concurrent_requests_per_model < 1 or max_queued_requests_per_model < 0:
            raise ValueError("concurrency must be positive and queue capacity nonnegative")
        if queue_wait_timeout_s <= 0 or stream_chunk_bytes < 1:
            raise ValueError("queue timeout and stream chunk size must be positive")
        for model_id in routes.values():
            if model_id not in runtime.models:
                raise ValueError(f"route references unconfigured model {model_id}")

        self.runtime = runtime
        self.routes = dict(routes)
        self.forecaster = forecaster
        self.max_queued = int(max_queued_requests_per_model)
        self.queue_wait_timeout_s = float(queue_wait_timeout_s)
        self.upstream_api_key = upstream_api_key
        self.connection_factory = connection_factory
        self.clock = clock
        self.stream_chunk_bytes = int(stream_chunk_bytes)
        self._semaphores = {
            model_id: threading.BoundedSemaphore(max_concurrent_requests_per_model)
            for model_id in forecaster.model_ids
        }
        self._lock = threading.RLock()
        self._arrivals = {model_id: 0 for model_id in forecaster.model_ids}
        self._total_arrivals = {model_id: 0 for model_id in forecaster.model_ids}
        self._queued = {model_id: 0 for model_id in forecaster.model_ids}
        self._in_flight = {model_id: 0 for model_id in forecaster.model_ids}
        self._rejected = {model_id: 0 for model_id in forecaster.model_ids}
        self._last_demand_collection_time_s: float | None = None

    def _record_arrival(self, model_id: str) -> None:
        with self._lock:
            self._arrivals[model_id] += 1
            self._total_arrivals[model_id] += 1

    def collect_demand(self, *, timestamp_s: float | None = None):
        """Close one observation window and return online model forecasts."""
        observed_at = self.clock() if timestamp_s is None else timestamp_s
        with self._lock:
            arrivals = dict(self._arrivals)
            queued = dict(self._queued)
            previous_collection = self._last_demand_collection_time_s
            self._last_demand_collection_time_s = float(observed_at)
            self._arrivals = {model_id: 0 for model_id in self.forecaster.model_ids}
        actual_window = (
            None if previous_collection is None
            else float(observed_at) - previous_collection
        )
        return self.forecaster.observe(
            timestamp_s=observed_at,
            arrivals_by_model=arrivals,
            queued_by_model=queued,
            observation_duration_seconds=actual_window,
        )

    def metrics(self) -> dict:
        with self._lock:
            return {
                model_id: {
                    "arrivals_total": self._total_arrivals[model_id],
                    "arrivals_current_window": self._arrivals[model_id],
                    "queued_requests": self._queued[model_id],
                    "in_flight_requests": self._in_flight[model_id],
                    "rejected_requests": self._rejected[model_id],
                    "accepting": any(
                        model_id in state.loaded_models
                        and self.runtime.is_accepting(state.gpu_id, model_id)
                        for state in self.runtime.snapshot()
                    ),
                }
                for model_id in self.forecaster.model_ids
            }

    @staticmethod
    def _read_body(environ) -> bytes:
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except (TypeError, ValueError):
            raise ValueError("invalid Content-Length")
        if length < 0:
            raise ValueError("invalid Content-Length")
        return environ["wsgi.input"].read(length) if length else b""

    def serve(self, *, host: str = "127.0.0.1", port: int = 8080):
        """Run a threaded WSGI server; bind localhost by default.

        Threading is required for the per-model concurrency limits and
        in-flight-aware replica selection to have effect under concurrent load.
        """
        from socketserver import ThreadingMixIn
        from wsgiref.simple_server import WSGIServer, make_server

        class ThreadedWSGIServer(ThreadingMixIn, WSGIServer):
            daemon_threads = True

        return make_server(
            host, port, self, server_class=ThreadedWSGIServer
        )

    def __call__(self, environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")

        if path == "/healthz" and method == "GET":
            payload = json.dumps({"status": "ok"}).encode()
            start_response("200 OK", [("Content-Type", "application/json"),
                                      ("Content-Length", str(len(payload)))])
            return [payload]

        if path == "/_gpuflux/metrics" and method == "GET":
            payload = json.dumps(self.metrics(), sort_keys=True).encode()
            start_response("200 OK", [("Content-Type", "application/json"),
                                      ("Content-Length", str(len(payload)))])
            return [payload]

        model_id = self.routes.get(path)
        if model_id is None:
            payload = json.dumps({"error": {"message": "unknown endpoint"}}).encode()
            start_response("404 Not Found", [("Content-Type", "application/json"),
                                             ("Content-Length", str(len(payload)))])
            return [payload]
        if method != "POST":
            payload = json.dumps({"error": {"message": "method not allowed"}}).encode()
            start_response("405 Method Not Allowed", [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(payload))),
                ("Allow", "POST"),
            ])
            return [payload]

        self._record_arrival(model_id)
        with self._lock:
            if self._queued[model_id] >= self.max_queued:
                self._rejected[model_id] += 1
                payload = json.dumps({"error": {"message": "model request queue is full"}}).encode()
                start_response("503 Service Unavailable", [
                    ("Content-Type", "application/json"),
                    ("Content-Length", str(len(payload))),
                    ("Retry-After", "1"),
                ])
                return [payload]
            self._queued[model_id] += 1

        semaphore = self._semaphores[model_id]
        acquired = semaphore.acquire(timeout=self.queue_wait_timeout_s)
        with self._lock:
            self._queued[model_id] -= 1
        if not acquired:
            with self._lock:
                self._rejected[model_id] += 1
            payload = json.dumps({"error": {"message": "model request queue wait timed out"}}).encode()
            start_response("503 Service Unavailable", [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(payload))),
                ("Retry-After", "1"),
            ])
            return [payload]

        candidates = [
            state for state in self.runtime.snapshot()
            if model_id in state.loaded_models
            and self.runtime.is_accepting(state.gpu_id, model_id)
        ]
        if not candidates:
            semaphore.release()
            with self._lock:
                self._rejected[model_id] += 1
            payload = json.dumps({"error": {"message": "no ready replica is accepting requests"}}).encode()
            start_response("503 Service Unavailable", [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(payload))),
                ("Retry-After", "1"),
            ])
            return [payload]
        selected_gpu = min(candidates, key=lambda state: (state.active_requests, state.gpu_id)).gpu_id
        scope = self.runtime.request_scope(selected_gpu, model_id)
        try:
            upstream_url = scope.__enter__()
            body = self._read_body(environ)
            parsed = urlsplit(upstream_url)
            connection = self.connection_factory(parsed.hostname, parsed.port, timeout=300)
            headers = {}
            content_type = environ.get("CONTENT_TYPE")
            if content_type:
                headers["Content-Type"] = content_type
            accept = environ.get("HTTP_ACCEPT")
            if accept:
                headers["Accept"] = accept
            if self.upstream_api_key:
                headers["Authorization"] = f"Bearer {self.upstream_api_key}"
            query = environ.get("QUERY_STRING", "")
            upstream_path = path + (f"?{query}" if query else "")
            connection.request(method, upstream_path, body=body, headers=headers)
            response = connection.getresponse()
        except Exception as exc:
            try:
                scope.__exit__(type(exc), exc, exc.__traceback__)
            finally:
                semaphore.release()
            with self._lock:
                self._rejected[model_id] += 1
            payload = json.dumps({"error": {"message": "upstream inference service unavailable"}}).encode()
            start_response("502 Bad Gateway", [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(payload))),
            ])
            return [payload]

        status = response.status
        reason = HTTPStatus(status).phrase if status in HTTPStatus._value2member_map_ else "Upstream"
        response_headers = []
        for name, value in response.getheaders():
            if name.lower() in {"connection", "transfer-encoding", "keep-alive", "upgrade"}:
                continue
            response_headers.append((name, value))
        # WSGI servers manage hop-by-hop connection headers themselves.
        start_response(f"{status} {reason}", response_headers)
        with self._lock:
            self._in_flight[model_id] += 1

        def stream():
            try:
                while True:
                    chunk = response.read(self.stream_chunk_bytes)
                    if not chunk:
                        break
                    yield chunk
            finally:
                response.close()
                connection.close()
                scope.__exit__(None, None, None)
                semaphore.release()
                with self._lock:
                    self._in_flight[model_id] -= 1

        return stream()


class PredictiveControlLoop:
    """Connect gateway demand windows, planner decisions and safe reconciliation.

    dry_run defaults to True. The first operational deployment should inspect
    plans in dry-run mode before enabling process mutations.
    """

    def __init__(
        self,
        *,
        gateway: VLLMRequestGateway,
        runtime,
        models: list[ModelProfile],
        orchestrator: GPUFluxOrchestrator | None = None,
        reconciler: GPUFluxReconciler | None = None,
    ) -> None:
        self.gateway = gateway
        self.runtime = runtime
        self.models = list(models)
        self.orchestrator = orchestrator or GPUFluxOrchestrator(
            OrchestrationConfig()
        )
        self.reconciler = reconciler or GPUFluxReconciler()

    def tick(self, *, now_s: float, dry_run: bool = True) -> dict:
        forecasts = self.gateway.collect_demand(timestamp_s=now_s)
        plan = self.orchestrator.plan(
            now_s=now_s,
            models=self.models,
            forecasts=forecasts,
            gpus=self.runtime.snapshot(),
        )
        result = self.reconciler.reconcile(
            plan, self.runtime, dry_run=dry_run
        )
        return {"forecasts": forecasts, "plan": plan, "reconciliation": result}
