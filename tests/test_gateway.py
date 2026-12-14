import io
import json
from contextlib import contextmanager

import pytest

from gpuflux.demand import DemandForecasterConfig, ModelDemandForecaster
from gpuflux.gateway import PredictiveControlLoop, VLLMRequestGateway
from gpuflux.orchestration import GPUState, ModelProfile


class FakeRuntime:
    def __init__(self):
        self.models = {
            "chat": type("Spec", (), {"gpu_id": 0, "port": 8100})(),
            "embed": type("Spec", (), {"gpu_id": 1, "port": 8101})(),
        }
        self.loaded = {0: ("chat",), 1: ("embed",)}
        self.accepting = {("chat", 0): True, ("embed", 1): True}
        self.active = {0: True, 1: True}
        self.in_flight = {0: 0, 1: 0}

    @contextmanager
    def request_scope(self, gpu_id, model_id):
        if not self.accepting[(model_id, gpu_id)]:
            raise RuntimeError("not accepting")
        self.in_flight[gpu_id] += 1
        try:
            yield f"http://127.0.0.1:{self.models[model_id].port}"
        finally:
            self.in_flight[gpu_id] -= 1

    def is_accepting(self, gpu_id, model_id):
        return self.accepting[(model_id, gpu_id)]

    def snapshot(self):
        return [
            GPUState(gpu, 24, self.active[gpu], self.loaded[gpu], self.in_flight[gpu])
            for gpu in sorted(self.active)
        ]


def make_gateway(**kwargs):
    runtime = FakeRuntime()
    forecaster = ModelDemandForecaster(
        ["chat", "embed"],
        DemandForecasterConfig(observation_window_seconds=10, forecast_horizon_seconds=30),
    )
    gateway = VLLMRequestGateway(
        runtime=runtime,
        routes={"/v1/chat/completions": "chat", "/v1/embeddings": "embed"},
        forecaster=forecaster,
        **kwargs,
    )
    return gateway, runtime


def call_app(app, path, method="GET", body=b""):
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    result = app({
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": "",
        "CONTENT_LENGTH": str(len(body)),
        "CONTENT_TYPE": "application/json",
        "wsgi.input": io.BytesIO(body),
    }, start_response)
    return captured, b"".join(result)


def test_health_metrics_and_unknown_route_endpoints():
    gateway, _ = make_gateway()
    response, body = call_app(gateway, "/healthz")
    assert response["status"] == "200 OK"
    assert json.loads(body) == {"status": "ok"}
    response, body = call_app(gateway, "/v1/not-real", method="POST")
    assert response["status"] == "404 Not Found"
    response, body = call_app(gateway, "/_gpuflux/metrics")
    assert response["status"] == "200 OK"
    assert "chat" in json.loads(body)


def test_demand_window_counts_arrivals_and_queue_snapshot():
    gateway, _ = make_gateway()
    gateway._record_arrival("chat")
    gateway._record_arrival("chat")
    forecasts = gateway.collect_demand(timestamp_s=100)
    by_model = {forecast.model_id: forecast for forecast in forecasts}
    assert by_model["chat"].demand_units == pytest.approx(0.2)
    assert by_model["embed"].demand_units == 0
    next_forecasts = gateway.collect_demand(timestamp_s=110)
    assert {f.model_id: f.demand_units for f in next_forecasts} == {
        "chat": 0, "embed": 0
    }


def test_control_loop_builds_dry_run_plan_from_gateway_and_runtime():
    gateway, runtime = make_gateway()
    gateway._record_arrival("chat")
    loop = PredictiveControlLoop(
        gateway=gateway,
        runtime=runtime,
        models=[
            ModelProfile("chat", 8, 10, min_replicas=1),
            ModelProfile("embed", 8, 10, min_replicas=1),
        ],
    )
    result = loop.tick(now_s=100, dry_run=True)
    assert result["reconciliation"].completed
    assert not result["reconciliation"].applied
    assert result["plan"].target_time_s == 130


def test_routes_must_cover_all_forecaster_models():
    runtime = FakeRuntime()
    forecaster = ModelDemandForecaster(["chat", "embed"])
    with pytest.raises(ValueError, match="cover every"):
        VLLMRequestGateway(
            runtime=runtime,
            routes={"/v1/chat/completions": "chat"},
            forecaster=forecaster,
        )
