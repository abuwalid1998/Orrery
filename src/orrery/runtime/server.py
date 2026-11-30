"""Model serving runtime — implements the standard Orrery serving contract.

Endpoints (identical for local processes, Docker containers and Kubernetes pods):

    GET  /health/live     process is up
    GET  /health/ready    model loaded and smoke-tested
    GET  /v1/metadata     model identity, flavor, signature, contract
    POST /v1/predict      {"inputs": {...} | [{...}, ...]}
    GET  /metrics         Prometheus exposition

    python -m orrery.runtime.server --model-dir ./model --port 9001
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path
from typing import Any

import jsonschema
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from ..ml.flavors import load_predictor
from ..ml.package import contract_from_signature


def _err(status: int, code: str, message: str, details: Any = None, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details,
                                                               "request_id": request_id}})


def validation_errors(validator: jsonschema.Draft202012Validator, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = []
    for i, rec in enumerate(records):
        for e in validator.iter_errors(rec):
            errors.append({"record": i, "field": ".".join(str(p) for p in e.path) or None, "message": e.message})
            if len(errors) >= 20:
                return errors
    return errors


def create_app(model_dir: str, deployment: str = "local", model_version: str = "?", concurrency: int = 8,
               timeout_s: float = 30.0) -> FastAPI:
    app = FastAPI(title=f"Orrery runtime · {deployment}", docs_url=None, redoc_url=None)
    state: dict[str, Any] = {"ready": False, "error": None}
    reg = CollectorRegistry()
    req_count = Counter("orrery_runtime_requests_total", "Prediction requests", ["status"], registry=reg)
    latency = Histogram("orrery_runtime_latency_seconds", "Prediction latency", registry=reg,
                        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
    sem = asyncio.Semaphore(concurrency)

    try:
        predictor = load_predictor(model_dir)
        contract = contract_from_signature(predictor.manifest.get("signature", {}))
        validator = jsonschema.Draft202012Validator(contract["record_schema"])
        example = predictor.manifest.get("input_example")
        if example:
            predictor.predict([example])  # smoke test before reporting ready
        state.update(ready=True, predictor=predictor, contract=contract, validator=validator, loaded_at=time.time())
    except Exception as e:  # noqa: BLE001
        state["error"] = f"{type(e).__name__}: {e}"

    @app.get("/health/live")
    def live():
        return {"status": "alive", "pid": os.getpid()}

    @app.get("/health/ready")
    def ready():
        if not state["ready"]:
            return _err(503, "not_ready", state["error"] or "model not loaded")
        return {"status": "ready", "deployment": deployment, "model_version": model_version}

    @app.get("/v1/metadata")
    def meta():
        if not state["ready"]:
            return _err(503, "not_ready", state["error"] or "model not loaded")
        m = state["predictor"].manifest
        return {"deployment": deployment, "model_version": model_version, "flavor": m.get("flavor"),
                "task_type": m.get("task_type"), "classes": m.get("classes"), "signature": m.get("signature"),
                "input_example": m.get("input_example"), "contract": state["contract"]}

    @app.post("/v1/predict")
    async def predict(request: Request):
        t0 = time.perf_counter()
        if not state["ready"]:
            req_count.labels("503").inc()
            return _err(503, "not_ready", state["error"] or "model not loaded")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            req_count.labels("400").inc()
            return _err(400, "invalid_json", "request body must be valid JSON")
        rid = body.get("request_id") if isinstance(body, dict) else None
        if not isinstance(body, dict) or "inputs" not in body:
            req_count.labels("422").inc()
            return _err(422, "contract_violation", "body must be an object with an `inputs` field", request_id=rid)
        inputs = body["inputs"]
        single = isinstance(inputs, dict)
        records = [inputs] if single else inputs
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            req_count.labels("422").inc()
            return _err(422, "contract_violation", "`inputs` must be an object or a list of objects", request_id=rid)
        if len(records) > state["contract"]["max_batch_size"]:
            req_count.labels("413").inc()
            return _err(413, "batch_too_large", f"max batch size is {state['contract']['max_batch_size']}", request_id=rid)
        errs = validation_errors(state["validator"], records)
        if errs:
            req_count.labels("422").inc()
            return _err(422, "contract_violation", "request does not match the deployment contract", errs, rid)
        try:
            async with sem:
                outputs = await asyncio.wait_for(asyncio.to_thread(state["predictor"].predict, records), timeout_s)
        except asyncio.TimeoutError:
            req_count.labels("504").inc()
            return _err(504, "timeout", f"inference exceeded {timeout_s}s", request_id=rid)
        except Exception as e:  # noqa: BLE001
            req_count.labels("500").inc()
            return _err(500, "inference_error", f"{type(e).__name__}: {e}", request_id=rid)
        dt = time.perf_counter() - t0
        latency.observe(dt)
        req_count.labels("200").inc()
        return {"outputs": outputs[0] if single else outputs, "model_version": model_version,
                "latency_ms": round(dt * 1000, 3)}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Orrery model serving runtime")
    ap.add_argument("--model-dir", default=os.environ.get("ORRERY_MODEL_DIR", "/model"))
    ap.add_argument("--host", default=os.environ.get("ORRERY_RUNTIME_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ORRERY_RUNTIME_PORT", "9000")))
    ap.add_argument("--deployment", default=os.environ.get("ORRERY_DEPLOYMENT", "local"))
    ap.add_argument("--model-version", default=os.environ.get("ORRERY_MODEL_VERSION", "?"))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("ORRERY_CONCURRENCY", "8")))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("ORRERY_TIMEOUT_S", "30")))
    a = ap.parse_args(argv)
    if not Path(a.model_dir).exists():
        raise SystemExit(f"model dir not found: {a.model_dir}")
    app = create_app(a.model_dir, a.deployment, a.model_version, a.concurrency, a.timeout)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
