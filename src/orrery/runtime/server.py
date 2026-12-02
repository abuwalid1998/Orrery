"""Model serving runtime — implements the standard Orrery serving contract.

Endpoints (identical for local processes, Docker containers and Kubernetes pods):

    GET  /health/live     process is up
    GET  /health/ready    model loaded and smoke-tested
    GET  /v1/metadata     model identity, flavor, signature, contract
    POST /v1/predict      {"inputs": {...} | [{...}, ...]}
    GET  /metrics         Prometheus exposition

Text-generation (LLM) packages additionally speak the OpenAI wire format, so any OpenAI SDK can call them:

    GET  /v1/models
    POST /v1/chat/completions   (stream=true returns server-sent events)
    POST /v1/completions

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

    # ---------------------------------------------------------------- OpenAI-compatible (text generation)
    def _llm_or_error():
        if not state["ready"]:
            return None, _err(503, "not_ready", state["error"] or "model not loaded")
        if not hasattr(state["predictor"], "chat"):
            return None, _err(404, "not_text_generation", "this deployment is not a text-generation model; use /v1/predict")
        return state["predictor"], None

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": deployment, "object": "model", "created": int(state.get("loaded_at", 0)),
                                            "owned_by": "orrery", "model_version": model_version}]}

    async def _complete(messages, body, rid):
        llm, err = _llm_or_error()
        if err:
            return None, err
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else (stop or None)
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        try:
            async with sem:
                res = await asyncio.wait_for(asyncio.to_thread(
                    llm.chat, messages, max_tokens=int(max_tokens) if max_tokens else None,
                    temperature=body.get("temperature"), top_p=body.get("top_p"), stop=stop), timeout_s)
        except asyncio.TimeoutError:
            req_count.labels("504").inc()
            return None, _err(504, "timeout", f"generation exceeded {timeout_s}s", request_id=rid)
        except Exception as e:  # noqa: BLE001
            req_count.labels("500").inc()
            return None, _err(500, "inference_error", f"{type(e).__name__}: {e}", request_id=rid)
        return res, None

    def _usage(res):
        return {"prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        t0 = time.perf_counter()
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "invalid_json", "request body must be valid JSON")
        msgs = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
            req_count.labels("422").inc()
            return _err(422, "contract_violation", "`messages` must be a non-empty list of {role, content}")
        rid = body.get("request_id") or f"chatcmpl-{os.urandom(8).hex()}"
        if body.get("stream"):
            llm, err = _llm_or_error()
            if err:
                return err
            from fastapi.responses import StreamingResponse

            stop = body.get("stop")
            stop = [stop] if isinstance(stop, str) else (stop or None)
            max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
            created = int(time.time())

            def events():  # sync generator → runs in the threadpool, token by token
                import json as _json

                base = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": deployment}
                first = True
                for item in llm.chat_stream(msgs, max_tokens=int(max_tokens) if max_tokens else None,
                                            temperature=body.get("temperature"), top_p=body.get("top_p"), stop=stop):
                    if isinstance(item, str):
                        delta = {"role": "assistant", "content": item} if first else {"content": item}
                        first = False
                        yield "data: " + _json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"
                    else:
                        usage = {"prompt_tokens": item["prompt_tokens"], "completion_tokens": item["completion_tokens"],
                                 "total_tokens": item["prompt_tokens"] + item["completion_tokens"]}
                        yield "data: " + _json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                                                      "usage": usage}) + "\n\n"
                yield "data: [DONE]\n\n"
                latency.observe(time.perf_counter() - t0)
                req_count.labels("200").inc()

            return StreamingResponse(events(), media_type="text/event-stream")
        res, err = await _complete(msgs, body, rid)
        if err:
            return err
        latency.observe(time.perf_counter() - t0)
        req_count.labels("200").inc()
        created = int(time.time())
        return {"id": rid, "object": "chat.completion", "created": created, "model": deployment,
                "model_version": model_version,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]},
                             "finish_reason": res["finish_reason"]}],
                "usage": _usage(res)}

    @app.post("/v1/completions")
    async def completions(request: Request):
        t0 = time.perf_counter()
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "invalid_json", "request body must be valid JSON")
        prompt = body.get("prompt") if isinstance(body, dict) else None
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else None
        if not isinstance(prompt, str):
            return _err(422, "contract_violation", "`prompt` must be a string")
        rid = f"cmpl-{os.urandom(8).hex()}"
        res, err = await _complete([{"role": "user", "content": prompt}], body, rid)
        if err:
            return err
        latency.observe(time.perf_counter() - t0)
        req_count.labels("200").inc()
        return {"id": rid, "object": "text_completion", "created": int(time.time()), "model": deployment,
                "choices": [{"index": 0, "text": res["text"], "finish_reason": res["finish_reason"]}], "usage": _usage(res)}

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
