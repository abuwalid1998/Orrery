"""LLM gateway (providers, guardrails, fallback, usage) and LLM fine-tuning → deployment → chat."""

import http.server
import json
import threading

import pytest

from orrery import net
from orrery.sdk import OrreryError

S: dict = {}


class FakeUpstream:
    """Records requests; answers like an OpenAI-compatible server or the Anthropic Messages API."""

    def __init__(self, kind: str):
        self.requests: list[dict] = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                       "body": body})
                if kind == "anthropic":
                    text = "Hello from Claude"
                    out = {"id": "msg_test", "type": "message", "role": "assistant", "model": body.get("model"),
                           "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                           "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 4}}
                elif self.path.endswith("/embeddings"):
                    out = {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                           "model": body.get("model"), "usage": {"prompt_tokens": 3, "total_tokens": 3}}
                elif body.get("stream"):
                    last = body["messages"][-1]["content"]
                    words = f"echo: {last}".split(" ")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i, w in enumerate(words):
                        piece = w if i == 0 else " " + w
                        self.wfile.write(("data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "model": body.get("model"),
                                                                 "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(("data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "model": body.get("model"),
                                                             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n").encode())
                    if (body.get("stream_options") or {}).get("include_usage"):
                        self.wfile.write(("data: " + json.dumps({"id": "c", "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": len(words), "total_tokens": 7 + len(words)}}) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                else:
                    last = body["messages"][-1]["content"]
                    out = {"id": "chatcmpl-x", "object": "chat.completion", "created": 1, "model": body.get("model"),
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": f"echo: {last}"},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def upstreams():
    a, b = FakeUpstream("openai"), FakeUpstream("anthropic")
    yield {"openai": a, "anthropic": b}
    a.server.shutdown()
    b.server.shutdown()


@pytest.fixture(scope="module")
def llm_project(client):
    return client.create_project("llm", "LLM gateway & fine-tuning")["id"]


def chat(server, key, model, content, **kw):
    return net.post(f"{server['url']}/llm/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "messages": [{"role": "user", "content": content}], **kw}, timeout=60)


@pytest.fixture(scope="module")
def api_key(client, llm_project):
    return client.create_api_key("llm-app", llm_project)["key"]


def test_openai_compatible_connection_with_guardrails_and_costs(client, server, upstreams, llm_project, api_key):
    up = upstreams["openai"]
    client.create_llm_connection(
        "local-llama", "openai_compatible", "llama3.1:8b", base_url=up.url + "/v1", project_id=llm_project,
        guardrails={"redact_pii": True, "blocked_terms": ["project-zeus"], "system_prompt": "Answer briefly."},
        pricing={"input_per_mtok": 1.0, "output_per_mtok": 2.0}, defaults={"max_tokens": 64})
    r = chat(server, api_key, "local-llama", "Email me at jane.doe@bank.com or call +44 20 7946 0958, card 4111 1111 1111 1111")
    assert r.status_code == 200, r.text
    d = r.json()
    sent = up.requests[-1]["body"]
    assert sent["model"] == "llama3.1:8b" and sent["max_tokens"] == 64
    assert sent["messages"][0] == {"role": "system", "content": "Answer briefly."}
    user = sent["messages"][-1]["content"]
    assert "jane.doe" not in user and "[EMAIL]" in user and "[CARD]" in user and "[PHONE]" in user
    assert d["model"] == "local-llama" and d["choices"][0]["message"]["content"].startswith("echo:")
    assert d["orrery"]["redactions"] == 3 and d["orrery"]["cost_usd"] == pytest.approx(100 / 1e6 + 50 * 2 / 1e6)
    blocked = chat(server, api_key, "local-llama", "tell me about Project-Zeus")
    assert blocked.status_code == 400 and blocked.json()["error"]["code"] == "policy_violation"
    stream = chat(server, api_key, "local-llama", "hi", stream=True)
    assert stream.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(ln[6:]) for ln in stream.text.splitlines() if ln.startswith("data: {")]
    text = "".join((c.get("delta") or {}).get("content") or "" for e in events for c in e.get("choices") or [])
    assert "data: [DONE]" in stream.text and text == "echo: hi" and len(events) >= 3  # token-by-token, not one blob
    assert events[-1]["orrery"]["ttft_ms"] is not None and events[-1]["usage"]["completion_tokens"] == 2
    usage = client._json("GET", "/api/v1/llm/usage", params={"project_id": llm_project})
    row = next(c for c in usage["connections"] if c["connection"] == "local-llama")
    assert row["requests"] == 3 and row["errors"] == 1 and row["prompt_tokens"] > 100  # streamed call estimated
    assert "jane" not in json.dumps(client._json("GET", "/api/v1/llm/requests"))  # no payloads stored by default


def test_auth_scoping_and_rate_limit(client, server, upstreams, llm_project, api_key):
    assert chat(server, "orr_bad", "local-llama", "x").status_code == 401
    assert chat(server, api_key, "no-such-model", "x").status_code == 404
    other = client.create_project("llm-other", "")["id"]
    other_key = client.create_api_key("other", other)["key"]
    assert chat(server, other_key, "local-llama", "x").status_code == 403
    client.create_llm_connection("limited", "openai_compatible", "m", base_url=upstreams["openai"].url + "/v1",
                                 rate_limit_rpm=2)
    codes = [chat(server, api_key, "limited", "x").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    models = net.get(f"{server['url']}/llm/v1/models", headers={"Authorization": f"Bearer {api_key}"}).json()
    assert {"local-llama", "limited"} <= {m["id"] for m in models["data"]}


def test_secrets_are_required_and_never_inline(client):
    with pytest.raises(OrreryError) as e:
        client.create_llm_connection("oa", "openai", "gpt-4.1-mini")
    assert e.value.code == "secret_required"
    with pytest.raises(OrreryError) as e:
        client.create_llm_connection("oa", "openai", "gpt-4.1-mini", secret_ref="sk-live-123")
    assert e.value.code == "secret_in_config"


def test_anthropic_connection_uses_official_sdk_with_refusal_fallback(client, server, upstreams, api_key):
    up = upstreams["anthropic"]
    ref = client._json("PUT", "/api/v1/secrets", json={"name": "anthropic-key", "value": "sk-ant-test"})["ref"]
    client.create_llm_connection("claude", "anthropic", "claude-opus-5-5", base_url=up.url, secret_ref=ref,
                                 pricing={"input_per_mtok": 5, "output_per_mtok": 25})
    r = net.post(f"{server['url']}/llm/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"},
                 json={"model": "claude", "temperature": 0.2, "max_tokens": 300,
                       "messages": [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi"}]},
                 timeout=60)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["choices"][0]["message"]["content"] == "Hello from Claude"
    assert d["usage"] == {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
    req = up.requests[-1]
    assert req["path"].startswith("/v1/messages")
    h = req["headers"]
    assert h.get("x-api-key") == "sk-ant-test" or h.get("authorization") == "Bearer sk-ant-test"
    assert "server-side-fallback-2026-07-01" in h.get("anthropic-beta", "")
    body = req["body"]
    assert body["fallbacks"] == "default" and body["system"] == "Be kind." and body["max_tokens"] == 300
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}] and "temperature" not in body
    test = client._json("POST", f"/api/v1/llm/connections/{_conn_id(client, 'claude')}/test")
    assert test["ok"] and test["reply"] == "Hello from Claude"


def _conn_id(client, name):
    return next(c["id"] for c in client._json("GET", "/api/v1/llm/connections") if c["name"] == name)


def test_fallback_to_another_connection_when_upstream_is_down(client, server, upstreams, api_key):
    client.create_llm_connection("backup", "openai_compatible", "small", base_url=upstreams["openai"].url + "/v1")
    client.create_llm_connection("flaky", "openai_compatible", "big", base_url="http://127.0.0.1:9/v1",
                                 fallback="backup", defaults={"timeout_s": 2})
    r = chat(server, api_key, "flaky", "ping")
    assert r.status_code == 200, r.text
    assert r.json()["orrery"]["fallback_used"] and r.json()["orrery"]["served_by"] == "backup"
    emb = net.post(f"{server['url']}/llm/v1/embeddings", headers={"Authorization": f"Bearer {api_key}"},
                   json={"model": "backup", "input": "hello"}, timeout=30)
    assert emb.status_code == 200 and emb.json()["data"][0]["embedding"] == [0.1, 0.2]


# ------------------------------------------------------------------------------------------ fine-tuning

def test_finetune_llm_deploy_and_chat(client, server, llm_project, api_key, tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import pandas as pd
    from tiny_llm import make_tiny_llm

    base = make_tiny_llm(tmp_path_factory.mktemp("tiny-llm") / "base")
    rows = [{"prompt": f"What is {a} plus {b}?", "completion": str(a + b)} for a in range(6) for b in range(6)]
    p = tmp_path_factory.mktemp("llmdata") / "arith.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    ds = client.upload_dataset(llm_project, "arith-instructions", p)
    rec = client.recommend(ds["id"])
    assert rec["task_type"] == "text_generation" and rec["recommendations"][0]["template"] == "llm_finetune"
    run = client.train(llm_project, ds["id"], "llm_finetune", task_type="text_generation", register_as="arith-llm",
                       params={"base_model": str(base), "epochs": 6, "learning_rate": 0.005, "batch_size": 8,
                               "max_seq_len": 64, "max_new_tokens": 8},
                       allow_warnings=True, override_reason="test")
    done = client.wait_run(run["id"], timeout=600)
    logs = client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert done["status"] == "succeeded", logs
    m = done["metrics"]
    assert m["test_perplexity"] < m["test_baseline_perplexity"]  # fine-tuning reduced perplexity
    assert "trainable parameters" in logs and done["metric_series"]["train_loss"]
    ev = client.wait_evaluation(client.evaluate(done["model_version_id"], ds["id"],
                                                gates=[{"metric": "perplexity", "op": "<", "threshold": 1e6}])["id"])
    assert ev["status"] == "passed", ev
    assert "exact_match" in ev["metrics"]["metrics"] and ev["metrics"]["samples"]
    dep = client.deploy(llm_project, "arith-llm", done["model_version_id"])
    client.wait_deployment(dep["id"], timeout=300)
    # 1) Orrery predict API
    out = client.predict("arith-llm", {"prompt": "What is 2 plus 3?", "max_new_tokens": 4, "temperature": 0})
    assert isinstance(out.outputs["text"], str) and out.outputs["completion_tokens"] >= 1
    # 2) OpenAI-compatible gateway, addressed by deployment name, with an API key
    r = chat(server, api_key, "arith-llm", "What is 1 plus 1?", max_tokens=4, temperature=0)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["object"] == "chat.completion" and d["orrery"]["provider"] == "orrery" and d["usage"]["total_tokens"] > 0
    # 3) Python SDK helper
    assert isinstance(client.chat("arith-llm", "What is 4 plus 1?", max_tokens=4), str)
    models = net.get(f"{server['url']}/llm/v1/models", headers={"Authorization": f"Bearer {api_key}"}).json()
    assert "arith-llm" in {x["id"] for x in models["data"]}
    # 4) token streaming from the self-hosted runtime, relayed by the gateway
    r = chat(server, api_key, "arith-llm", "What is 2 plus 2?", max_tokens=6, temperature=0, stream=True)
    assert r.status_code == 200, r.text
    events = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {")]
    assert events[0]["choices"][0]["delta"].get("role") == "assistant"
    assert events[-1]["orrery"]["provider"] == "orrery" and events[-1]["usage"]["completion_tokens"] >= 1
