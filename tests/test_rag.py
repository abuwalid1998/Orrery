"""RAG: knowledge bases (documents → versioned build → validation gate), vector stores, search, LLM connection, tests."""

import http.server
import json
import re
import threading

import numpy as np
import pytest

from orrery import net
from orrery.sdk import OrreryError

S: dict = {}

DOCS = {
    "returns-policy.md": "# Returns\nCustomers can return any item within 30 days of delivery for a full refund.\n\n"
                         "## Refunds\nRefunds are paid to the original card within 5 business days after the parcel "
                         "arrives at our warehouse.\n\n## Exceptions\nGift cards and perishable goods cannot be returned.",
    "card-fees.html": "<html><head><title>Card fees</title><script>var x=1;</script></head><body><h1>Card fees</h1>"
                      "<p>The Zentra Platinum card has an annual fee of 95 dollars.</p><p>Foreign transaction fees are "
                      "waived for Platinum cardholders.</p><p>Late payments incur a fee of 25 dollars.</p></body></html>",
    "branch-hours.txt": "Branch opening hours\n\nAll Zentra branches open Monday to Friday from 9am to 5pm. "
                        "Saturday hours are 10am to 2pm. Branches are closed on Sundays and public holidays.",
    "loans.csv": "product,rate,term\nPersonal loan,6.9% APR,1-5 years\nCar loan,4.5% APR,1-7 years\nMortgage,3.8% APR,10-30 years\n",
    "support-contacts.md": "# Contact\nThe fraud team can be reached at fraud.team@zentra-bank.example or +44 20 7946 0958 "
                           "around the clock.",
    "copy-of-returns.md": None,  # identical bytes to returns-policy.md → duplicate
    "notes.txt": "tbd",
}


class FakeLLM:
    """A grounded test LLM: answers from source [1], says it doesn't know without sources, grades, writes questions."""

    def __init__(self):
        self.requests = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append(body)
                msgs = body.get("messages", [])
                system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
                user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
                if "You are grading" in user:
                    text = '{"faithfulness": 5, "relevance": 4, "correctness": 4}'
                elif "Write one specific question" in user:
                    passage = user.split("Passage:\n", 1)[1]
                    first = re.split(r"(?<=[.!?])\s+", passage.strip())[0]
                    text = json.dumps({"question": f"What does the policy say: {first[:80]}?", "answer": first})
                elif "(no relevant sources were found)" in system or "Sources:" not in system:
                    text = "I don't know — the sources do not cover that."
                else:
                    src = system.split("Sources:\n", 1)[1].split("[1]", 1)[1].split("\n[2]", 1)[0]
                    lines = [ln for ln in src.split("\n")[1:] if ln.strip()]

                    def stems(t):
                        stop = {"what", "is", "the", "a", "an", "of", "do", "does", "how", "can", "be", "are", "for", "to"}
                        return {w[:5] for w in re.findall(r"\w+", t.lower()) if w not in stop}

                    q = stems(user)
                    sents = [s for ln in lines for s in re.split(r"(?<=[.!?])\s+", ln) if len(s.split()) >= 4] or lines
                    best = max(sents, key=lambda s: len(q & stems(s)), default="")
                    text = f"{best.strip()} [1]"
                out = {"id": "x", "object": "chat.completion", "model": body.get("model"),
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": len(system) // 4, "completion_tokens": len(text) // 4,
                                 "total_tokens": (len(system) + len(text)) // 4}}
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


class FakeQdrant:
    """The subset of Qdrant's REST API Orrery uses (collections, upsert, filtered cosine search, count, delete)."""

    def __init__(self):
        self.collections: dict[str, dict] = {}
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/collections":
                    return self._send(200, {"result": {"collections": [{"name": n} for n in outer.collections]}})
                name = path.split("/")[2]
                if name not in outer.collections:
                    return self._send(404, {"status": {"error": "Not found"}})
                c = outer.collections[name]
                self._send(200, {"result": {"config": {"params": {"vectors": {"size": c["size"], "distance": "Cosine"}}}}})

            def do_PUT(self):  # noqa: N802
                parts = self.path.split("?")[0].strip("/").split("/")
                body = self._body()
                if len(parts) == 2:
                    outer.collections[parts[1]] = {"size": body["vectors"]["size"], "points": {}}
                elif parts[2] == "points":
                    for p in body["points"]:
                        outer.collections[parts[1]]["points"][p["id"]] = p
                self._send(200, {"result": True, "status": "ok"})

            def do_POST(self):  # noqa: N802
                parts = self.path.split("?")[0].strip("/").split("/")
                body = self._body()
                c = outer.collections.get(parts[1])
                if c is None:
                    return self._send(404, {"status": {"error": "Not found"}})
                flt = body.get("filter", {}).get("must", [{}])[0]

                def match(p):
                    return not flt or p["payload"].get(flt["key"]) == flt["match"]["value"]

                pts = [p for p in c["points"].values() if match(p)]
                op = parts[-1]
                if op == "search":
                    q = np.asarray(body["vector"])
                    scored = sorted(((float(np.dot(q, p["vector"])), p) for p in pts), key=lambda x: -x[0])[: body["limit"]]
                    return self._send(200, {"result": [{"id": p["id"], "score": s, "payload": p["payload"]} for s, p in scored]})
                if op == "count":
                    return self._send(200, {"result": {"count": len(pts)}})
                if op == "delete":
                    for p in pts:
                        c["points"].pop(p["id"])
                    return self._send(200, {"result": {"status": "completed"}})
                self._send(400, {})

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def project(client):
    return client.create_project("rag", "knowledge bases")["id"]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("kb")
    paths = []
    for name, text in DOCS.items():
        p = d / name
        p.write_text(text if text is not None else DOCS["returns-policy.md"])
        paths.append(p)
    try:  # a real PDF with a text layer
        from reportlab.pdfgen import canvas

        pdf = d / "mortgage-guide.pdf"
        c = canvas.Canvas(str(pdf))
        c.drawString(72, 750, "Mortgage guide page one: the maximum loan to value ratio is 90 percent.")
        c.showPage()
        c.drawString(72, 750, "Mortgage guide page two: early repayment charges are 2 percent in the first three years.")
        c.save()
        paths.append(pdf)
    except ImportError:
        pass
    try:
        import docx

        doc = docx.Document()
        doc.add_heading("Savings accounts", level=1)
        doc.add_paragraph("The Zentra easy saver account pays 4.1 percent interest with instant access.")
        p = d / "savings.docx"
        doc.save(str(p))
        paths.append(p)
    except ImportError:
        pass
    return paths


@pytest.fixture(scope="module")
def fake_llm():
    f = FakeLLM()
    yield f
    f.server.shutdown()


def test_build_validate_and_search_builtin(client, project, corpus):
    kb = client.create_knowledge_base(project, "bank-handbook", description="policies",
                                      chunking={"strategy": "markdown", "chunk_size": 400, "overlap": 60})
    S["kb"] = kb["id"]
    up = client.add_documents(kb["id"], corpus)
    names = {d["name"]: d for d in up["added"]}
    assert names["copy-of-returns.md"]["status"] == "duplicate"
    with pytest.raises(OrreryError) as e:
        client._json("POST", f"/api/v1/knowledge-bases/{kb['id']}/documents/text", json={"name": "x.exe", "text": "hi"})
    assert "unsupported" in e.value.message
    v = client.build_knowledge_base(kb["id"])
    assert v["status"] == "ready", v.get("logs")
    checks = {c["id"]: c for c in v["validation"]["checks"]}
    assert checks["self_retrieval"]["status"] == "pass", checks["self_retrieval"]
    assert checks["index"]["status"] == "pass"
    assert checks["pii"]["status"] == "warn"  # e-mail + phone in support-contacts.md
    assert checks["short_docs"]["status"] == "warn"  # notes.txt
    assert v["validation_status"] == "PASS_WITH_WARNINGS"
    assert v["stats"]["chunks"] >= 7 and v["digest"].startswith("sha256:")
    info = client._json("GET", f"/api/v1/knowledge-bases/{kb['id']}")
    assert info["active_version"] == 1  # auto-activated (gate not FAIL)
    docs = {d["name"]: d for d in client._json("GET", f"/api/v1/knowledge-bases/{kb['id']}/documents")}
    assert docs["card-fees.html"]["status"] == "indexed" and docs["card-fees.html"]["chunks"] >= 1
    if "mortgage-guide.pdf" in docs:
        assert docs["mortgage-guide.pdf"]["status"] == "indexed"
    for mode in ("hybrid", "vector", "keyword"):
        r = client.search(kb["id"], "what is the annual fee of the platinum card", mode=mode, top_k=3)
        assert r["results"][0]["doc_name"] == "card-fees.html", (mode, r["results"])
    r = client.search(kb["id"], "Saturday opening hours", top_k=3)
    assert r["results"][0]["doc_name"] == "branch-hours.txt"
    assert "<script>" not in json.dumps(r) and "var x" not in json.dumps(r)
    if "mortgage-guide.pdf" in docs:
        r = client.search(kb["id"], "early repayment charges", top_k=2)
        assert r["results"][0]["doc_name"] == "mortgage-guide.pdf" and r["results"][0]["page"] == 2


def test_connect_llm_answers_with_citations_and_guardrails(client, server, project, fake_llm):
    client.create_llm_connection("kb-writer", "openai_compatible", "fake-model", base_url=fake_llm.url + "/v1",
                                 pricing={"input_per_mtok": 1, "output_per_mtok": 2})
    route = client.connect_llm(S["kb"], "handbook-assistant", llm="kb-writer", top_k=3, min_score=0.12,
                               guardrails={"redact_pii": True})
    assert route["provider"] == "rag"
    ans = client.ask("handbook-assistant", "How many days do I have to return an item?")
    assert "30 days" in ans["answer"] and "[1]" in ans["answer"]
    top = ans["citations"][0]
    assert top["n"] == 1 and top["cited"] and top["doc_name"] == "returns-policy.md"
    assert ans["retrieval"]["knowledge_base"] == "bank-handbook" and ans["retrieval"]["llm"] == "kb-writer"
    sent = fake_llm.requests[-1]["messages"][0]["content"]
    assert "Sources:" in sent and "[1] returns-policy.md" in sent
    none = client.ask("handbook-assistant", "Which football club won the cup in 1966?")
    assert "don't know" in none["answer"] and none["citations"] == []
    fraud = client.ask("handbook-assistant", "How do I contact the fraud team?")
    sent = fake_llm.requests[-1]["messages"][0]["content"]
    assert "fraud.team@" not in sent and "[EMAIL]" in sent and fraud["retrieval"]["context_redactions"] >= 1
    # OpenAI-compatible call with an application API key, usage is tracked
    key = client.create_api_key("rag-app", project)["key"]
    r = net.post(f"{server['url']}/llm/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                 json={"model": "handbook-assistant", "messages": [{"role": "user", "content": "What are the Saturday hours?"}]},
                 timeout=60)
    assert r.status_code == 200, r.text
    assert "10am to 2pm" in r.json()["choices"][0]["message"]["content"]
    assert r.json()["orrery"]["cost_usd"] > 0
    usage = client._json("GET", "/api/v1/llm/usage", params={"project_id": project})
    assert any(c["connection"] == "handbook-assistant" and c["requests"] >= 3 for c in usage["connections"])


def test_evaluate_retrieval_and_answers_with_gates(client, project, fake_llm):
    questions = [
        {"question": "What is the late payment fee?", "expected_answer": "25 dollars", "expected_sources": ["card-fees.html"]},
        {"question": "How long do refunds take?", "expected_answer": "within 5 business days", "expected_sources": ["returns-policy"]},
        {"question": "Can gift cards be returned?", "expected_answer": "Gift cards and perishable goods cannot be returned",
         "expected_sources": ["returns-policy.md"]},
        {"question": "What is the rate for a car loan?", "expected_sources": ["loans.csv"]},
        {"question": "Who designed the Eiffel Tower?", "unanswerable": True},
    ]
    ev = client.evaluate_knowledge_base(S["kb"], questions=questions, rag_route="handbook-assistant", judge_route="kb-writer",
                                        gates=[{"metric": "hit_rate", "op": ">=", "threshold": 0.75},
                                               {"metric": "answer_accuracy", "op": ">=", "threshold": 0.6}])
    assert ev["status"] == "passed", (ev.get("error"), ev["metrics"], [(r.get("answer"), r.get("correct")) for r in ev["results"]])
    m = ev["metrics"]
    assert m["hit_rate"] >= 0.75 and m["mrr"] > 0.5
    assert m["unanswerable_accuracy"] == 1.0
    assert m["faithfulness"] >= 0.8 and m["citation_rate"] >= 0.75
    assert m["judge_faithfulness"] == 1.0 and m["latency_p50_ms"] > 0
    gen = client.evaluate_knowledge_base(S["kb"], generate={"n": 5})  # retrieval-only synthetic questions
    assert gen["status"] == "passed" and gen["metrics"]["questions"] >= 3 and gen["metrics"]["hit_rate"] >= 0.6
    gen2 = client.evaluate_knowledge_base(S["kb"], generate={"n": 3, "route": "kb-writer"}, rag_route="handbook-assistant")
    assert gen2["metrics"]["questions"] >= 2 and "answer_accuracy" in gen2["metrics"]


def test_versions_rebuild_and_gate_override(client, project):
    kb = S["kb"]
    client.add_text(kb, "fx-policy", "# FX\nCurrency exchange is available at all branches with a 1 percent commission.")
    v2 = client.build_knowledge_base(kb)
    assert v2["version"] == 2 and v2["status"] == "ready"
    assert client._json("GET", f"/api/v1/knowledge-bases/{kb}")["active_version"] == 2
    assert client.search(kb, "currency exchange commission")["results"][0]["doc_name"] == "fx-policy.md"
    assert client.search(kb, "currency exchange commission", version=1)["results"][0]["doc_name"] != "fx-policy.md"
    client._json("POST", f"/api/v1/knowledge-bases/{kb}/versions/1/activate")  # roll back
    assert client._json("GET", f"/api/v1/knowledge-bases/{kb}")["active_version"] == 1
    # a knowledge base with nothing usable fails the gate and is not activated
    bad = client.create_knowledge_base(project, "empty-kb")
    client.add_text(bad["id"], "blank", "ok")
    v = client.build_knowledge_base(bad["id"])
    assert v["validation_status"] == "FAIL"
    assert client._json("GET", f"/api/v1/knowledge-bases/{bad['id']}")["active_version"] is None
    with pytest.raises(OrreryError) as e:
        client._json("POST", f"/api/v1/knowledge-bases/{bad['id']}/versions/1/activate")
    assert "override" in e.value.message


def test_qdrant_vector_store(client, project, corpus):
    q = FakeQdrant()
    try:
        kb = client.create_knowledge_base(project, "handbook-qdrant",
                                          store={"type": "qdrant", "url": q.url, "collection": "handbook"})
        assert client._json("POST", f"/api/v1/knowledge-bases/{kb['id']}/test-store")["ok"]
        client.add_documents(kb["id"], corpus[:4])
        v = client.build_knowledge_base(kb["id"])
        assert v["status"] == "ready", v.get("logs")
        assert {c["id"]: c for c in v["validation"]["checks"]}["index"]["status"] == "pass"
        assert len(q.collections["handbook"]["points"]) == v["stats"]["chunks"]
        r = client.search(kb["id"], "annual fee platinum card", mode="vector")
        assert r["results"][0]["doc_name"] == "card-fees.html"
        v2 = client.build_knowledge_base(kb["id"])  # versions live side by side in one collection
        assert len(q.collections["handbook"]["points"]) == v["stats"]["chunks"] + v2["stats"]["chunks"]
    finally:
        q.server.shutdown()


def test_config_validation_and_dataset_documents(client, project, tmp_path):
    with pytest.raises(OrreryError) as e:
        client.create_knowledge_base(project, "bad-store", store={"type": "pgvector"})
    assert "secret" in e.value.message
    with pytest.raises(OrreryError):
        client.create_knowledge_base(project, "bad-chunk", chunking={"chunk_size": 10})
    import pandas as pd

    p = tmp_path / "faq.csv"
    pd.DataFrame({"title": ["Opening an account", "Closing an account"],
                  "body": ["You can open an account online in ten minutes with a passport.",
                           "To close an account, visit a branch with photo identification."],
                  "team": ["sales", "service"]}).to_csv(p, index=False)
    ds = client.upload_dataset(project, "faq", p)
    kb = client.create_knowledge_base(project, "faq-kb")
    r = client._json("POST", f"/api/v1/knowledge-bases/{kb['id']}/documents/from-dataset",
                     json={"dataset_id": ds["id"], "text_column": "body", "title_column": "title", "metadata_columns": ["team"]})
    assert r["added"] == 2
    v = client.build_knowledge_base(kb["id"])
    assert v["status"] == "ready"
    hit = client.search(kb["id"], "close my account")["results"][0]
    assert hit["doc_name"] == "Closing an account.txt"


def test_transformers_embeddings(client, project, corpus, tmp_path_factory):
    pytest.importorskip("transformers")
    from tiny_llm import make_tiny_llm

    base = make_tiny_llm(tmp_path_factory.mktemp("enc") / "enc",
                         extra_text=[t for t in DOCS.values() if t])
    kb = client.create_knowledge_base(project, "handbook-neural", embedding={"provider": "transformers", "model": str(base)})
    client.add_documents(kb["id"], corpus[:4])
    v = client.build_knowledge_base(kb["id"])
    assert v["status"] == "ready", v.get("logs")
    assert v["stats"]["dims"] == 64  # the tiny model's hidden size
    r = client.search(kb["id"], "annual fee platinum card", mode="hybrid")
    assert r["results"]  # random weights: only check the pipeline, not semantic quality
