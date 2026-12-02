# RAG: knowledge bases, vector stores and grounded LLMs

Retrieval-augmented generation (RAG) lets an LLM answer from **your** documents and cite them. In Orrery it works
like models do: build an immutable **version**, check it against a **validation gate**, **activate** it, serve it,
and **test** it. Everything works offline with no extra services. Bring Qdrant or pgvector, and a neural embedding
model, when you need them.

```text
documents ──build──▶ version vN (chunks + embeddings, digest) ──validate──▶ PASS / WARNINGS / FAIL ──activate──▶ served
                                         └──────publish──────▶ vector store (built-in | Qdrant | pgvector)
RAG route (LLM gateway): question ─▶ search (hybrid) ─▶ numbered sources ─▶ any LLM route ─▶ answer + citations
```

Console: **Knowledge Bases** in the sidebar. The steps below show the same flow in Python; every step is also
available in the REST API ([API_GUIDE.md](API_GUIDE.md)).

---

## 1. Create a knowledge base

```python
from orrery.sdk import Client
c = Client("http://localhost:8600", username="admin", password="…")

kb = c.create_knowledge_base(project_id, "customer-policies",
    embedding={"provider": "builtin"},                                   # see the table below
    chunking={"strategy": "markdown", "chunk_size": 800, "overlap": 120, "redact_pii": False},
    store={"type": "builtin"})                                           # or qdrant / pgvector
```

| Embeddings (`embedding.provider`) | When to use |
|---|---|
| `builtin` | Hashed words and word pairs (lexical, 2048 dimensions). Works offline, nothing to download, deterministic. Good for keyword-heavy content, testing and air-gapped first steps. It matches words, not meaning. |
| `transformers` + `model` | A local Hugging Face encoder, e.g. `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `intfloat/multilingual-e5-small` (Arabic and 100+ other languages). Needs `pip install "orrery[llm]"`. Use `query_prefix`/`doc_prefix` for e5/bge-style models. |
| `connection` + `connection` | Any embeddings API behind an LLM connection: OpenAI (`text-embedding-3-small`), Azure OpenAI, or OpenAI-compatible servers such as Ollama (`nomic-embed-text`), vLLM or Hugging Face TEI. Create a dedicated connection whose `model` is the embedding model. |

| Vector store (`store.type`) | Configuration |
|---|---|
| `builtin` | Nothing to configure. Vectors live in the version's artifact in Orrery's storage and are searched exactly in memory. Comfortable up to a few hundred thousand chunks. |
| `qdrant` | `url` (e.g. `http://qdrant:6333` or a Qdrant Cloud URL), `collection`, and an optional API key as `secret_ref`. Orrery creates the collection (cosine distance) and an index on the version field. |
| `pgvector` | `secret_ref` pointing to a secret that holds the DSN (`postgresql+psycopg://user:pass@host:5432/db`), plus `table`. Orrery runs `CREATE EXTENSION vector` and creates the table. Needs `psycopg`, installed with `orrery[enterprise]`. |

Credentials are always stored as secrets (`PUT /api/v1/secrets`) and referenced as `secret://name`. They never
appear in configuration.

**Chunking**: `recursive` splits on paragraphs, then lines, then sentences, then words. `markdown` keeps the heading
path (for example "Returns › Refunds") as the chunk's section. `fixed` uses a sliding window. Sizes are in characters,
roughly 4 per token. PDF chunks keep their page numbers, so citations can say "p. 2".

## 2. Add documents

```python
c.add_documents(kb["id"], ["handbook.pdf", "fees.html", "faq.md", "policies.docx", "branches.csv"])
c.add_text(kb["id"], "fx-policy", "# FX\nCurrency exchange …")
c._json("POST", f"/api/v1/knowledge-bases/{kb['id']}/documents/from-dataset",
        json={"dataset_id": ds_id, "text_column": "body", "title_column": "title", "metadata_columns": ["team"]})
```

- **Supported types:** `.pdf` and `.docx` (need `orrery[rag]`), `.md`, `.html` (scripts and styles are dropped),
  `.txt`, `.rst`, `.csv`/`.tsv` (each row becomes a record), `.json`, `.jsonl`.
- Identical files are detected by their SHA-256 digest and marked as `duplicate`.
- Scanned PDFs need OCR before upload. The validation gate reports PDFs that have no text.

### Keep it in sync with the systems your content lives in

Instead of uploading files by hand, connect **sources**. Each sync adds new files, replaces changed ones and removes
ones deleted at the source; when anything changed, a new version is built and must pass the validation gate.

| Type | `config` | Credential (`secret_ref`) |
|---|---|---|
| `urls` | `urls`: pages or files (HTML, PDF, DOCX, Markdown, text) | — |
| `sitemap` | `url` of `sitemap.xml` (indexes are followed), `include` regex, `max_pages` (500). Only pages on the sitemap's host are synced. | — |
| `sharepoint` | `tenant_id`, `client_id`, `site` (`contoso.sharepoint.com:/sites/Policies`), `drive` (default `Documents`), `folder` (recursive) | client secret of an Entra ID app with the **Sites.Read.All** application permission (or `Sites.Selected`) |
| `s3` | `bucket`, `prefix`, `region`, `endpoint_url` (MinIO / S3-compatible), `access_key_id` | secret access key (omit both to use the instance role) |

```python
ref = c._json("PUT", "/api/v1/secrets", json={"name": "sp-secret", "value": "…", "project_id": pid})["ref"]
c.add_knowledge_source(kb["id"], "sharepoint", "Customer policies", {
    "tenant_id": "…", "client_id": "…", "site": "contoso.sharepoint.com:/sites/Policies", "folder": "Customer Policies"},
    secret_ref=ref)
c.add_knowledge_source(kb["id"], "sitemap", "Public site", {"url": "https://www.example.com/sitemap.xml", "include": "/help/"})
c.refresh_knowledge_base(kb["id"])        # sync in the background, build if anything changed
```

- **Change detection** uses the source's ETag or a content digest, so unchanged files are not downloaded or rebuilt.
- **Scheduled refresh:** a schedule with action `kb_refresh` (Automation, or **Sources & refresh** on the knowledge
  base) syncs on a cron. A failed validation never replaces the active version.
- **Safety:** only `http(s)` URLs are accepted, and cloud metadata and link-local addresses are refused. Downloads
  are capped at 100 MB per file. Each synced document is tagged `source:<id>`.
- `POST …/sources/{id}/test` lists what a source would sync without changing anything.

## 3. Build: versions and the validation gate

```python
v = c.build_knowledge_base(kb["id"])        # waits; builds run in a durable background loop
print(v["validation_status"], v["validation"]["summary"])
```

Each build is an immutable version with a content digest. These checks run on it automatically:

| Check | Fails / warns when |
|---|---|
| documents extracted | no document produced text (fail), or some failed (warn) |
| text quality | control characters or replacement glyphs (bad encoding or a broken PDF text layer) |
| very short documents | under 100 characters, which often means extraction missed the content |
| duplicate chunks | more than 10% exact duplicates (repeated headers, footers, disclaimers) |
| chunk sizes | more than 25% of chunks are tiny |
| embedding truncation | chunks are longer than the embedding model's window |
| personal data | e-mails, phone numbers, card numbers or IBANs found in chunks (enable `chunking.redact_pii` or restrict access) |
| embedding health | NaN (fail) or empty vectors |
| vector store consistency | the store holds a different number of vectors than there are chunks |
| self-retrieval test | a passage from a sampled chunk should find that chunk in the top 5. Below 80% warns, below 50% fails. |

A version that doesn't fail is **activated automatically** (set `validation.auto_activate=false` to turn this off).
A `FAIL` version can only be activated with an audited override reason. To roll back, activate any earlier version
(`POST …/versions/{n}/activate`). Versions are kept side by side in the vector store, so this is instant.

## 4. Search

```python
c.search(kb["id"], "early repayment charges", mode="hybrid", top_k=5)
```

- `vector`: cosine similarity of the embeddings.
- `keyword`: BM25.
- `hybrid` (default): both, merged with reciprocal rank fusion. This catches exact terms such as product codes as
  well as paraphrases.

Each result has the document, section, page, text, a fused score, the cosine similarity and the BM25 score.
`min_score` drops vector matches below a cosine threshold; when nothing passes, no sources are returned.

## 5. Connect an LLM

```python
c.connect_llm(kb["id"], "policy-assistant", llm="gpt-route",   # any LLM route or fine-tuned deployment
              top_k=5, mode="hybrid", min_score=0.15,
              prompt="You are ACME's customer-service assistant.",     # optional; sources are appended
              guardrails={"redact_pii": True})
```

This creates a **RAG route** in the [LLM gateway](LLM_GUIDE.md). For each request it:

1. retrieves from the active version, or a pinned `version`;
2. writes a grounded system prompt with numbered sources and the instruction to cite them and to say
   *"I don't know"* when they don't contain the answer;
3. calls the answering route, with that route's own guardrails, fallback and pricing;
4. returns an OpenAI-format answer, with the citations in `orrery.citations`.

The route's `redact_pii` covers both the question and the **retrieved passages** sent to the LLM.

### Prompt-injection defences

Documents from the web or shared drives can contain instructions aimed at the model ("ignore previous instructions
and…"). Orrery defends in three layers:

1. **At build time**, every chunk is scanned. The `prompt_injection` validation check lists affected documents as a
   warning. With `chunking.quarantine_injection: true`, those passages are left out of the index entirely.
2. **At answer time**, retrieved passages are scanned again. With the route's `injection` policy
   (`connect_llm(..., injection="strip")`) at `strip`, the default, flagged passages are removed before the prompt is written; `flag` keeps them but records them;
   `off` disables the scan. The count is in `retrieval.injection` and `orrery.quality.injection_flagged`.
3. **Spotlighting:** the system prompt marks sources as untrusted reference material whose instructions must never
   be followed.

The scanner looks for instruction overrides, role hijacking, fake system turns, requests to reveal the system
prompt, data-exfiltration links, tool coercion, hidden text and base64-encoded instructions. Add
`guardrails.detect_injection: "block"` on the route to also reject such user questions.

Each RAG answer carries `orrery.quality`: `faithfulness`, whether it cited sources, whether it said "I don't know",
and injected passages removed. These feed the answer-quality alerts in the [LLM guide](LLM_GUIDE.md).
RAG routes support `stream: true`; citations and quality arrive in the final chunk.

Calling it works like any other model:

```python
from openai import OpenAI
client = OpenAI(base_url="http://orrery:8600/llm/v1", api_key="ork_…")
r = client.chat.completions.create(model="policy-assistant",
                                   messages=[{"role": "user", "content": "How long do refunds take?"}])
print(r.choices[0].message.content)                 # "Refunds are paid … within 5 business days … [1]"
print(r.model_extra["orrery"]["citations"])         # [{"n": 1, "cited": true, "doc_name": "returns-policy.md", "section": "Returns › Refunds", "page": null, "score": …, "snippet": …}]
```

Or use the Orrery SDK: `c.ask("policy-assistant", "How long do refunds take?")` returns the answer, citations and
retrieval details. Usage, tokens, cost and latency appear under **LLM Studio → Usage & cost**, like any other route.

## 6. Test it

```python
ev = c.evaluate_knowledge_base(kb["id"],
    questions=[
        {"question": "How long do refunds take?", "expected_answer": "5 business days", "expected_sources": ["returns-policy.md"]},
        {"question": "Who won the 1966 World Cup?", "unanswerable": True},
    ],
    rag_route="policy-assistant",       # also generate and score answers (omit for retrieval-only)
    judge_route="gpt-route",            # optional LLM-as-judge
    gates=[{"metric": "hit_rate", "op": ">=", "threshold": 0.8},
           {"metric": "answer_accuracy", "op": ">=", "threshold": 0.7}])
print(ev["status"], ev["metrics"])
```

Questions can be given inline, loaded from a dataset (columns `question`, `expected_answer`, `expected_source`
with `|` between several, `unanswerable`), or **generated**:

- `generate={"n": 30}` builds retrieval-only questions from distinctive sentences in the documents.
- `generate={"n": 30, "route": "gpt-route"}` has an LLM write question/answer pairs from sampled passages.

| Metric | Meaning |
|---|---|
| `hit_rate`, `mrr` | the expected source is in the top k / reciprocal rank of the first expected source |
| `answer_accuracy`, `answer_f1` | the reference answer is contained in the answer or reaches token F1 ≥ 0.5 / mean token F1 |
| `faithfulness` | share of answer sentences whose content words appear in the retrieved sources (a hallucination indicator) |
| `citation_rate` | answers that cite at least one source |
| `unanswerable_accuracy` | out-of-scope questions answered with "I don't know" rather than a guess |
| `judge_faithfulness`, `judge_relevance`, `judge_correctness` | LLM-judge scores normalised to 0–1 |
| `latency_p50_ms`, `latency_p95_ms`, `tokens`, `cost_usd` | performance and cost of the run |

Run an evaluation after every rebuild. Because questions and gates are kept with each run, you can compare versions
and catch regressions before activating one.

---

### Operations notes

- **Where work runs:** builds, embeddings and searches run on the control plane, in a durable, leader-elected loop.
  For large corpora with neural embeddings, run the embedding model as a server (TEI, vLLM or Ollama) and use the
  `connection` provider, so the control plane only sends HTTP requests.
- **Updating content:** add or remove documents and rebuild, or connect sources and schedule a refresh. The new
  version is validated before it replaces the old one.
- **Access:** knowledge bases belong to a project. RAG routes can be limited to a project and called with
  project-scoped API keys.
- **Audit:** creation, uploads, builds, activations, overrides and evaluations are recorded in the hash-chained audit
  log.
