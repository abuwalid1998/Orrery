# LLMs in Orrery: fine-tune, deploy and call them

Orrery supports three ways of working with large language models, and the same API calls all of them:

1. **Fine-tune an open model on your own data and deploy it.** It runs on your hardware and your data never leaves.
2. **Connect hosted models** (OpenAI, Azure OpenAI, Anthropic Claude) or self-hosted servers (vLLM, Ollama, LM Studio,
   TGI) through the **LLM gateway**.
3. **Call any of them through one OpenAI-compatible endpoint** at `/llm/v1`, with your Orrery API key. Guardrails,
   rate limits, fallback and cost tracking apply to every call.

---

## 1. Fine-tune an LLM

### Install on the training agent

```bash
pip install "orrery[llm]"        # torch + transformers + peft + accelerate
pip install "orrery[qlora]"      # + bitsandbytes, for 4-bit QLoRA on NVIDIA GPUs
```

A GPU is strongly recommended for anything bigger than a small model (around 0.5B parameters) with a few thousand
examples. Register a GPU machine as an environment (**Environments → Register**, then run `orrery agent` there).
Agents report their GPUs and installed frameworks, and the console shows them.

### Prepare the data

Use one example per row, in any of these layouts (CSV, JSONL, Parquet, or an import from Hugging Face):

| Columns | Meaning |
|---|---|
| `prompt`, `completion` (or `prompt`/`response`, `question`/`answer`, `input`/`output`) | single-turn pairs |
| `instruction`, `input` (optional), `output` | Alpaca-style instructions |
| `messages` | chat turns `[{"role": "user"/"assistant"/"system", "content": "…"}]`; the last assistant turn is the target |
| `text` | raw text, for continued pre-training (loss on every token) |

A few hundred high-quality, consistent examples usually beat thousands of noisy ones. Fine-tuning teaches tone,
format and task behaviour. It is not a reliable way to add new facts; use retrieval for that.

### Train

Console: **LLM Studio → Fine-tune** (or **Training Jobs → Build a model → Generate text**). Python:

```python
run = c.train(project_id, dataset_id, "llm_finetune", task_type="text_generation", register_as="support-llm",
              params={
                  "base_model": "Qwen/Qwen2.5-0.5B-Instruct",   # any Hugging Face causal LM id, or a local path on the agent
                  "method": "lora",                            # lora | qlora | full
                  "epochs": 3, "learning_rate": 2e-4, "batch_size": 4, "gradient_accumulation": 4,
                  "max_seq_len": 1024, "lora_r": 16, "lora_alpha": 32,
                  "train_on_completion_only": True,            # loss only on the answer, not the prompt
                  "merge_adapter": True,                       # one self-contained model to serve
                  "system_prompt": "You are the ACME support assistant.",
              })
```

What happens during the run:

- The base model is downloaded on the agent. Gated models need `HF_TOKEN` set on the agent; a mirror can be used
  via `HF_ENDPOINT`.
- The prompt format is the tokenizer's own chat template, or a plain Instruction/Response template if it has none.
  The deployed model uses the same format.
- Training loss and learning rate are streamed per step, and held-out loss and perplexity per epoch, starting with
  the base model's own perplexity so you can see the improvement.
- A few sample answers on held-out prompts are stored with the run.
- The package is fully self-contained: the merged weights (or the adapters plus the base model id), the tokenizer,
  the prompt format and the generation defaults.

QLoRA automatically falls back to LoRA when no NVIDIA GPU with bitsandbytes is present, and logs that it did.

### Evaluate and gate

```python
ev = c.evaluate(version_id, eval_dataset_id, gates=[{"metric": "perplexity", "op": "<", "threshold": 12}])
```

LLM metrics are `eval_loss`, `perplexity`, `exact_match` and `token_f1`, with up to 10 sample generations for
review. Passing the gates moves the version to *validated*.

### Deploy

Deploy it like any other model (run a [readiness check](DEPLOYMENT.md#readiness-preflight-and-isolated-environments)
first). The model server then exposes:

- `POST /v1/predict` with `{"inputs": {"prompt": "…", "max_new_tokens": 128, "temperature": 0.2}}` → `{"text": …}`
- `POST /v1/chat/completions` and `POST /v1/completions` in OpenAI format (`stream: true` returns server-sent events)
- `GET /v1/models`

The deployment is also available through the LLM gateway under its deployment name, as described below.

> **Serving at scale:** the built-in runtime runs Hugging Face `generate()` one request at a time, which is fine for
> internal tools and moderate traffic. For high throughput, serve the exported model with vLLM or TGI and register
> that server as an `openai_compatible` connection. You keep the same gateway, keys, guardrails and usage tracking.

---

## 2. Connect hosted and self-hosted models (LLM gateway)

**LLM Studio → Connect a model**, or:

```python
ref = c._json("PUT", "/api/v1/secrets", json={"name": "openai-key", "value": "sk-…"})["ref"]   # keys live in the vault
c.create_llm_connection("assistant", "openai", "gpt-4.1-mini", secret_ref=ref,
                        guardrails={"redact_pii": True, "blocked_terms": ["project-zeus"], "max_input_chars": 20000,
                                    "system_prompt": "Answer concisely."},
                        pricing={"input_per_mtok": 0.4, "output_per_mtok": 1.6}, rate_limit_rpm=600,
                        fallback="assistant-local")
c.create_llm_connection("assistant-local", "openai_compatible", "llama3.1:8b", base_url="http://gpu-01:11434/v1")
```

| Provider | `model` means | Notes |
|---|---|---|
| `openai` | OpenAI model id | `base_url` optional |
| `azure_openai` | your Azure **deployment** name | `base_url=https://<resource>.openai.azure.com`, `api_version` |
| `anthropic` | Claude model id, e.g. `claude-opus-5-5` | Uses the official `anthropic` SDK. Server-side **refusal fallback is on by default**: if the model declines, Anthropic re-runs the request on its recommended fallback model in the same call. Turn it off with `defaults.refusal_fallback=false`. `temperature`/`top_p` are not forwarded, because current Claude models reject them. `max_tokens` defaults to 16000. |
| `openai_compatible` | the server's model name | vLLM, Ollama, LM Studio, TGI, llama.cpp server, hosted OpenAI-compatible APIs |
| `orrery` | an Orrery deployment name | adds guardrails, pricing and rate limits to a fine-tuned model |

Controls on every route:

| Control | What it does |
|---|---|
| `guardrails.redact_pii` | Replaces e-mails, phone numbers, card numbers (Luhn-checked) and IBANs with `[EMAIL]`, `[PHONE]`… **before** the text leaves your network. |
| `guardrails.blocked_terms` | Rejects requests that mention them (`400 policy_violation`). |
| `guardrails.max_input_chars` | Caps the input size. |
| `guardrails.system_prompt` | An enforced system prompt, prepended to every call. |
| `guardrails.detect_injection` | `"block"` rejects user messages that look like prompt-injection attempts ("ignore previous instructions", fake system turns, requests to reveal the system prompt, hidden or encoded instructions) with `400 prompt_injection`. |
| `guardrails.log_payloads` | Stores the redacted prompt and response in the usage log. Off by default, so only metadata is kept. |
| `rate_limit_rpm` | Requests per minute per API key. |
| `fallback` | Another route to use when this one times out, is unreachable, returns 5xx or is rate-limited. |
| `pricing` | USD per million input/output tokens, used for cost reporting. |

**Usage & cost** shows requests, error rate, tokens, cost, p50/p95 latency, time to first token, user feedback,
answer quality (faithfulness, "don't know" rate, injection rate), fallbacks and redactions per route.
The same data is available from `GET /api/v1/llm/usage` and `/api/v1/llm/requests`, and as Prometheus metrics:
`orrery_llm_requests_total`, `orrery_llm_tokens_total` and `orrery_llm_latency_seconds`.

---

## 3. Use the models from your applications

Create an API key with the `inference` scope (**Settings → API keys**), then use any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://orrery.internal:8600/llm/v1", api_key="ork_…")
resp = client.chat.completions.create(
    model="support-llm",                 # a route name or a fine-tuned deployment name
    messages=[{"role": "user", "content": "My card was declined, what should I do?"}],
)
print(resp.choices[0].message.content)
```

```bash
curl http://orrery.internal:8600/llm/v1/chat/completions \
  -H "Authorization: Bearer $ORRERY_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "assistant", "messages": [{"role": "user", "content": "Hello!"}]}'
```

```python
from orrery.sdk import Client
print(Client("http://orrery.internal:8600", api_key="ork_…").chat("assistant", "Hello!"))
```

LangChain, LlamaIndex, the JavaScript `openai` package and other OpenAI-compatible tools work the same way: set the
base URL and the key. To switch providers, change `model`; the code stays the same. Each response carries an
`orrery` block with `served_by`, `fallback_used`, `redactions`, `latency_ms` and `cost_usd`.

| Endpoint | |
|---|---|
| `GET /llm/v1/models` | routes and fine-tuned deployments this key may use |
| `POST /llm/v1/chat/completions` | chat; `stream: true` streams tokens as server-sent events; `tools` for tool calling |
| `POST /llm/v1/feedback` | thumbs up/down or a 1–5 rating on an answer, by `request_id` |
| `POST /llm/v1/embeddings` | pass-through for OpenAI / Azure / OpenAI-compatible routes |

### Streaming

`stream: true` relays tokens as the model produces them, in the OpenAI chunk format, for every provider:
OpenAI-style servers are relayed chunk by chunk, Claude streams through the official SDK, and fine-tuned Orrery
deployments stream from the model runtime. RAG routes stream the answer too.

```python
for chunk in client.chat.completions.create(model="assistant", stream=True,
                                            messages=[{"role": "user", "content": "Write a short welcome note"}]):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

- The **last chunk** has no choices. It carries `usage` and the `orrery` block: `request_id`, `served_by`,
  `ttft_ms` (time to first token), `cost_usd`, and for RAG routes the `citations` and `quality` scores.
- A **fallback** route is used only if the primary fails before the first token, so a caller never receives a
  mixed answer. An error after that point ends the stream with an `error` event.
- Guardrails, rate limits and logging apply as without streaming. When a provider does not report token counts for
  a stream, they are estimated and logged as such.
- Orrery SDK: `for piece in c.chat_stream("assistant", "Hello"):` yields text pieces, then the `orrery` block as a dict.

### Tool calling

Send OpenAI-format `tools` and `tool_choice`. The gateway passes them to OpenAI, Azure OpenAI and OpenAI-compatible
servers unchanged, and converts them for Claude in both directions: tool definitions, `tool_calls` in the answer,
assistant tool calls and `role: "tool"` results in the history. With streaming, tool-call arguments arrive as
`delta.tool_calls` fragments, exactly as with OpenAI.

```python
tools = [{"type": "function", "function": {"name": "get_balance", "description": "Account balance",
          "parameters": {"type": "object", "properties": {"account": {"type": "string"}}, "required": ["account"]}}}]
r = client.chat.completions.create(model="claude-route", messages=msgs, tools=tools)
call = r.choices[0].message.tool_calls[0]          # finish_reason == "tool_calls"
msgs += [r.choices[0].message, {"role": "tool", "tool_call_id": call.id, "content": run(call)}]
r = client.chat.completions.create(model="claude-route", messages=msgs, tools=tools)
```

Your application runs the tools; the gateway never executes them. RAG routes and fine-tuned deployments do not
accept `tools` (`400 unsupported`), and the legacy `functions` field is rejected in favour of `tools`.

### Feedback and answer-quality monitoring

Every answer has an `orrery.request_id`. Send what the end user thought of it:

```bash
curl http://orrery.internal:8600/llm/v1/feedback -H "Authorization: Bearer $ORRERY_API_KEY" \
  -H "Content-Type: application/json" -d '{"request_id": "chatcmpl-…", "rating": "down", "comment": "wrong branch hours"}'
```

`rating` is `"up"`, `"down"` or 1–5. The Orrery SDK equivalent is `c.llm_feedback(request_id, "up")`, and the
playground has thumbs buttons. Feedback is stored on the request log entry.

**Alerts** on a route use these metrics (`GET /api/v1/llm/alert-metrics`):

| Metric | |
|---|---|
| `llm_error_rate`, `llm_p95_latency_ms`, `llm_ttft_p95_ms`, `llm_cost_usd` | reliability, speed and spend |
| `llm_thumbs_down_rate` | share of rated answers that users rated down |
| `llm_faithfulness` | mean share of answer sentences supported by the retrieved sources (RAG routes) |
| `llm_unknown_rate` | share of RAG answers that said "I don't know" — a rising value suggests missing content |
| `llm_injection_rate` | share of RAG requests where retrieved passages contained injected instructions |

```python
c._json("POST", "/api/v1/alert-rules", json={"project_id": pid, "name": "Unhappy users", "llm_route": "assistant",
        "metric": "llm_thumbs_down_rate", "op": ">", "threshold": 0.2, "window_s": 3600, "min_samples": 20})
```

Create them in **LLM Studio → Usage & cost → Answer-quality alerts** too. They notify through the project's
channels (Slack, Teams, e-mail, webhooks), with the same cooldown and de-duplication as model alerts.
