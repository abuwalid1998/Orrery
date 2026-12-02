// LLM Studio: gateway connections, playground, usage & cost, integration snippets, fine-tuning entry point.
import { Bell, Bot, KeyRound, MessageSquare, PlugZap, Plus, Send, ShieldCheck, Sparkles, Square, ThumbsDown, ThumbsUp, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, streamChat } from "../api";
import ModelBuilder from "../components/ModelBuilder";
import { Badge, Button, Card, CodeBlock, Empty, Field, Kpi, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const TABS = ["Models & routes", "Playground", "Usage & cost", "Integrate", "Fine-tune"];

export default function LLM() {
  const { project } = useApp();
  const [tab, setTab] = useState(TABS[0]);
  return (
    <>
      <PageHead title="LLM Studio" sub={<>One OpenAI-compatible endpoint — <span className="mono">/llm/v1</span> — for every language model you use: OpenAI, Azure OpenAI, Anthropic Claude, self-hosted (vLLM, Ollama) and the models you fine-tune here. Keys stay in the vault; guardrails, rate limits, fallback and cost tracking apply to every call.</>} />
      <Tabs tabs={TABS} active={tab} onChange={setTab} />
      {tab === TABS[0] && <Connections />}
      {tab === TABS[1] && <Playground />}
      {tab === TABS[2] && <Usage projectId={project?.id} />}
      {tab === TABS[3] && <Integrate />}
      {tab === TABS[4] && <FineTune />}
    </>
  );
}

function useModels() {
  return useFetch<any>("/llm/v1/models");
}

function Connections() {
  const { toast } = useApp();
  const [conns, , reload] = useFetch<any[]>("llm/connections");
  const [models] = useModels();
  const [open, setOpen] = useState(false);
  const [testing, setTesting] = useState<Record<string, any>>({});
  const deployed = (models?.data || []).filter((m: any) => m.owned_by === "orrery" && !(conns || []).find((c) => c.name === m.id));
  const test = async (c: any) => {
    setTesting((t) => ({ ...t, [c.id]: { running: true } }));
    const r = await api.post(`llm/connections/${c.id}/test`).catch((e) => ({ ok: false, error: e.message }));
    setTesting((t) => ({ ...t, [c.id]: r }));
  };
  return (
    <div className="stack">
      <Card pad={false} title="Gateway routes" sub="Callers send the route name as `model`; Orrery forwards to the provider with the stored key."
        actions={<Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>Connect a model</Button>}>
        {!conns?.length && !deployed.length ? <Empty title="No LLMs connected yet" icon={<PlugZap />}>Connect a provider, or fine-tune and deploy a model — deployed LLMs appear here automatically.</Empty> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Route (model)</th><th>Provider</th><th>Upstream</th><th>Guardrails</th><th>Limits</th><th>Fallback</th><th /></tr></thead>
            <tbody>
              {(conns || []).map((c) => {
                const g = c.guardrails || {};
                const t = testing[c.id];
                return (
                  <tr key={c.id}>
                    <td><b className="mono">{c.name}</b>{!c.enabled && <Badge tone="amber" pulse={false}>disabled</Badge>}<div className="tiny muted">{c.description}</div></td>
                    <td><span className="chip">{c.provider}</span></td>
                    <td className="mono tiny">{c.model}{c.base_url && <div className="muted">{fmt.short(c.base_url, 36)}</div>}</td>
                    <td className="tiny">{[g.redact_pii && "PII redaction", g.blocked_terms?.length && `${g.blocked_terms.length} blocked terms`, g.system_prompt && "system prompt", g.max_input_chars && `≤${g.max_input_chars} chars`, g.detect_injection === "block" && "blocks prompt injection", g.log_payloads && "logs payloads"].filter(Boolean).join(" · ") || "—"}</td>
                    <td className="tiny">{c.rate_limit_rpm ? `${c.rate_limit_rpm}/min` : "—"}{c.pricing?.input_per_mtok ? <div className="muted">${c.pricing.input_per_mtok}/${c.pricing.output_per_mtok} per Mtok</div> : null}</td>
                    <td className="mono tiny">{c.fallback || "—"}</td>
                    <td className="right">
                      <div className="row" style={{ justifyContent: "flex-end" }}>
                        {t && !t.running && <span className={`tiny ${t.ok ? "" : ""}`} style={{ color: t.ok ? "var(--green)" : "var(--red)" }}>{t.ok ? `✓ ${fmt.ms(t.latency_ms)} “${fmt.short(t.reply, 24)}”` : `✕ ${fmt.short(t.error, 60)}`}</span>}
                        <Button size="sm" disabled={t?.running} onClick={() => test(c)}>{t?.running ? "testing…" : "Test"}</Button>
                        <Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { if (confirm(`Delete route ${c.name}?`)) { await api.del(`llm/connections/${c.id}`); toast("Route deleted"); reload(); } }} />
                      </div>
                    </td>
                  </tr>);
              })}
              {deployed.map((m: any) => (
                <tr key={m.id}><td><b className="mono">{m.id}</b><div className="tiny muted">fine-tuned in Orrery</div></td><td><span className="chip">orrery</span></td>
                  <td className="mono tiny">deployment {m.id}</td><td className="tiny muted">add a route to set guardrails</td><td>—</td><td>—</td><td /></tr>))}
            </tbody></table></div>}
      </Card>
      {open && <ConnectModal onClose={() => setOpen(false)} onDone={() => { setOpen(false); reload(); }} existing={conns || []} />}
    </div>
  );
}

function ConnectModal({ onClose, onDone, existing }: { onClose: () => void; onDone: () => void; existing: any[] }) {
  const { project, toast } = useApp();
  const [providers] = useFetch<any[]>("llm/providers");
  const [models] = useModels();
  const [f, setF] = useState<any>({ provider: "openai", name: "", model: "", base_url: "", api_version: "", key: "", scope: "project",
    redact_pii: true, detect_injection: true, blocked: "", max_input_chars: "", system_prompt: "", log_payloads: false, rpm: "", inp: "", out: "", fallback: "", refusal_fallback: true, max_tokens: "" });
  const info = (providers || []).find((p) => p.name === f.provider);
  useEffect(() => { if (info && !f.model) setF((x: any) => ({ ...x, model: info.example_model })); }, [info]);
  const save = async () => {
    try {
      let secret_ref = null;
      if (f.key) secret_ref = (await api.put("secrets", { name: `llm-${f.name}`, value: f.key, project_id: f.scope === "project" ? project?.id : null })).ref;
      await api.post("llm/connections", {
        name: f.name, provider: f.provider, model: f.model, base_url: f.base_url || null, api_version: f.api_version || null, secret_ref,
        project_id: f.scope === "project" ? project?.id : null,
        defaults: { ...(f.max_tokens ? { max_tokens: Number(f.max_tokens) } : {}), ...(f.provider === "anthropic" ? { refusal_fallback: f.refusal_fallback } : {}) },
        guardrails: { redact_pii: f.redact_pii, ...(f.detect_injection ? { detect_injection: "block" } : {}), blocked_terms: f.blocked ? f.blocked.split(",").map((s: string) => s.trim()).filter(Boolean) : [],
          ...(f.max_input_chars ? { max_input_chars: Number(f.max_input_chars) } : {}), ...(f.system_prompt ? { system_prompt: f.system_prompt } : {}), log_payloads: f.log_payloads },
        pricing: f.inp || f.out ? { input_per_mtok: Number(f.inp || 0), output_per_mtok: Number(f.out || 0) } : {},
        rate_limit_rpm: f.rpm ? Number(f.rpm) : null, fallback: f.fallback || null,
      });
      toast(`Route ${f.name} created`); onDone();
    } catch (e: any) { toast(e.message, "err"); }
  };
  const needsKey = ["openai", "azure_openai", "anthropic"].includes(f.provider);
  const deployments = (models?.data || []).filter((m: any) => m.owned_by === "orrery");
  return (
    <Modal wide title="Connect a language model" onClose={onClose}
      footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" disabled={!f.name || !f.model || (needsKey && !f.key)} onClick={save}>Create route</Button></>}>
      <div className="grid g3">{(providers || []).map((p) => (
        <button key={p.name} className={`choice ${f.provider === p.name ? "on" : ""}`} onClick={() => setF({ ...f, provider: p.name, model: p.example_model })}>
          <b>{p.title}</b><span className="tiny muted">{p.note}</span></button>))}</div>
      <div className="grid g2">
        <Field label="Route name" hint="what callers send as `model`"><input className="input" value={f.name} placeholder="e.g. assistant-default" onChange={(e) => setF({ ...f, name: e.target.value.replace(/[^A-Za-z0-9._:-]/g, "-") })} /></Field>
        {f.provider === "orrery" ? (
          <Field label="Deployment"><select value={f.model} onChange={(e) => setF({ ...f, model: e.target.value })}><option value="">—</option>{deployments.map((m: any) => <option key={m.id}>{m.id}</option>)}</select></Field>
        ) : <Field label={f.provider === "azure_openai" ? "Azure deployment name" : "Upstream model id"}><input className="input mono" value={f.model} onChange={(e) => setF({ ...f, model: e.target.value })} /></Field>}
        {["azure_openai", "openai_compatible", "openai", "anthropic"].includes(f.provider) && (
          <Field label="Base URL" hint={f.provider === "openai_compatible" || f.provider === "azure_openai" ? "required" : "optional"}>
            <input className="input mono" value={f.base_url} placeholder={f.provider === "openai_compatible" ? "http://localhost:11434/v1" : f.provider === "azure_openai" ? "https://<resource>.openai.azure.com" : "provider default"} onChange={(e) => setF({ ...f, base_url: e.target.value })} /></Field>)}
        {f.provider === "azure_openai" && <Field label="API version"><input className="input mono" value={f.api_version} placeholder="2024-10-21" onChange={(e) => setF({ ...f, api_version: e.target.value })} /></Field>}
        {f.provider !== "orrery" && <Field label="API key" hint={needsKey ? "stored encrypted in the secret vault" : "optional"}><input className="input" type="password" value={f.key} onChange={(e) => setF({ ...f, key: e.target.value })} /></Field>}
        <Field label="Available to"><select value={f.scope} onChange={(e) => setF({ ...f, scope: e.target.value })}><option value="project">this project</option><option value="global">all projects</option></select></Field>
      </div>
      <Card title={<span className="row"><ShieldCheck size={16} /> Guardrails</span>}>
        <div className="grid g2">
          <label className="check"><input type="checkbox" checked={f.redact_pii} onChange={(e) => setF({ ...f, redact_pii: e.target.checked })} /> Redact PII before it leaves (emails, phones, cards, IBANs)</label>
          <label className="check"><input type="checkbox" checked={f.detect_injection} onChange={(e) => setF({ ...f, detect_injection: e.target.checked })} /> Block prompt-injection attempts in user messages</label>
          <label className="check"><input type="checkbox" checked={f.log_payloads} onChange={(e) => setF({ ...f, log_payloads: e.target.checked })} /> Store prompts & responses in the usage log</label>
          <Field label="Blocked terms" hint="comma-separated"><input className="input" value={f.blocked} onChange={(e) => setF({ ...f, blocked: e.target.value })} /></Field>
          <Field label="Max input characters"><input className="input" type="number" value={f.max_input_chars} onChange={(e) => setF({ ...f, max_input_chars: e.target.value })} /></Field>
        </div>
        <Field label="Enforced system prompt" hint="prepended to every request"><textarea rows={2} value={f.system_prompt} onChange={(e) => setF({ ...f, system_prompt: e.target.value })} /></Field>
      </Card>
      <div className="grid g3">
        <Field label="Rate limit" hint="requests/min per key"><input className="input" type="number" value={f.rpm} onChange={(e) => setF({ ...f, rpm: e.target.value })} /></Field>
        <Field label="Input $ / 1M tokens"><input className="input" type="number" step="0.01" value={f.inp} onChange={(e) => setF({ ...f, inp: e.target.value })} /></Field>
        <Field label="Output $ / 1M tokens"><input className="input" type="number" step="0.01" value={f.out} onChange={(e) => setF({ ...f, out: e.target.value })} /></Field>
        <Field label="Fallback route" hint="used when this one is down"><select value={f.fallback} onChange={(e) => setF({ ...f, fallback: e.target.value })}><option value="">none</option>{existing.map((c) => <option key={c.id}>{c.name}</option>)}</select></Field>
        <Field label="Default max tokens"><input className="input" type="number" value={f.max_tokens} onChange={(e) => setF({ ...f, max_tokens: e.target.value })} /></Field>
        {f.provider === "anthropic" && <label className="check"><input type="checkbox" checked={f.refusal_fallback} onChange={(e) => setF({ ...f, refusal_fallback: e.target.checked })} /> Server-side refusal fallback (recommended)</label>}
      </div>
    </Modal>
  );
}

function Playground() {
  const { toast } = useApp();
  const [models] = useModels();
  const [model, setModel] = useState("");
  const [system, setSystem] = useState("");
  const [input, setInput] = useState("");
  const [maxTokens, setMaxTokens] = useState(1024);
  const [stream, setStream] = useState(true);
  const [msgs, setMsgs] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { if (!model && models?.data?.length) setModel(models.data[0].id); }, [models]);
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth" }); }, [msgs]);
  const send = async () => {
    if (!input.trim() || !model) return;
    const history = [...msgs.filter((m) => m.role !== "error"), { role: "user", content: input }];
    const body = { model, max_tokens: maxTokens,
      messages: [...(system ? [{ role: "system", content: system }] : []), ...history.map(({ role, content }) => ({ role, content }))] };
    setMsgs(history); setInput(""); setBusy(true);
    try {
      if (stream) {
        abort.current = new AbortController();
        let text = "";
        setMsgs([...history, { role: "assistant", content: "", streaming: true }]);
        const r = await streamChat(body, (d) => { text += d; setMsgs([...history, { role: "assistant", content: text, streaming: true }]); }, abort.current.signal);
        setMsgs([...history, { role: "assistant", content: text, meta: r.final ? { ...r.final, streamed: true } : null }]);
      } else {
        const r = await api.post("/llm/v1/chat/completions", body);
        setMsgs([...history, { role: "assistant", content: r.choices[0].message.content, meta: r }]);
      }
    } catch (e: any) {
      if (e.name === "AbortError") setMsgs((m) => m.map((x) => (x.streaming ? { ...x, streaming: false, stopped: true } : x)));
      else setMsgs([...history, { role: "error", content: e.message }]);
    } finally { setBusy(false); abort.current = null; }
  };
  const rate = async (i: number, rating: "up" | "down") => {
    const m = msgs[i];
    const rid = m.meta?.orrery?.request_id;
    if (!rid) return;
    try {
      await api.post("/llm/v1/feedback", { request_id: rid, rating });
      setMsgs(msgs.map((x, j) => (j === i ? { ...x, rated: rating } : x)));
      toast("Thanks — feedback recorded on the request");
    } catch (e: any) { toast(e.message, "err"); }
  };
  if (models && !models.data.length) return <Card><Empty title="No models to chat with" icon={<MessageSquare />}>Connect a provider or deploy a fine-tuned model first.</Empty></Card>;
  return (
    <div className="grid g-main">
      <Card title="Chat" actions={<Button size="sm" kind="ghost" onClick={() => setMsgs([])}>Clear</Button>}>
        <div className="chat">
          {msgs.length === 0 && <div className="muted small">Messages go through the gateway exactly like your applications' calls — guardrails, limits, usage logging and feedback included.</div>}
          {msgs.map((m, i) => {
            const o = m.meta?.orrery;
            return (
              <div key={i} className={`msg ${m.role === "error" ? "assistant" : m.role}`} style={m.role === "error" ? { color: "var(--red)" } : undefined}>
                {m.content}{m.streaming && <span className="muted">▍</span>}{m.stopped && <span className="tiny muted"> (stopped)</span>}
                {o?.citations?.length > 0 && <div className="tiny muted mt">Sources: {o.citations.map((c: any) => `[${c.n}] ${c.doc_name}`).join(" · ")}</div>}
                {m.meta && <div className="meta">
                  {o?.served_by} · {o?.upstream_model} · {m.meta.usage?.prompt_tokens}+{m.meta.usage?.completion_tokens} tokens · {fmt.ms(o?.latency_ms)}
                  {o?.ttft_ms != null ? ` · first token ${fmt.ms(o.ttft_ms)}` : ""}{o?.cost_usd ? ` · $${o.cost_usd.toFixed(5)}` : ""}
                  {o?.redactions ? ` · ${o.redactions} redacted` : ""}{o?.fallback_used ? " · fallback" : ""}
                  {o?.quality?.faithfulness != null ? ` · faithfulness ${fmt.pct(o.quality.faithfulness)}` : ""}
                  {o?.quality?.injection_flagged ? ` · ${o.quality.injection_flagged} injected passage(s) removed` : ""}
                  {o?.request_id && <span className="row" style={{ display: "inline-flex", gap: 4, marginLeft: 8 }}>
                    <button className={`btn sm ghost ${m.rated === "up" ? "primary" : ""}`} title="Good answer" disabled={!!m.rated} onClick={() => rate(i, "up")}><ThumbsUp size={12} /></button>
                    <button className={`btn sm ghost ${m.rated === "down" ? "primary" : ""}`} title="Bad answer" disabled={!!m.rated} onClick={() => rate(i, "down")}><ThumbsDown size={12} /></button>
                  </span>}
                </div>}
              </div>);
          })}
          {busy && !stream && <div className="msg assistant muted">…</div>}
          <div ref={end} />
        </div>
        <div className="row mt">
          <textarea rows={2} style={{ flex: 1 }} value={input} placeholder="Ask something… (Enter to send, Shift+Enter for a new line)" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
          {busy && stream ? <Button icon={<Square />} onClick={() => abort.current?.abort()}>Stop</Button>
            : <Button kind="primary" icon={<Send />} disabled={busy || !input.trim()} onClick={send}>Send</Button>}
        </div>
      </Card>
      <Card title="Settings">
        <div className="stack">
          <Field label="Model / route"><select value={model} onChange={(e) => setModel(e.target.value)}>{(models?.data || []).map((m: any) => <option key={m.id} value={m.id}>{m.id} · {m.owned_by}</option>)}</select></Field>
          <Field label="System prompt" hint="optional"><textarea rows={4} value={system} onChange={(e) => setSystem(e.target.value)} /></Field>
          <Field label="Max tokens"><input className="input" type="number" value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} /></Field>
          <label className="check"><input type="checkbox" checked={stream} onChange={(e) => setStream(e.target.checked)} /> Stream tokens as they are generated</label>
        </div>
      </Card>
    </div>
  );
}

function Usage({ projectId }: { projectId?: string }) {
  const [window, setWindow] = useState(86400);
  const [u] = useFetch<any>(`llm/usage?window_s=${window}${projectId ? `&project_id=${projectId}` : ""}`, 10000);
  const [reqs] = useFetch<any[]>("llm/requests?limit=50", 10000);
  return (
    <div className="stack">
      <div className="row">{[[3600, "1 h"], [86400, "24 h"], [7 * 86400, "7 d"], [30 * 86400, "30 d"]].map(([s, l]) => (
        <button key={s} className={`btn sm ${window === s ? "primary" : ""}`} onClick={() => setWindow(s as number)}>{l}</button>))}</div>
      <div className="grid g4">
        <Kpi label="Requests" value={fmt.num(u?.totals?.requests, 0)} delta={`${fmt.num(u?.totals?.errors, 0)} errors`} />
        <Kpi label="Prompt tokens" value={fmt.num(u?.totals?.prompt_tokens, 0)} />
        <Kpi label="Completion tokens" value={fmt.num(u?.totals?.completion_tokens, 0)} />
        <Kpi label="Cost" value={`$${fmt.num(u?.totals?.cost_usd, 4)}`} delta="from route pricing" />
      </div>
      <Card pad={false} title="By route">
        {!u?.connections?.length ? <Empty title="No LLM traffic in this window" icon={<Bot />} /> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Route</th><th>Requests</th><th>Error rate</th><th>Tokens in/out</th><th>Cost</th><th>p50</th><th>p95</th><th>First token p50</th><th>👍 / 👎</th><th>Faithfulness</th><th>Injection</th><th>Fallbacks</th><th>PII redactions</th></tr></thead>
            <tbody>{u.connections.map((c: any) => (
              <tr key={c.connection}><td className="mono"><b>{c.connection}</b></td><td>{c.requests}</td><td>{fmt.pct(c.error_rate)}</td>
                <td className="mono small">{fmt.num(c.prompt_tokens, 0)} / {fmt.num(c.completion_tokens, 0)}</td><td className="mono">${fmt.num(c.cost_usd, 5)}</td>
                <td>{fmt.ms(c.p50_ms)}</td><td>{fmt.ms(c.p95_ms)}</td><td>{c.ttft_p50_ms != null ? fmt.ms(c.ttft_p50_ms) : "—"}</td>
                <td className="small">{c.thumbs_up || 0} / {c.thumbs_down || 0}{c.satisfaction != null && <div className="tiny muted">{fmt.pct(c.satisfaction)} satisfied</div>}</td>
                <td>{c.faithfulness != null ? fmt.pct(c.faithfulness) : "—"}{c.unknown_rate ? <div className="tiny muted">{fmt.pct(c.unknown_rate)} “don't know”</div> : null}</td>
                <td>{c.injection_rate ? <Badge tone="amber" pulse={false}>{fmt.pct(c.injection_rate)}</Badge> : "—"}</td>
                <td>{c.fallbacks}</td><td>{c.redactions}</td></tr>))}</tbody></table></div>}
      </Card>
      <QualityAlerts projectId={projectId} routes={(u?.connections || []).map((c: any) => c.connection)} />
      <Card pad={false} title="Recent requests" sub="metadata only unless a route stores payloads">
        <div className="table-wrap"><table className="table"><thead><tr><th>When</th><th>Route</th><th>Served by</th><th>Caller</th><th>Status</th><th>Tokens</th><th>Latency</th><th>Cost</th><th>Feedback</th></tr></thead>
          <tbody>{(reqs || []).map((r) => (
            <tr key={r.id}><td className="tiny muted">{fmt.ago(r.ts)}</td><td className="mono small">{r.connection_name}</td><td className="mono tiny">{r.served_by}{r.fallback_used ? " (fallback)" : ""}</td>
              <td className="tiny">{r.actor}</td><td><Badge tone={r.status < 400 ? "green" : "red"} pulse={false}>{String(r.status)}</Badge>{r.error && <div className="tiny muted">{fmt.short(r.error, 60)}</div>}</td>
              <td className="mono tiny">{r.prompt_tokens}+{r.completion_tokens}</td><td>{fmt.ms(r.latency_ms)}{r.streamed && <div className="tiny muted">streamed · {fmt.ms(r.ttft_ms)} first token</div>}</td><td className="mono tiny">${fmt.num(r.cost_usd, 5)}</td>
              <td>{r.feedback_score == null ? "—" : r.feedback_score > 0 ? <ThumbsUp size={14} color="var(--green)" /> : r.feedback_score < 0 ? <ThumbsDown size={14} color="var(--red)" /> : "·"}{r.feedback_comment && <div className="tiny muted">{fmt.short(r.feedback_comment, 50)}</div>}</td></tr>))}</tbody></table></div>
      </Card>
    </div>
  );
}

function QualityAlerts({ projectId, routes }: { projectId?: string; routes: string[] }) {
  const { toast } = useApp();
  const [metrics] = useFetch<any[]>("llm/alert-metrics");
  const [rules, , reload] = useFetch<any[]>(projectId ? `alert-rules?project_id=${projectId}` : null);
  const [f, setF] = useState<any>({ route: "", metric: "llm_thumbs_down_rate", op: ">", threshold: 0.2, window_s: 3600, min_samples: 20, severity: "warning" });
  const llmRules = (rules || []).filter((r) => r.llm_route);
  const add = async () => {
    try {
      await api.post("alert-rules", { project_id: projectId, name: `${f.route}: ${f.metric} ${f.op} ${f.threshold}`, llm_route: f.route, metric: f.metric,
        op: f.op, threshold: Number(f.threshold), window_s: Number(f.window_s), min_samples: Number(f.min_samples), severity: f.severity });
      toast("Alert rule created"); reload();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Card title={<span className="row"><Bell size={16} /> Answer-quality alerts</span>} sub="Alert when users are unhappy, answers stop being grounded, injection attempts spike, latency or cost drift. Alerts go to the project's notification channels.">
      <div className="grid g4">
        <Field label="Route"><select value={f.route} onChange={(e) => setF({ ...f, route: e.target.value })}><option value="">—</option>{routes.map((r) => <option key={r}>{r}</option>)}</select></Field>
        <Field label="Metric" hint={(metrics || []).find((m) => m.name === f.metric)?.description}><select value={f.metric} onChange={(e) => setF({ ...f, metric: e.target.value })}>{(metrics || []).map((m) => <option key={m.name}>{m.name}</option>)}</select></Field>
        <Field label="Condition"><div className="row"><select value={f.op} style={{ width: 70 }} onChange={(e) => setF({ ...f, op: e.target.value })}>{[">", ">=", "<", "<="].map((o) => <option key={o}>{o}</option>)}</select>
          <input className="input" type="number" step="0.01" value={f.threshold} onChange={(e) => setF({ ...f, threshold: e.target.value })} /></div></Field>
        <Field label="Window · min samples"><div className="row"><select value={f.window_s} onChange={(e) => setF({ ...f, window_s: e.target.value })}>{[[900, "15 min"], [3600, "1 h"], [86400, "24 h"]].map(([s, l]) => <option key={s} value={s}>{l}</option>)}</select>
          <input className="input" type="number" value={f.min_samples} onChange={(e) => setF({ ...f, min_samples: e.target.value })} /></div></Field>
      </div>
      <div className="row mt"><Button kind="primary" icon={<Plus />} disabled={!projectId || !f.route} onClick={add}>Add alert rule</Button></div>
      {llmRules.length > 0 && <div className="table-wrap mt"><table className="table"><thead><tr><th>Rule</th><th>Route</th><th>Condition</th><th>Window</th><th /></tr></thead>
        <tbody>{llmRules.map((r) => (
          <tr key={r.id}><td>{r.name}</td><td className="mono small">{r.llm_route}</td><td className="mono small">{r.metric} {r.op} {r.threshold}</td><td className="tiny">{fmt.num(r.window_s / 60, 0)} min · ≥{r.min_samples}</td>
            <td className="right"><Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { await api.del(`alert-rules/${r.id}`); reload(); }} /></td></tr>))}</tbody></table></div>}
    </Card>
  );
}

function Integrate() {
  const [models] = useModels();
  const [model, setModel] = useState("");
  const [lang, setLang] = useState("Python (OpenAI SDK)");
  useEffect(() => { if (!model && models?.data?.length) setModel(models.data[0].id); }, [models]);
  const [snips] = useFetch<any>(model ? `llm/snippets?model=${encodeURIComponent(model)}&base_url=${encodeURIComponent(window.location.origin)}` : null);
  const key: Record<string, string> = { "Python (OpenAI SDK)": "python_openai", "JavaScript (OpenAI SDK)": "javascript_openai", cURL: "curl", "Python (Orrery SDK)": "python_orrery", LangChain: "langchain" };
  return (
    <div className="grid g-main">
      <Card title="Call any model with the tools you already use" sub="Point any OpenAI-compatible client at the gateway; switch providers by changing `model`, not code.">
        <div className="row wrap mb">{Object.keys(key).map((k) => <button key={k} className={`btn sm ${lang === k ? "primary" : ""}`} onClick={() => setLang(k)}>{k}</button>)}</div>
        {snips ? <CodeBlock code={snips[key[lang]]} /> : <div className="muted small">Connect or deploy a model first.</div>}
      </Card>
      <Card title="Checklist">
        <div className="stack small">
          <Field label="Model / route"><select value={model} onChange={(e) => setModel(e.target.value)}>{(models?.data || []).map((m: any) => <option key={m.id}>{m.id}</option>)}</select></Field>
          <div><KeyRound size={14} style={{ verticalAlign: "-2px" }} /> Create an API key with the <span className="chip">inference</span> scope in <b>Settings → API keys</b>.</div>
          <div>Base URL: <span className="mono">{window.location.origin}/llm/v1</span></div>
          <div className="muted tiny">Endpoints: <span className="mono">GET /models</span>, <span className="mono">POST /chat/completions</span> (streaming and tool calling), <span className="mono">POST /feedback</span>, <span className="mono">POST /embeddings</span>. Fine-tuned deployments also expose the Orrery predict API and their own <span className="mono">/v1/chat/completions</span>.</div>
        </div>
      </Card>
    </div>
  );
}

function FineTune() {
  const { project } = useApp();
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  const [runs] = useFetch<any[]>(project ? `training-runs?project_id=${project.id}` : null, 5000);
  const llmRuns = (runs || []).filter((r) => r.task_type === "text_generation");
  return (
    <div className="stack">
      <div className="grid g3">
        {[["1 · Prepare data", "Upload a CSV / JSONL with prompt + completion (or instruction/output, chat messages, or plain text). A few hundred high-quality examples go a long way."],
          ["2 · Fine-tune", "LoRA adapters on an open model (Qwen, Llama, Mistral, Phi…). QLoRA on NVIDIA GPUs. Loss, perplexity and sample answers are tracked per epoch."],
          ["3 · Evaluate & deploy", "Gate on perplexity / exact match, run a preflight, deploy — then call it through this gateway with any OpenAI client."]].map(([t, d]) => (
          <div key={t} className="card card-pad"><b>{t}</b><div className="small muted mt">{d}</div></div>))}
      </div>
      <Card title="LLM fine-tuning runs" actions={<Button kind="primary" icon={<Sparkles />} disabled={!project} onClick={() => setOpen(true)}>Fine-tune an LLM</Button>} pad={false}>
        {!llmRuns.length ? <Empty title="No fine-tuning runs yet" icon={<Sparkles />}>Needs <span className="mono">pip install "orrery[llm]"</span> on the agent; a GPU is strongly recommended beyond small models.</Empty> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Run</th><th>Base model</th><th>Method</th><th>Status</th><th>Perplexity</th><th>Started</th></tr></thead>
            <tbody>{llmRuns.map((r) => (
              <tr key={r.id} className="click" onClick={() => nav(`/runs/${r.id}`)}><td><b>{r.name || r.id}</b></td><td className="mono tiny">{r.params?.base_model}</td><td>{r.params?.method || "lora"}</td>
                <td><Badge>{r.status}</Badge></td><td className="mono">{fmt.num(r.metrics?.test_perplexity, 2)} <span className="tiny muted">from {fmt.num(r.metrics?.test_baseline_perplexity, 2)}</span></td><td className="tiny muted">{fmt.ago(r.created_at)}</td></tr>))}</tbody></table></div>}
      </Card>
      {open && <ModelBuilder initialTask="text_generation" onClose={() => setOpen(false)} onDone={(rs) => nav(`/runs/${rs[0].id}`)} />}
    </div>
  );
}
