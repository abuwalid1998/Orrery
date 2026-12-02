// Knowledge bases (RAG): documents → versioned builds with a validation gate → search → evaluate → connect an LLM.
import { AlertTriangle, BookOpen, CalendarClock, CheckCircle2, FileText, Globe, Hammer, Library, MessageSquare, Plus, RefreshCw, Search as SearchIcon, Send, Trash2, Upload, XCircle } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Kpi, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const VTONE: Record<string, string> = { PASS: "green", PASS_WITH_WARNINGS: "amber", FAIL: "red", NOT_VALIDATED: "" };
const ICON: Record<string, any> = { pass: <CheckCircle2 color="var(--green)" />, warn: <AlertTriangle color="var(--amber)" />, fail: <XCircle color="var(--red)" /> };

export function KnowledgeBases() {
  const { project } = useApp();
  const [kbs, , reload] = useFetch<any[]>(project ? `knowledge-bases?project_id=${project.id}` : null, 5000);
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Knowledge Bases" sub="Retrieval-augmented generation: turn documents into a validated, versioned search index in the vector store of your choice, then connect any LLM to answer from it with citations."
        actions={<Button kind="primary" icon={<Plus />} disabled={!project} onClick={() => setOpen(true)}>New knowledge base</Button>} />
      {!kbs?.length ? <Card><Empty title="No knowledge bases yet" icon={<Library />}>Create one, upload your policies, manuals or FAQs, build it and connect an LLM.</Empty></Card> :
        <div className="grid g2">{kbs.map((kb) => (
          <Card key={kb.id} title={<span className="row"><Library size={17} color="var(--brass)" />{kb.name}</span>} sub={kb.description || "—"}
            actions={kb.active ? <Badge tone={VTONE[kb.active.validation_status]} pulse={false}>{`v${kb.active.version} active`}</Badge> : <Badge tone="" pulse={false}>not built</Badge>}>
            <div className="row wrap small mb">
              <span className="chip">{kb.embedding.provider}{kb.embedding.model ? `: ${fmt.short(kb.embedding.model, 28)}` : kb.embedding.connection ? `: ${kb.embedding.connection}` : ""}</span>
              <span className="chip">{kb.store.type}{kb.store.collection ? `/${kb.store.collection}` : ""}</span>
              <span className="chip">{kb.chunking.strategy} · {kb.chunking.chunk_size}</span>
            </div>
            <div className="small muted">{kb.documents} documents{kb.pending_documents ? ` (${kb.pending_documents} not yet built)` : ""} · {kb.active?.chunks ?? 0} chunks
              {kb.rag_routes.length > 0 && <> · routes {kb.rag_routes.map((r: string) => <span key={r} className="chip">{r}</span>)}</>}</div>
            <div className="row mt"><Button size="sm" kind="primary" onClick={() => nav(`/knowledge/${kb.id}`)}>Open</Button>
              {kb.latest_version && ["queued", "building"].includes(kb.latest_version.status) && <Badge>{kb.latest_version.status}</Badge>}</div>
          </Card>))}</div>}
      {open && <CreateKB onClose={() => setOpen(false)} onDone={(kb) => { reload(); nav(`/knowledge/${kb.id}`); }} />}
    </>
  );
}

function CreateKB({ onClose, onDone }: { onClose: () => void; onDone: (kb: any) => void }) {
  const { project, toast } = useApp();
  const [stores] = useFetch<any[]>("vector-stores");
  const [providers] = useFetch<any[]>("embedding-providers");
  const [conns] = useFetch<any[]>("llm/connections");
  const [f, setF] = useState<any>({ name: "", description: "", provider: "builtin", model: "sentence-transformers/all-MiniLM-L6-v2", connection: "",
    strategy: "recursive", chunk_size: 800, overlap: 120, redact_pii: false, store: "builtin", url: "http://localhost:6333", collection: "", api_key: "", dsn: "", table: "orrery_chunks" });
  const save = async () => {
    try {
      let secret_ref: string | null = null;
      const secretValue = f.store === "qdrant" ? f.api_key : f.store === "pgvector" ? f.dsn : "";
      if (secretValue) secret_ref = (await api.put("secrets", { name: `kb-${f.name}-${f.store}`.replace(/[^\w.-]/g, "-"), value: secretValue, project_id: project.id })).ref;
      const kb = await api.post("knowledge-bases", {
        project_id: project.id, name: f.name, description: f.description || null,
        embedding: f.provider === "builtin" ? { provider: "builtin" } : f.provider === "transformers" ? { provider: "transformers", model: f.model } : { provider: "connection", connection: f.connection },
        chunking: { strategy: f.strategy, chunk_size: Number(f.chunk_size), overlap: Number(f.overlap), redact_pii: f.redact_pii },
        store: f.store === "builtin" ? { type: "builtin" } : f.store === "qdrant" ? { type: "qdrant", url: f.url, collection: f.collection || f.name.replace(/\W/g, "_"), ...(secret_ref ? { secret_ref } : {}) }
          : { type: "pgvector", table: f.table, secret_ref },
      });
      toast(`Knowledge base ${kb.name} created`); onDone(kb);
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal wide title="New knowledge base" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" disabled={!f.name || (f.store === "pgvector" && !f.dsn) || (f.provider === "connection" && !f.connection)} onClick={save}>Create</Button></>}>
      <div className="grid g2">
        <Field label="Name"><input className="input" value={f.name} placeholder="e.g. customer-policies" onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
        <Field label="Description"><input className="input" value={f.description} onChange={(e) => setF({ ...f, description: e.target.value })} /></Field>
      </div>
      <Card title="1 · Embeddings" sub="how text becomes vectors">
        <div className="grid g3">{(providers || []).map((p) => (
          <button key={p.name} className={`choice ${f.provider === p.name ? "on" : ""}`} onClick={() => setF({ ...f, provider: p.name })}><b>{p.title}</b><span className="tiny muted">{p.note}</span></button>))}</div>
        {f.provider === "transformers" && <Field label="Hugging Face model"><input className="input mono" value={f.model} onChange={(e) => setF({ ...f, model: e.target.value })} /></Field>}
        {f.provider === "connection" && <Field label="LLM connection with an embeddings API" hint="its model must be an embedding model, e.g. text-embedding-3-small or nomic-embed-text">
          <select value={f.connection} onChange={(e) => setF({ ...f, connection: e.target.value })}><option value="">—</option>
            {(conns || []).filter((c) => ["openai", "azure_openai", "openai_compatible"].includes(c.provider)).map((c) => <option key={c.id}>{c.name}</option>)}</select></Field>}
      </Card>
      <Card title="2 · Chunking" sub="how documents are split">
        <div className="grid g3">
          <Field label="Strategy"><select value={f.strategy} onChange={(e) => setF({ ...f, strategy: e.target.value })}>
            <option value="recursive">recursive (paragraphs → sentences)</option><option value="markdown">markdown sections (keeps headings)</option><option value="fixed">fixed window</option></select></Field>
          <Field label="Chunk size" hint="characters ≈ 4 per token"><input className="input" type="number" value={f.chunk_size} onChange={(e) => setF({ ...f, chunk_size: e.target.value })} /></Field>
          <Field label="Overlap"><input className="input" type="number" value={f.overlap} onChange={(e) => setF({ ...f, overlap: e.target.value })} /></Field>
        </div>
        <label className="check mt"><input type="checkbox" checked={f.redact_pii} onChange={(e) => setF({ ...f, redact_pii: e.target.checked })} /> Redact personal data (e-mails, phones, cards, IBANs) before indexing</label>
      </Card>
      <Card title="3 · Vector store" sub="where vectors live">
        <div className="grid g3">{(stores || []).map((s) => (
          <button key={s.name} className={`choice ${f.store === s.name ? "on" : ""}`} onClick={() => setF({ ...f, store: s.name })}><b>{s.title}</b><span className="tiny muted">{s.note}</span></button>))}</div>
        {f.store === "qdrant" && <div className="grid g3 mt">
          <Field label="URL"><input className="input mono" value={f.url} onChange={(e) => setF({ ...f, url: e.target.value })} /></Field>
          <Field label="Collection"><input className="input mono" value={f.collection} placeholder={f.name.replace(/\W/g, "_")} onChange={(e) => setF({ ...f, collection: e.target.value })} /></Field>
          <Field label="API key" hint="optional; stored in the vault"><input className="input" type="password" value={f.api_key} onChange={(e) => setF({ ...f, api_key: e.target.value })} /></Field></div>}
        {f.store === "pgvector" && <div className="grid g2 mt">
          <Field label="DSN" hint="stored in the vault"><input className="input mono" type="password" value={f.dsn} placeholder="postgresql+psycopg://user:pass@host:5432/db" onChange={(e) => setF({ ...f, dsn: e.target.value })} /></Field>
          <Field label="Table"><input className="input mono" value={f.table} onChange={(e) => setF({ ...f, table: e.target.value })} /></Field></div>}
      </Card>
    </Modal>
  );
}

const TABS = ["Documents", "Sources & refresh", "Versions & validation", "Search", "Evaluate", "Assistant"];

export function KnowledgeBaseDetail() {
  const { id } = useParams();
  const { toast } = useApp();
  const [kb, , reload] = useFetch<any>(`knowledge-bases/${id}`, 3000);
  const [tab, setTab] = useState(TABS[0]);
  const nav = useNavigate();
  if (!kb) return null;
  const building = kb.latest_version && ["queued", "building"].includes(kb.latest_version.status);
  const build = async () => { try { await api.post(`knowledge-bases/${id}/build`); toast("Build started"); setTab(TABS[2]); reload(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <>
      <PageHead crumbs={<><Link to="/knowledge">Knowledge Bases</Link> / {kb.name}</>} title={<>{kb.name} {kb.active ? <Badge tone={VTONE[kb.active.validation_status]} pulse={false}>{`v${kb.active.version} active`}</Badge> : <Badge pulse={false}>not built</Badge>}</>}
        sub={<>{kb.description || "—"} · <span className="chip">embeddings: {kb.embedding.provider}{kb.embedding.model ? ` ${kb.embedding.model}` : kb.embedding.connection ? ` ${kb.embedding.connection}` : ""}</span> <span className="chip">store: {kb.store.type}</span> <span className="chip">chunks: {kb.chunking.strategy}/{kb.chunking.chunk_size}</span></>}
        actions={<>
          <Button icon={<Hammer />} kind="primary" disabled={building || !kb.documents} onClick={build}>{building ? `${kb.latest_version.status}…` : kb.pending_documents ? `Build (${kb.pending_documents} new)` : "Rebuild"}</Button>
          <Button kind="ghost" icon={<Trash2 />} onClick={async () => { if (confirm(`Delete knowledge base ${kb.name}?`)) { try { await api.del(`knowledge-bases/${id}`); nav("/knowledge"); } catch (e: any) { toast(e.message, "err"); } } }} />
        </>} />
      <div className="grid g4 mb">
        <Kpi label="Documents" value={kb.documents} delta={kb.pending_documents ? `${kb.pending_documents} not built yet` : "all built"} icon={<FileText />} />
        <Kpi label="Chunks" value={fmt.num(kb.active?.chunks, 0)} delta={kb.active ? `active v${kb.active.version}` : "—"} icon={<BookOpen />} />
        <Kpi label="Validation" value={kb.active ? kb.active.validation_status.replace(/_/g, " ").toLowerCase() : "—"} icon={<CheckCircle2 />} />
        <Kpi label="LLM routes" value={kb.rag_routes.length} delta={kb.rag_routes.join(", ") || "connect one in Assistant"} icon={<MessageSquare />} />
      </div>
      <Tabs tabs={TABS} active={tab} onChange={setTab} />
      {tab === TABS[0] && <Documents kb={kb} onChange={reload} />}
      {tab === TABS[1] && <Sources kb={kb} onRefresh={() => { setTab(TABS[2]); reload(); }} />}
      {tab === TABS[2] && <Versions kb={kb} onChange={reload} />}
      {tab === TABS[3] && <SearchTab kb={kb} />}
      {tab === TABS[4] && <Evaluate kb={kb} />}
      {tab === TABS[5] && <Assistant kb={kb} onChange={reload} />}
    </>
  );
}

function Documents({ kb, onChange }: { kb: any; onChange: () => void }) {
  const { project, toast } = useApp();
  const [docs, , reload] = useFetch<any[]>(`knowledge-bases/${kb.id}/documents`, 5000);
  const [datasets] = useFetch<any[]>(`datasets?project_id=${project.id}`);
  const [drag, setDrag] = useState(false);
  const [text, setText] = useState<any>(null);
  const [fromDs, setFromDs] = useState<any>(null);
  const input = useRef<HTMLInputElement>(null);
  const upload = async (files: FileList | File[]) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    try {
      const r = await api.form(`/api/v1/knowledge-bases/${kb.id}/documents`, fd);
      toast(`${r.added.length} added${r.rejected.length ? `, ${r.rejected.length} rejected (${r.rejected.map((x: any) => x.name).join(", ")})` : ""}`, r.rejected.length ? "err" : "ok");
      reload(); onChange();
    } catch (e: any) { toast(e.message, "err"); }
  };
  const ds = (datasets || []).find((d) => d.id === fromDs?.dataset_id);
  return (
    <div className="stack">
      <div className={`card card-pad dropzone ${drag ? "on" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }} onClick={() => input.current?.click()}>
        <Upload /><div><b>Drop files here</b> or click to choose — PDF, Word (.docx), Markdown, HTML, text, CSV, JSON/JSONL · up to 100 MB each</div>
        <input ref={input} type="file" multiple hidden accept=".pdf,.docx,.md,.markdown,.txt,.rst,.html,.htm,.csv,.tsv,.json,.jsonl,.log" onChange={(e) => e.target.files && upload(e.target.files)} />
      </div>
      <div className="row"><Button size="sm" onClick={() => setText({ name: "", text: "" })}>Paste text</Button><Button size="sm" onClick={() => setFromDs({ dataset_id: datasets?.[0]?.id || "", text_column: "", title_column: "" })}>From a dataset column</Button></div>
      <Card pad={false} title="Documents" sub="duplicates are detected by content digest; rebuild after changes">
        {!docs?.length ? <Empty title="No documents yet" icon={<FileText />} /> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Document</th><th>Source</th><th>Status</th><th>Chunks</th><th>Size</th><th>Added</th><th /></tr></thead>
            <tbody>{docs.map((d) => (
              <tr key={d.id}><td><b>{d.name}</b>{d.error && <div className="tiny" style={{ color: d.status === "duplicate" ? "var(--muted)" : "var(--red)" }}>{d.error}</div>}</td>
                <td><span className="chip">{d.source}</span></td>
                <td><Badge tone={{ indexed: "green", pending: "blue", failed: "red", duplicate: "" }[d.status as string] ?? ""} pulse={false}>{d.status}</Badge></td>
                <td>{d.chunks || "—"}</td><td className="tiny">{fmt.bytes(d.size_bytes)}</td><td className="tiny muted">{fmt.ago(d.created_at)}</td>
                <td className="right"><Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { await api.del(`knowledge-bases/${kb.id}/documents/${d.id}`); reload(); onChange(); }} /></td></tr>))}</tbody></table></div>}
      </Card>
      {text && <Modal title="Paste text" onClose={() => setText(null)} footer={<><Button onClick={() => setText(null)}>Cancel</Button><Button kind="primary" disabled={!text.name || !text.text}
        onClick={async () => { try { await api.post(`knowledge-bases/${kb.id}/documents/text`, text); toast("Document added"); setText(null); reload(); onChange(); } catch (e: any) { toast(e.message, "err"); } }}>Add</Button></>}>
        <Field label="Title"><input className="input" value={text.name} onChange={(e) => setText({ ...text, name: e.target.value })} /></Field>
        <Field label="Text" hint="Markdown headings are kept as sections"><textarea rows={12} value={text.text} onChange={(e) => setText({ ...text, text: e.target.value })} /></Field>
      </Modal>}
      {fromDs && <Modal title="Documents from a dataset" onClose={() => setFromDs(null)} footer={<><Button onClick={() => setFromDs(null)}>Cancel</Button><Button kind="primary" disabled={!fromDs.text_column}
        onClick={async () => { try { const r = await api.post(`knowledge-bases/${kb.id}/documents/from-dataset`, { ...fromDs, title_column: fromDs.title_column || null }); toast(`${r.added} documents added`); setFromDs(null); reload(); onChange(); } catch (e: any) { toast(e.message, "err"); } }}>Add rows as documents</Button></>}>
        <Field label="Dataset"><select value={fromDs.dataset_id} onChange={(e) => setFromDs({ ...fromDs, dataset_id: e.target.value })}>{(datasets || []).map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}</select></Field>
        <Field label="Text column"><select value={fromDs.text_column} onChange={(e) => setFromDs({ ...fromDs, text_column: e.target.value })}><option value="">—</option>{(ds?.schema?.columns || []).map((c: any) => <option key={c.name}>{c.name}</option>)}</select></Field>
        <Field label="Title column" hint="optional"><select value={fromDs.title_column} onChange={(e) => setFromDs({ ...fromDs, title_column: e.target.value })}><option value="">—</option>{(ds?.schema?.columns || []).map((c: any) => <option key={c.name}>{c.name}</option>)}</select></Field>
      </Modal>}
    </div>
  );
}

const FIELD_HELP: Record<string, [string, string]> = {
  urls: ["Page or file URLs", "one per line — HTML, PDF, DOCX, Markdown, text"],
  url: ["Sitemap URL", "https://example.com/sitemap.xml (sitemap indexes are followed; other hosts are skipped)"],
  include: ["Include paths (regex)", "e.g. /policies/ — only matching URLs are synced"],
  max_pages: ["Max pages", "default 500"],
  bucket: ["Bucket", ""], prefix: ["Prefix", "e.g. kb/"], endpoint_url: ["Endpoint URL", "MinIO / S3-compatible only"],
  region: ["Region", "e.g. us-east-1"], access_key_id: ["Access key id", ""],
  tenant_id: ["Tenant (directory) id", "Entra ID tenant"], client_id: ["App (client) id", "app registration with Sites.Read.All (application)"],
  site: ["Site", "contoso.sharepoint.com:/sites/Policies"], drive: ["Document library", "default: Documents"], folder: ["Folder", "optional, synced recursively"],
};

function Sources({ kb, onRefresh }: { kb: any; onRefresh: () => void }) {
  const { project, toast } = useApp();
  const [types] = useFetch<any[]>("knowledge-source-types");
  const [sources, , reload] = useFetch<any[]>(`knowledge-bases/${kb.id}/sources`, 4000);
  const [schedules, , reloadSch] = useFetch<any[]>(project ? `schedules?project_id=${project.id}` : null);
  const [open, setOpen] = useState(false);
  const [tests, setTests] = useState<Record<string, any>>({});
  const [cron, setCron] = useState("0 2 * * *");
  const mine = (schedules || []).filter((x) => x.action === "kb_refresh" && x.target_id === kb.id);
  const refresh = async (source_ids?: string[]) => {
    try { await api.post(`knowledge-bases/${kb.id}/refresh`, { source_ids: source_ids || null, build: true }); toast("Sync started — a new version is built if anything changed"); reload(); setTimeout(onRefresh, 1500); }
    catch (e: any) { toast(e.message, "err"); }
  };
  const test = async (sid: string) => {
    setTests((t) => ({ ...t, [sid]: { running: true } }));
    const r = await api.post(`knowledge-bases/${kb.id}/sources/${sid}/test`).catch((e) => ({ ok: false, error: e.message }));
    setTests((t) => ({ ...t, [sid]: r }));
  };
  const schedule = async () => {
    try {
      await api.post("schedules", { project_id: project.id, name: `refresh ${kb.name}`, action: "kb_refresh", target_id: kb.id, trigger: { type: "cron", cron } });
      toast("Refresh scheduled"); reloadSch();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <div className="grid g-main">
      <Card pad={false} title="Connected sources" sub="Documents are pulled from these sources and kept in sync: new files are added, changed files replaced, deleted files removed. Every change produces a new version that must pass validation."
        actions={<><Button icon={<RefreshCw />} disabled={!sources?.length} onClick={() => refresh()}>Sync all now</Button><Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>Add source</Button></>}>
        {!sources?.length ? <Empty title="No sources yet" icon={<Globe />}>Connect web pages, a sitemap, a SharePoint document library or an S3 bucket instead of uploading files by hand.</Empty> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Source</th><th>Type</th><th>Last sync</th><th>Result</th><th /></tr></thead>
            <tbody>{sources.map((x) => {
              const r = x.last_result || {};
              const t = tests[x.id];
              return (
                <tr key={x.id}>
                  <td><b>{x.name}</b><div className="tiny muted mono">{fmt.short(x.config.url || x.config.site || x.config.bucket || (x.config.urls || []).join(", "), 60)}{x.config.folder ? ` / ${x.config.folder}` : ""}{x.config.prefix ? `/${x.config.prefix}` : ""}</div></td>
                  <td><span className="chip">{x.type}</span></td>
                  <td className="tiny">{x.last_sync_at ? fmt.ago(x.last_sync_at) : "never"} {x.last_status && <Badge tone={x.last_status === "ok" ? "green" : x.last_status === "partial" ? "amber" : "red"} pulse={false}>{x.last_status}</Badge>}</td>
                  <td className="tiny">{x.last_result ? <>+{r.added ?? 0} added · {r.updated ?? 0} updated · {r.removed ?? 0} removed · {r.unchanged ?? 0} unchanged{r.failed ? <span style={{ color: "var(--red)" }}> · {r.failed} failed</span> : null}{r.error && <div style={{ color: "var(--red)" }}>{fmt.short(r.error, 90)}</div>}</> : "—"}
                    {t && !t.running && <div style={{ color: t.ok ? "var(--green)" : "var(--red)" }}>{t.ok ? `✓ ${t.items} items reachable${t.sample?.length ? `: ${t.sample.slice(0, 3).join(", ")}…` : ""}` : `✕ ${t.error}`}</div>}</td>
                  <td className="right"><div className="row" style={{ justifyContent: "flex-end" }}>
                    <Button size="sm" disabled={t?.running} onClick={() => test(x.id)}>{t?.running ? "testing…" : "Test"}</Button>
                    <Button size="sm" icon={<RefreshCw />} onClick={() => refresh([x.id])}>Sync</Button>
                    <Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { if (confirm(`Remove source ${x.name}? Documents already synced stay.`)) { await api.del(`knowledge-bases/${kb.id}/sources/${x.id}`); reload(); } }} />
                  </div></td>
                </tr>);
            })}</tbody></table></div>}
      </Card>
      <Card title={<span className="row"><CalendarClock size={16} /> Scheduled refresh</span>} sub="Sync on a schedule. A version is built only when something changed, and only activated if it passes validation.">
        <div className="stack small">
          {mine.map((x) => <div key={x.id} className="row"><span className="chip mono" style={{ whiteSpace: "nowrap" }}>{x.trigger?.cron}</span> {x.name} {!x.enabled && <Badge tone="amber" pulse={false}>paused</Badge>}<span className="tiny muted">{x.next_run_at ? `next run ${new Date(x.next_run_at).toLocaleString()}` : ""}</span></div>)}
          <Field label="Cron (UTC)" hint="0 2 * * * = every night at 02:00"><input className="input mono" value={cron} onChange={(e) => setCron(e.target.value)} /></Field>
          <Button kind="primary" disabled={!sources?.length || !project} onClick={schedule}>Add schedule</Button>
        </div>
      </Card>
      {open && <AddSource kb={kb} types={types || []} onClose={() => setOpen(false)} onDone={() => { setOpen(false); reload(); }} />}
    </div>
  );
}

function AddSource({ kb, types, onClose, onDone }: { kb: any; types: any[]; onClose: () => void; onDone: () => void }) {
  const { project, toast } = useApp();
  const [type, setType] = useState("urls");
  const [name, setName] = useState("");
  const [cfg, setCfg] = useState<Record<string, string>>({});
  const [secret, setSecret] = useState("");
  const info = types.find((t) => t.name === type);
  const save = async () => {
    try {
      const config: any = {};
      for (const k of info.config) {
        const v = (cfg[k] || "").trim();
        if (!v) continue;
        config[k] = k === "urls" ? v.split(/\s+/).filter(Boolean) : k === "max_pages" ? Number(v) : v;
      }
      let secret_ref = null;
      if (secret) secret_ref = (await api.put("secrets", { name: `kb-${kb.name}-${name}`.replace(/[^\w.-]/g, "-"), value: secret, project_id: project.id })).ref;
      await api.post(`knowledge-bases/${kb.id}/sources`, { type, name, config, secret_ref });
      toast(`Source ${name} added — press Sync to pull documents`); onDone();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal title="Add a knowledge source" onClose={onClose}
      footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" disabled={!name || (info?.secret && !secret && type === "sharepoint")} onClick={save}>Add source</Button></>}>
      <div className="grid g2">{types.map((t) => (
        <button key={t.name} className={`choice ${type === t.name ? "on" : ""}`} onClick={() => { setType(t.name); setCfg({}); }}><b>{t.title}</b><span className="tiny muted mono">{t.name}</span></button>))}</div>
      <Field label="Name"><input className="input" value={name} placeholder="e.g. public policies site" onChange={(e) => setName(e.target.value)} /></Field>
      {info?.config.map((k: string) => {
        const [label, hint] = FIELD_HELP[k] || [k, ""];
        return <Field key={k} label={label} hint={hint}>{k === "urls"
          ? <textarea rows={4} className="mono" value={cfg[k] || ""} onChange={(e) => setCfg({ ...cfg, [k]: e.target.value })} />
          : <input className="input mono" value={cfg[k] || ""} onChange={(e) => setCfg({ ...cfg, [k]: e.target.value })} />}</Field>;
      })}
      {info?.secret && <Field label={info.secret[0].toUpperCase() + info.secret.slice(1)} hint="stored encrypted in the secret vault"><input className="input" type="password" value={secret} onChange={(e) => setSecret(e.target.value)} /></Field>}
    </Modal>
  );
}

function Versions({ kb, onChange }: { kb: any; onChange: () => void }) {
  const { toast } = useApp();
  const [versions, , reload] = useFetch<any[]>(`knowledge-bases/${kb.id}/versions`, 2500);
  const [sel, setSel] = useState<number | null>(null);
  const active = sel ?? versions?.[0]?.version;
  const [v] = useFetch<any>(active ? `knowledge-bases/${kb.id}/versions/${active}` : null, 2500);
  const activate = async (n: number, failed: boolean) => {
    let override_reason = null;
    if (failed) { override_reason = prompt("This version failed validation. Reason for activating it anyway (audited):"); if (!override_reason) return; }
    try { await api.post(`knowledge-bases/${kb.id}/versions/${n}/activate`, { override_reason }); toast(`v${n} activated`); reload(); onChange(); } catch (e: any) { toast(e.message, "err"); }
  };
  if (!versions?.length) return <Card><Empty title="Not built yet" icon={<Hammer />}>Add documents, then press <b>Build</b>. Each build is an immutable, validated version.</Empty></Card>;
  return (
    <div className="grid g-main">
      <div className="stack">
        {v && <Card title={<>Version {v.version} <Badge>{v.status}</Badge> <Badge tone={VTONE[v.validation_status]} pulse={false}>{v.validation_status}</Badge></>}
          sub={v.status === "building" ? `${v.progress?.stage || ""} ${v.progress?.total ? `${v.progress.done}/${v.progress.total}` : ""}` : v.validation?.summary}
          actions={v.status === "ready" && !v.active && <Button size="sm" kind="primary" onClick={() => activate(v.version, v.validation_status === "FAIL")}>Activate</Button>}>
          {v.validation?.checks && <div className="checklist">{v.validation.checks.map((c: any) => (
            <div key={c.id} className={`item ${c.status}`}>{ICON[c.status]}<div><b className="small">{c.title}</b> <span className="small muted">— {c.detail}</span>
              {c.remediation && <div className="tiny" style={{ color: "var(--brass)" }}>→ {c.remediation}</div>}</div></div>))}</div>}
          {v.error && <div className="small" style={{ color: "var(--red)" }}>{v.error}</div>}
          <div className="tiny muted mt">Build log</div><CodeBlock className="logs" code={v.logs || "…"} />
        </Card>}
      </div>
      <div className="stack">
        <Card pad={false} title="Versions">
          <table className="table"><tbody>{versions.map((x) => (
            <tr key={x.id} className="click" onClick={() => setSel(x.version)} style={{ background: x.version === active ? "var(--surface-2)" : undefined }}>
              <td><b>v{x.version}</b> {x.active && <Badge tone="brass" pulse={false}>active</Badge>}</td><td><Badge>{x.status}</Badge></td>
              <td><Badge tone={VTONE[x.validation_status]} pulse={false}>{x.validation_status === "PASS_WITH_WARNINGS" ? "warnings" : x.validation_status}</Badge><div className="tiny muted">{x.stats?.chunks ?? "—"} chunks · {fmt.ago(x.created_at)}</div></td></tr>))}</tbody></table>
        </Card>
        {v?.stats?.chunks !== undefined && <Card title="Statistics"><KV items={[
          ["Documents", `${v.stats.documents_indexed}/${v.stats.documents} indexed`], ["Chunks", v.stats.chunks], ["Dimensions", v.stats.dims],
          ["Chunk size (p5/p50/p95)", `${v.stats.chunk_chars?.p5 ?? "—"} / ${v.stats.chunk_chars?.p50 ?? "—"} / ${v.stats.chunk_chars?.p95 ?? "—"}`],
          ["Duplicates", v.stats.duplicate_chunks], ["Redactions", v.stats.redactions],
          ["Prompt-injection passages", v.stats.injection ? `${v.stats.injection.flagged}${v.stats.injection.quarantined ? " (quarantined)" : " (stripped at answer time)"}` : "—"], ["Vectors in store", v.stats.store_count],
          ["Build time", `${v.stats.duration_s}s`], ["Digest", <span className="mono tiny">{fmt.digest(v.digest)}</span>],
          ["Embedding", <span className="tiny">{v.config?.embedding?.provider} {v.config?.embedding?.model || v.config?.embedding?.connection || ""}</span>],
        ]} /></Card>}
      </div>
    </div>
  );
}

function SearchTab({ kb }: { kb: any }) {
  const { toast } = useApp();
  const [q, setQ] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [k, setK] = useState(5);
  const [res, setRes] = useState<any>(null);
  const run = async () => { if (!q.trim()) return; try { setRes(await api.post(`knowledge-bases/${kb.id}/search`, { query: q, mode, top_k: k })); } catch (e: any) { toast(e.message, "err"); } };
  const words = new Set(q.toLowerCase().match(/\w{3,}/g) || []);
  const highlight = (t: string) => t.split(/(\W+)/).map((w, i) => words.has(w.toLowerCase()) ? <mark key={i}>{w}</mark> : w);
  return (
    <div className="stack">
      <div className="row">
        <input className="input" style={{ flex: 1 }} value={q} placeholder="Ask the knowledge base…" onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && run()} />
        <select value={mode} onChange={(e) => setMode(e.target.value)} style={{ width: 130 }}><option value="hybrid">hybrid</option><option value="vector">vector</option><option value="keyword">keyword (BM25)</option></select>
        <select value={k} onChange={(e) => setK(Number(e.target.value))} style={{ width: 90 }}>{[3, 5, 10, 20].map((n) => <option key={n} value={n}>top {n}</option>)}</select>
        <Button kind="primary" icon={<SearchIcon />} onClick={run} disabled={!kb.active}>Search</Button>
      </div>
      {!kb.active && <div className="small muted">Build the knowledge base first.</div>}
      {res && <div className="tiny muted">v{res.version} · {res.mode} · {fmt.ms(res.latency_ms)} · {res.results.length} results</div>}
      {res?.results.map((h: any) => (
        <div key={h.chunk_id} className="card card-pad">
          <div className="row"><span className="rank-num">#{h.rank}</span><b>{h.doc_name}</b>{h.section && <span className="tiny muted">› {h.section}</span>}{h.page && <span className="chip">p. {h.page}</span>}
            <span className="spacer" /><span className="tiny mono muted">{h.vector_score !== null && h.keyword_score !== null ? "fused" : "score"} {fmt.num(h.score, 4)}{h.vector_score !== null ? ` · cos ${fmt.num(h.vector_score, 3)}` : ""}{h.keyword_score !== null ? ` · bm25 ${fmt.num(h.keyword_score, 2)}` : ""}</span></div>
          <div className="small mt" style={{ whiteSpace: "pre-wrap" }}>{highlight(h.text)}</div>
        </div>))}
    </div>
  );
}

function Evaluate({ kb }: { kb: any }) {
  const { toast } = useApp();
  const [evals, , reload] = useFetch<any[]>(`knowledge-bases/${kb.id}/evaluations`, 3000);
  const [conns] = useFetch<any[]>("llm/connections");
  const [sel, setSel] = useState<string | null>(null);
  const [ev] = useFetch<any>(sel ? `kb-evaluations/${sel}` : null, 2000);
  const sample = '[\n  {"question": "How long do refunds take?", "expected_answer": "5 business days", "expected_sources": ["returns-policy.md"]},\n  {"question": "Who won the 1966 World Cup?", "unanswerable": true}\n]';
  const [f, setF] = useState<any>({ source: "generate", n: 20, gen_route: "", questions: sample, rag_route: "", judge_route: "", top_k: 5, mode: "hybrid", min_hit: 0.8, min_acc: "" });
  const rag = (conns || []).filter((c) => c.provider === "rag" && c.model === kb.id);
  const llms = (conns || []).filter((c) => c.provider !== "rag");
  const run = async () => {
    try {
      const gates = [...(f.min_hit !== "" ? [{ metric: "hit_rate", op: ">=", threshold: Number(f.min_hit) }] : []),
        ...(f.min_acc !== "" && f.rag_route ? [{ metric: "answer_accuracy", op: ">=", threshold: Number(f.min_acc) }] : [])];
      const body: any = { rag_route: f.rag_route || null, judge_route: f.judge_route || null, top_k: Number(f.top_k), mode: f.mode, gates };
      if (f.source === "generate") body.generate = { n: Number(f.n), route: f.gen_route || null };
      else body.questions = JSON.parse(f.questions);
      const r = await api.post(`knowledge-bases/${kb.id}/evaluations`, body);
      toast("Evaluation started"); setSel(r.id); reload();
    } catch (e: any) { toast(e.message, "err"); }
  };
  const m = ev?.metrics || {};
  return (
    <div className="grid g-main">
      <div className="stack">
        {ev ? <>
          <div className="row"><b>{ev.name || "Evaluation"}</b><Badge>{ev.status}</Badge><span className="tiny muted">v{ev.version} · {ev.questions?.length} questions{ev.rag_route ? ` · answers via ${ev.rag_route}` : " · retrieval only"}</span></div>
          <div className="grid g4">
            <Kpi label="Hit rate" value={fmt.pct(m.hit_rate)} delta={`MRR ${fmt.num(m.mrr, 3)}`} />
            <Kpi label="Answer accuracy" value={fmt.pct(m.answer_accuracy)} delta={m.answer_f1 !== undefined ? `F1 ${fmt.num(m.answer_f1, 3)}` : "needs a RAG route"} />
            <Kpi label="Faithfulness" value={fmt.pct(m.faithfulness)} delta={m.judge_faithfulness !== undefined ? `judge ${fmt.pct(m.judge_faithfulness)}` : `citations ${fmt.pct(m.citation_rate)}`} />
            <Kpi label="Says “don't know”" value={fmt.pct(m.unanswerable_accuracy)} delta={`p50 ${fmt.ms(m.latency_p50_ms)} · $${fmt.num(m.cost_usd, 4)}`} />
          </div>
          {ev.gate_results?.length > 0 && <div className="row wrap">{ev.gate_results.map((g: any, i: number) => <Badge key={i} tone={g.passed ? "green" : "red"} pulse={false}>{g.message}</Badge>)}</div>}
          {ev.error && <div className="small" style={{ color: "var(--red)" }}>{ev.error}</div>}
          <Card pad={false} title="Questions">
            <div className="table-wrap"><table className="table"><thead><tr><th>Question</th><th>Retrieved</th><th>Answer</th><th>Result</th></tr></thead>
              <tbody>{(ev.results || []).map((r: any, i: number) => (
                <tr key={i}><td className="small" style={{ maxWidth: 260 }}>{r.question}</td>
                  <td className="tiny">{(r.retrieved || []).slice(0, 3).map((x: any) => x.doc_name).join(", ")}{r.hit !== undefined && <div>{r.hit ? "✓ expected source" : "✕ expected source missing"}</div>}</td>
                  <td className="small" style={{ maxWidth: 320 }}>{r.answer || "—"}{r.error && <div className="tiny" style={{ color: "var(--red)" }}>{r.error}</div>}</td>
                  <td className="tiny">{r.correct !== undefined ? (r.correct ? "✓ correct" : "✕ wrong") : ""}{r.faithfulness !== undefined && <div>faithful {fmt.pct(r.faithfulness)}</div>}{r.judge_relevance !== undefined && <div>judge rel. {fmt.pct(r.judge_relevance)}</div>}</td></tr>))}</tbody></table></div>
          </Card></> : <Card><Empty title="No evaluation selected" icon={<CheckCircle2 />}>Run one on the right, or pick a previous run.</Empty></Card>}
      </div>
      <div className="stack">
        <Card title="New evaluation">
          <div className="stack">
            <div className="row"><button className={`btn sm ${f.source === "generate" ? "primary" : ""}`} onClick={() => setF({ ...f, source: "generate" })}>Generate questions</button>
              <button className={`btn sm ${f.source === "manual" ? "primary" : ""}`} onClick={() => setF({ ...f, source: "manual" })}>My questions</button></div>
            {f.source === "generate" ? <div className="grid g2">
              <Field label="How many"><input className="input" type="number" value={f.n} onChange={(e) => setF({ ...f, n: e.target.value })} /></Field>
              <Field label="Writer LLM" hint="optional; Q&A pairs"><select value={f.gen_route} onChange={(e) => setF({ ...f, gen_route: e.target.value })}><option value="">none (retrieval only)</option>{llms.map((c) => <option key={c.id}>{c.name}</option>)}</select></Field>
            </div> : <Field label="Questions (JSON)" hint="expected_sources = document names"><textarea rows={8} className="mono" value={f.questions} onChange={(e) => setF({ ...f, questions: e.target.value })} /></Field>}
            <Field label="Answer with RAG route" hint="optional"><select value={f.rag_route} onChange={(e) => setF({ ...f, rag_route: e.target.value })}><option value="">— retrieval only —</option>{rag.map((c) => <option key={c.id}>{c.name}</option>)}</select></Field>
            <Field label="Judge LLM" hint="optional grading"><select value={f.judge_route} onChange={(e) => setF({ ...f, judge_route: e.target.value })}><option value="">none</option>{llms.map((c) => <option key={c.id}>{c.name}</option>)}</select></Field>
            <div className="grid g2">
              <Field label="Gate: min hit rate"><input className="input" type="number" step="0.05" value={f.min_hit} onChange={(e) => setF({ ...f, min_hit: e.target.value })} /></Field>
              <Field label="Gate: min accuracy"><input className="input" type="number" step="0.05" value={f.min_acc} placeholder="—" onChange={(e) => setF({ ...f, min_acc: e.target.value })} /></Field>
            </div>
            <Button kind="primary" onClick={run} disabled={!kb.active}>Run evaluation</Button>
          </div>
        </Card>
        <Card pad={false} title="History">
          <table className="table"><tbody>{(evals || []).map((e) => (
            <tr key={e.id} className="click" onClick={() => setSel(e.id)}><td className="tiny">{fmt.ago(e.created_at)}</td><td><Badge>{e.status}</Badge></td>
              <td className="tiny">{e.question_count} q · hit {fmt.pct(e.metrics?.hit_rate)}{e.metrics?.answer_accuracy !== undefined ? ` · acc ${fmt.pct(e.metrics.answer_accuracy)}` : ""}</td></tr>))}</tbody></table>
        </Card>
      </div>
    </div>
  );
}

function Assistant({ kb, onChange }: { kb: any; onChange: () => void }) {
  const { toast } = useApp();
  const [conns, , reloadConns] = useFetch<any[]>("llm/connections");
  const [models] = useFetch<any>("/llm/v1/models");
  const routes = (conns || []).filter((c) => c.provider === "rag" && c.model === kb.id);
  const [route, setRoute] = useState("");
  const [f, setF] = useState<any>({ name: `${kb.name}-assistant`.replace(/[^A-Za-z0-9._:-]/g, "-"), llm: "", top_k: 5, mode: "hybrid", min_score: "", redact_pii: true, prompt: "" });
  const [msgs, setMsgs] = useState<any[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (!route && routes.length) setRoute(routes[0].name); }, [routes.length]);
  const llmOptions = (models?.data || []).filter((m: any) => !routes.find((r) => r.name === m.id) && m.owned_by !== "rag");
  const connect = async () => {
    try {
      await api.post(`knowledge-bases/${kb.id}/connect`, { name: f.name, llm: f.llm, top_k: Number(f.top_k), mode: f.mode,
        min_score: f.min_score === "" ? null : Number(f.min_score), prompt: f.prompt || null, guardrails: { redact_pii: f.redact_pii } });
      toast(`Route ${f.name} created`); setRoute(f.name); reloadConns(); onChange();
    } catch (e: any) { toast(e.message, "err"); }
  };
  const send = async () => {
    if (!input.trim() || !route) return;
    const history = [...msgs.filter((m) => m.role !== "error"), { role: "user", content: input }];
    setMsgs(history); setInput(""); setBusy(true);
    try {
      const r = await api.post("/llm/v1/chat/completions", { model: route, messages: history.map(({ role, content }) => ({ role, content })) });
      setMsgs([...history, { role: "assistant", content: r.choices[0].message.content, meta: r.orrery }]);
    } catch (e: any) { setMsgs([...history, { role: "error", content: e.message }]); } finally { setBusy(false); }
  };
  return (
    <div className="grid g-main">
      <Card title="Ask your documents" sub={route ? <>through route <span className="mono">{route}</span> — the same call your applications make</> : "connect an LLM first"}
        actions={<>{routes.length > 1 && <select value={route} onChange={(e) => setRoute(e.target.value)}>{routes.map((r) => <option key={r.id}>{r.name}</option>)}</select>}
          <Button size="sm" kind="ghost" onClick={() => setMsgs([])}>Clear</Button></>}>
        <div className="chat">
          {msgs.length === 0 && <div className="muted small">Answers cite numbered sources. When nothing relevant is retrieved, the assistant is told to say it doesn't know.</div>}
          {msgs.map((m, i) => (
            <div key={i} className={`msg ${m.role === "error" ? "assistant" : m.role}`} style={m.role === "error" ? { color: "var(--red)" } : undefined}>
              {m.content}
              {m.meta?.citations?.length > 0 && <div className="citations">{m.meta.citations.map((c: any) => (
                <div key={c.n} className={`cite ${c.cited ? "on" : ""}`} title={c.snippet}><b>[{c.n}]</b> {c.doc_name}{c.section ? ` › ${c.section}` : ""}{c.page ? ` p.${c.page}` : ""} <span className="muted">{fmt.num(c.score, 3)}</span></div>))}</div>}
              {m.meta && <div className="meta">{m.meta.retrieval?.llm} · v{m.meta.retrieval?.version} · retrieval {fmt.ms(m.meta.retrieval?.latency_ms)} · total {fmt.ms(m.meta.latency_ms)}{m.meta.cost_usd ? ` · $${m.meta.cost_usd.toFixed(5)}` : ""}{m.meta.retrieval?.context_redactions ? ` · ${m.meta.retrieval.context_redactions} redacted` : ""}</div>}
            </div>))}
          {busy && <div className="msg assistant muted">…</div>}
        </div>
        <div className="row mt">
          <textarea rows={2} style={{ flex: 1 }} value={input} disabled={!route} placeholder="Ask a question… (Enter to send)" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
          <Button kind="primary" icon={<Send />} disabled={busy || !route || !input.trim()} onClick={send}>Ask</Button>
        </div>
      </Card>
      <div className="stack">
        <Card title="Connect an LLM" sub="creates a RAG route in the LLM gateway">
          <div className="stack">
            <Field label="Route name" hint="what apps send as `model`"><input className="input mono" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
            <Field label="Answering LLM"><select value={f.llm} onChange={(e) => setF({ ...f, llm: e.target.value })}><option value="">—</option>{llmOptions.map((m: any) => <option key={m.id} value={m.id}>{m.id} · {m.owned_by}</option>)}</select></Field>
            {!llmOptions.length && <div className="tiny muted">No LLMs yet — connect OpenAI, Azure, Claude or Ollama in <Link to="/llm">LLM Studio</Link>, or deploy a fine-tuned model.</div>}
            <div className="grid g3">
              <Field label="Top k"><input className="input" type="number" value={f.top_k} onChange={(e) => setF({ ...f, top_k: e.target.value })} /></Field>
              <Field label="Mode"><select value={f.mode} onChange={(e) => setF({ ...f, mode: e.target.value })}><option>hybrid</option><option>vector</option><option>keyword</option></select></Field>
              <Field label="Min score" hint="cosine"><input className="input" type="number" step="0.05" value={f.min_score} placeholder="—" onChange={(e) => setF({ ...f, min_score: e.target.value })} /></Field>
            </div>
            <Field label="System prompt" hint="optional; sources are appended"><textarea rows={3} value={f.prompt} onChange={(e) => setF({ ...f, prompt: e.target.value })} /></Field>
            <label className="check"><input type="checkbox" checked={f.redact_pii} onChange={(e) => setF({ ...f, redact_pii: e.target.checked })} /> Redact personal data in questions and retrieved passages</label>
            <Button kind="primary" disabled={!f.name || !f.llm || !kb.active} onClick={connect}>Create route</Button>
          </div>
        </Card>
        {route && <Card title="Use it from code"><CodeBlock code={`from openai import OpenAI\n\nclient = OpenAI(base_url="${window.location.origin}/llm/v1", api_key="<ORRERY_API_KEY>")\nr = client.chat.completions.create(\n    model="${route}",\n    messages=[{"role": "user", "content": "How long do refunds take?"}],\n)\nprint(r.choices[0].message.content)\n# citations: r.model_extra["orrery"]["citations"]`} /></Card>}
      </div>
    </div>
  );
}
