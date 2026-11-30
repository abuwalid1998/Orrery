import {
  Boxes, CheckCircle2, Circle, Compass, Cpu, Database, FolderKanban, KeyRound, Loader2, PartyPopper, Play, Rocket,
  RotateCcw, ShieldCheck, Terminal,
} from "lucide-react";
import { ReactNode, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import ImportData, { Examples } from "../components/ImportData";
import { Badge, Button, Card, CodeBlock, Field, KV, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

type Guide = {
  datasetId?: string; task?: string; template?: string; gate?: any; reviewed?: boolean;
  runId?: string; mvId?: string; evalId?: string; depId?: string; depName?: string; called?: boolean;
};
const KEY = (pid: string) => `orrery.guide.${pid}`;
const load = (pid?: string): Guide => { try { return pid ? JSON.parse(localStorage.getItem(KEY(pid)) || "{}") : {}; } catch { return {}; } };

const DEFAULT_GATE = (task?: string) => task === "regression" ? { metric: "r2", op: ">=", threshold: 0.3 } : { metric: "accuracy", op: ">=", threshold: 0.7 };
const TEMPLATES: Record<string, string[]> = {
  classification: ["gradient_boosting", "random_forest", "logistic_regression", "extra_trees", "mlp", "knn"],
  regression: ["gradient_boosting", "random_forest", "ridge", "linear_regression", "extra_trees", "mlp", "knn"],
};

function Step({ n, title, icon, done, active, summary, why, children, keepOpen }:
  { n: number; title: string; icon: ReactNode; done: boolean; active: boolean; summary?: ReactNode; why: ReactNode; children?: ReactNode; keepOpen?: boolean }) {
  const [open, setOpen] = useState(false);
  const show = active || keepOpen || (done && open);
  return (
    <section className="card" style={{ borderColor: active ? "var(--brass)" : undefined, opacity: !done && !active ? 0.55 : 1, transition: "opacity .2s" }}>
      <div className="card-head" style={{ cursor: done && !active ? "pointer" : undefined }} onClick={() => done && !active && setOpen(!open)}
        title={done && !active ? (open ? "Collapse" : "Show details") : undefined}>
        <div className="row">
          <span style={{ width: 30, height: 30, borderRadius: 99, display: "grid", placeItems: "center", flex: "none",
            background: done ? "color-mix(in srgb, var(--green) 18%, transparent)" : active ? "color-mix(in srgb, var(--brass) 20%, transparent)" : "var(--surface-3)",
            color: done ? "var(--green)" : active ? "var(--brass)" : "var(--muted)", fontWeight: 700 }}>{done ? <CheckCircle2 size={18} /> : n}</span>
          <span className="row" style={{ gap: 8 }}>{icon}<h2>{title}</h2></span>
        </div>
        <div className="small muted">{done ? summary : active ? "in progress" : "waiting"}</div>
      </div>
      {show && <div className="card-pad stack">
        <div className="small" style={{ background: "var(--surface-2)", borderLeft: "3px solid var(--brass)", padding: "10px 12px", borderRadius: 8, color: "var(--text-2)" }}>
          <b style={{ color: "var(--brass)" }}>What's happening · </b>{why}</div>
        {children}
      </div>}
    </section>
  );
}

export default function GettingStarted() {
  const { project, projects, reloadProjects, setProjectId, toast } = useApp();
  const nav = useNavigate();
  const pid = project?.id;
  const [g, setG] = useState<Guide>(() => load(pid));
  useEffect(() => setG(load(pid)), [pid]);
  const update = (patch: Partial<Guide>) => setG((prev) => { const next = { ...prev, ...patch }; if (pid) localStorage.setItem(KEY(pid), JSON.stringify(next)); return next; });
  const reset = () => { if (pid) localStorage.removeItem(KEY(pid)); setG({}); };

  const [ds, , reloadDs] = useFetch<any>(g.datasetId ? `datasets/${g.datasetId}` : null);
  const [run] = useFetch<any>(g.runId ? `training-runs/${g.runId}` : null, g.runId && !g.mvId ? 2000 : undefined);
  const [ev] = useFetch<any>(g.evalId ? `evaluations/${g.evalId}` : null, g.evalId ? 2000 : undefined);
  const [dep] = useFetch<any>(g.depId ? `deployments/${g.depId}` : null, g.depId ? 2500 : undefined);
  const [preview] = useFetch<any>(g.datasetId ? `datasets/${g.datasetId}/preview?rows=3` : null);

  useEffect(() => { if (run?.status === "succeeded" && run.model_version_id && !g.mvId) update({ mvId: run.model_version_id }); }, [run]);

  const steps = useMemo(() => {
    const done = [
      !!project,
      !!g.datasetId,
      !!g.reviewed,
      !!g.mvId,
      ev?.status === "passed",
      dep?.status === "running",
      !!g.called,
    ];
    return { done, active: done.findIndex((d) => !d) };
  }, [project, g, ev, dep]);
  const pct = steps.done.filter(Boolean).length / steps.done.length;

  return (
    <>
      <PageHead title="Build & deploy your first model" crumbs={<>Getting started</>}
        sub="Seven guided steps, from raw data to a live, monitored API you can call from any application. Each step runs on the real platform, so everything you create here shows up in the rest of the console."
        actions={<>
          <Button icon={<Compass />} onClick={() => window.dispatchEvent(new Event("orrery:tour"))}>Take the system tour</Button>
          <Button icon={<RotateCcw />} kind="ghost" onClick={reset}>Restart guide</Button>
        </>} />
      <div className="card card-pad mb row" style={{ gap: 16 }}>
        <div style={{ flex: 1 }}><div className="meter" style={{ height: 8 }}><div style={{ width: `${pct * 100}%` }} /></div></div>
        <b style={{ fontFamily: "var(--font-display)" }}>{Math.round(pct * 100)}%</b>
        <span className="small muted">{steps.active === -1 ? "complete" : `step ${steps.active + 1} of 7`}</span>
      </div>
      <div className="stack" style={{ gap: 14 }}>

        <Step n={1} title="Choose a project" icon={<FolderKanban size={17} color="var(--brass)" />} done={steps.done[0]} active={steps.active === 0}
          summary={project?.name} why="Projects group everything about one ML use case — data, experiments, models, deployments, alerts and audit history.">
          <ProjectStep onCreate={async (name) => { const p = await api.post("projects", { name, description: "Created by the getting-started guide" }); await reloadProjects(); setProjectId(p.id); }} hasProjects={projects.length > 0} />
        </Step>

        <Step n={2} title="Bring in data" icon={<Database size={17} color="var(--brass)" />} done={steps.done[1]} active={steps.active === 1}
          summary={ds ? <>{ds.name} v{ds.version} · {fmt.num(ds.row_count, 0)} rows</> : null}
          why={<>Orrery stores every dataset as an <b>immutable, content-addressed snapshot</b> (a SHA-256 digest), so every model can be traced back to the exact bytes it learned from. Start with a built-in example — or import from Hugging Face or Kaggle.</>}>
          <DataStep onDone={(d, extra) => update({ datasetId: d.id, task: extra?.task_type, template: extra?.recommended_template, gate: extra?.suggested_gate })} />
        </Step>

        <Step n={3} title="Inspect & validate" icon={<ShieldCheck size={17} color="var(--brass)" />} done={steps.done[2]} active={steps.active === 2}
          summary={ds ? <><Badge>{ds.validation_status}</Badge> · target <span className="chip">{ds.target_column}</span></> : null}
          why={<>Validation is a <b>mandatory gate</b>: rules check row counts, missing values, duplicates, outliers, PII, class balance and target leakage. A <b>FAIL</b> blocks training; warnings can proceed with an audited reason.</>}>
          {ds && <ReviewStep ds={ds} task={g.task} onTarget={async (t) => { await api.patch(`datasets/${ds.id}`, { target_column: t }); await api.post(`datasets/${ds.id}/validate`); reloadDs(); }}
            onConfirm={(task) => update({ reviewed: true, task, template: g.template || "gradient_boosting", gate: g.gate || DEFAULT_GATE(task) })} />}
        </Step>

        <Step n={4} title="Train a model" icon={<Cpu size={17} color="var(--brass)" />} done={steps.done[3]} active={steps.active === 3}
          summary={run ? <>{run.template} · {Object.entries(run.metrics || {}).filter(([k]) => /test_(accuracy|f1|roc_auc|r2|rmse)$/.test(k)).slice(0, 2).map(([k, v]) => `${k.replace("test_", "")} ${fmt.num(v, 3)}`).join(" · ")}</> : null}
          why={<>Training runs on an <b>agent</b> in an isolated worker process — never inside the control plane. Orrery records the data digest, code, parameters, seed and library versions so the run is reproducible, and registers the result as an <b>immutable model version</b>.</>}>
          {ds && <TrainStep g={g} ds={ds} run={run} onStart={(runId) => update({ runId, mvId: undefined, evalId: undefined })} onTemplate={(template) => update({ template })} />}
        </Step>

        <Step n={5} title="Pass a quality gate" icon={<Boxes size={17} color="var(--brass)" />} done={steps.done[4]} active={steps.active === 4}
          summary={ev ? ev.gate_results?.map((x: any) => x.message).join(" · ") : null}
          why={<>A <b>quality gate</b> is a rule the model must pass before it may be deployed (e.g. accuracy ≥ 0.9). Passing promotes the version from <span className="chip">candidate</span> to <span className="chip">validated</span>. Tip: for an honest estimate, evaluate on data the model has not seen (a pipeline's <span className="chip">train_test_split</span> step makes one).</>}>
          {g.mvId && ds && <GateStep g={g} ds={ds} ev={ev} onStart={(evalId) => update({ evalId })} onGate={(gate) => update({ gate })} />}
        </Step>

        <Step n={6} title="Deploy it" icon={<Rocket size={17} color="var(--brass)" />} done={steps.done[5]} active={steps.active === 5}
          summary={dep ? <><Link to={`/deployments/${dep.id}`}>{dep.name}</Link> · {dep.status}</> : null}
          why={<>The agent starts a model server beside any previous version, waits for its health check and a <b>smoke-test prediction</b>, and only then switches traffic. If anything fails, the old version keeps serving. Every deployment gets an API, a contract, an OpenAPI spec and a live dashboard.</>}>
          {g.mvId && <DeployStep g={g} ds={ds} dep={dep} onStart={(depId, depName) => update({ depId, depName })} />}
        </Step>

        <Step n={7} title="Call your model" icon={<Terminal size={17} color="var(--brass)" />} done={steps.done[6]} active={steps.active === 6}
          keepOpen={dep?.status === "running"}
          summary="first prediction served"
          why={<>Applications call the model over HTTPS with an <b>API key</b>. Requests are validated against the model's contract (wrong types get a clear 422), and every call feeds latency, error and drift monitoring.</>}>
          {dep?.status === "running" && <CallStep dep={dep} ds={ds} preview={preview} onCalled={() => update({ called: true })} />}
        </Step>

        {steps.active === -1 && (
          <Card>
            <div className="row" style={{ gap: 14 }}><PartyPopper size={34} color="var(--brass)" />
              <div><h2>Your model is in orbit 🎉</h2><div className="muted small">From data to a validated, deployed, monitored model, with every step audited.</div></div></div>
            <div className="grid g4 mt">
              {[["Watch it live", `/deployments/${g.depId}`, "latency, errors, drift"], ["Read its model card", "/models", "auto-generated documentation"],
                ["Automate retraining", "/automation", "gated, canary-guarded"], ["Shadow-test a challenger", "/testing", "zero user impact"]].map(([t, to, d]) => (
                <Link key={t} to={to} className="card card-pad" style={{ display: "block" }}><b>{t} →</b><div className="tiny muted">{d}</div></Link>))}
            </div>
          </Card>)}
      </div>
    </>
  );
}

function ProjectStep({ onCreate, hasProjects }: { onCreate: (name: string) => Promise<void>; hasProjects: boolean }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const [name, setName] = useState("my-first-model");
  return (
    <div className="row wrap">
      <input className="input" style={{ maxWidth: 280 }} value={name} onChange={(e) => setName(e.target.value)} />
      <Button kind="primary" onClick={() => onCreate(name).catch((e) => toast(e.message, "err"))}>Create project</Button>
      {hasProjects && <span className="small muted">…or pick an existing one in the project switcher at the top.</span>}
    </div>
  );
}

function DataStep({ onDone }: { onDone: (d: any, extra?: any) => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const [open, setOpen] = useState<string | null>(null);
  return (
    <>
      <Examples compact onDone={onDone} />
      <div className="row wrap small"><span className="muted">Have your own data?</span>
        <Button size="sm" onClick={() => setOpen("Hugging Face")}>Import from Hugging Face</Button>
        <Button size="sm" onClick={() => setOpen("Kaggle")}>Import from Kaggle</Button>
        <Button size="sm" onClick={() => nav("/data")}>Upload a file</Button></div>
      {open && <ImportData initialTab={open} onClose={() => setOpen(null)} onDone={(d) => { setOpen(null); onDone(d); }} />}
    </>
  );
}

function ReviewStep({ ds, task, onTarget, onConfirm }: { ds: any; task?: string; onTarget: (t: string) => Promise<void>; onConfirm: (task: string) => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const cols = Object.entries(ds.profile?.columns || {}) as [string, any][];
  const tcol = ds.profile?.columns?.[ds.target_column];
  const inferred = task || (tcol && (tcol.type === "string" || tcol.type === "boolean" || (tcol.unique ?? 99) <= 20) ? "classification" : "regression");
  const [t, setT] = useState(inferred);
  const findings = (ds.latest_validation?.report?.results || []).filter((r: any) => !r.passed);
  return (
    <>
      <div className="grid g4">
        <div><div className="tiny muted">ROWS × COLUMNS</div><b>{fmt.num(ds.row_count, 0)} × {cols.length}</b></div>
        <div><div className="tiny muted">VALIDATION</div><Badge>{ds.validation_status}</Badge></div>
        <div><div className="tiny muted">DIGEST</div><span className="mono tiny">{fmt.digest(ds.digest)}</span></div>
        <div><div className="tiny muted">DUPLICATES</div><b>{fmt.num(ds.profile?.duplicate_rows, 0)}</b></div>
      </div>
      {findings.length > 0 && <div className="small">{findings.slice(0, 4).map((f: any, i: number) => (
        <div key={i}><Badge tone={f.severity === "error" ? "red" : "amber"}>{f.severity}</Badge> {f.message} <span className="tiny" style={{ color: "var(--brass)" }}>→ {f.remediation}</span></div>))}</div>}
      <div className="grid g2">
        <Field label="What should the model predict?" hint="target column"><select value={ds.target_column || ""} onChange={(e) => onTarget(e.target.value).catch((er) => toast(er.message, "err"))}>
          <option value="" disabled>choose…</option>{cols.map(([c]) => <option key={c}>{c}</option>)}</select></Field>
        <Field label="Kind of problem"><select value={t} onChange={(e) => setT(e.target.value)}><option value="classification">classification (categories)</option><option value="regression">regression (numbers)</option></select></Field>
      </div>
      <div className="row"><Button kind="primary" disabled={!ds.target_column || ds.validation_status === "FAIL"} onClick={() => onConfirm(t)}>Looks good — continue</Button>
        <Link className="btn ghost sm" to={`/data/${ds.id}`}>Open full profile</Link>
        {ds.validation_status === "FAIL" && <span className="small" style={{ color: "var(--red)" }}>This dataset failed validation — fix the data or choose another.</span>}</div>
    </>
  );
}

function TrainStep({ g, ds, run, onStart, onTemplate }: { g: Guide; ds: any; run: any; onStart: (id: string) => void; onTemplate: (t: string) => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    try {
      const r = await api.post("training-runs", { project_id: pid, dataset_id: ds.id, template: g.template, task_type: g.task, target: ds.target_column,
        experiment: "getting-started", name: `${g.template} (guide)`, register_as: `${ds.name}-model`,
        allow_warnings: ds.validation_status === "PASS_WITH_WARNINGS", override_reason: "accepted in the getting-started guide" });
      onStart(r.id);
    } catch (e: any) { toast(e.message, "err"); } finally { setBusy(false); }
  };
  return (
    <>
      <div className="row wrap">
        <Field label="Algorithm"><select style={{ minWidth: 260 }} value={g.template} onChange={(e) => onTemplate(e.target.value)}>
          {(TEMPLATES[g.task || "classification"] || []).map((t) => <option key={t} value={t}>{t}{t === "gradient_boosting" ? " (recommended)" : ""}</option>)}</select></Field>
        <div style={{ alignSelf: "flex-end" }}><Button kind="primary" icon={<Play />} onClick={start} disabled={busy || (run && ["queued", "running"].includes(run.status))}>{run ? "Train again" : "Start training"}</Button></div>
      </div>
      {run && (
        <div className="card card-pad" style={{ background: "var(--surface-2)" }}>
          <div className="row">{["queued", "running"].includes(run.status) && <Loader2 size={16} className="spin-fast" />}<Badge>{run.status}</Badge>
            <span className="small muted">run <Link to={`/runs/${run.id}`} className="mono">{run.id}</Link> on {run.job?.agent_id ? "an agent" : "the queue"}</span></div>
          {run.status === "succeeded" && <div className="mt"><KV items={Object.entries(run.metrics).filter(([k]) => k.startsWith("test_")).slice(0, 6).map(([k, v]) => [k.replace("test_", "holdout "), <span className="mono">{fmt.num(v, 4)}</span>])} /></div>}
          {run.status === "failed" && <div className="small" style={{ color: "var(--red)" }}>{run.error} — open the run for logs.</div>}
        </div>)}
    </>
  );
}

function GateStep({ g, ds, ev, onStart, onGate }: { g: Guide; ds: any; ev: any; onStart: (id: string) => void; onGate: (gate: any) => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const gate = g.gate || DEFAULT_GATE(g.task);
  const metrics = g.task === "regression" ? ["r2", "rmse", "mae"] : ["accuracy", "f1", "roc_auc", "precision", "recall"];
  const start = async () => {
    try { const r = await api.post(`model-versions/${g.mvId}/evaluate`, { dataset_id: ds.id, gates: [gate], allow_warnings: true }); onStart(r.id); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <div className="row wrap">
        <Field label="Metric"><select value={gate.metric} onChange={(e) => onGate({ ...gate, metric: e.target.value })}>{metrics.map((m) => <option key={m}>{m}</option>)}</select></Field>
        <Field label="Rule"><select value={gate.op} onChange={(e) => onGate({ ...gate, op: e.target.value })}><option>{">="}</option><option>{"<="}</option></select></Field>
        <Field label="Threshold"><input className="input" style={{ width: 110 }} type="number" step="0.01" value={gate.threshold} onChange={(e) => onGate({ ...gate, threshold: Number(e.target.value) })} /></Field>
        <div style={{ alignSelf: "flex-end" }}><Button kind="primary" icon={<ShieldCheck />} onClick={start}>{ev ? "Evaluate again" : "Run evaluation"}</Button></div>
      </div>
      {ev && <div className="card card-pad" style={{ background: "var(--surface-2)" }}>
        <div className="row">{ev.status === "running" && <Loader2 size={16} className="spin-fast" />}<Badge>{ev.status}</Badge>
          {(ev.gate_results || []).map((x: any, i: number) => <span key={i} className="mono small">{x.message}</span>)}</div>
        {ev.status === "failed" && <div className="small mt">The model did not pass. Try another algorithm in step 4, or adjust the threshold if it was unrealistic, then evaluate again.</div>}
      </div>}
    </>
  );
}

function DeployStep({ g, ds, dep, onStart }: { g: Guide; ds: any; dep: any; onStart: (id: string, name: string) => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const [name, setName] = useState((ds?.name || "my-model").toLowerCase().replace(/[^a-z0-9-]+/g, "-").slice(0, 50));
  const start = async () => {
    try { const d = await api.post("deployments", { project_id: pid, name, model_version_id: g.mvId, replicas: 1, reason: "getting-started guide" }); onStart(d.id, d.name); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      {!dep && <div className="row wrap"><Field label="Endpoint name" hint="becomes part of the URL"><input className="input" style={{ width: 280 }} value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <div style={{ alignSelf: "flex-end" }}><Button kind="primary" icon={<Rocket />} onClick={start}>Deploy to localhost</Button></div></div>}
      {dep && <div className="card card-pad" style={{ background: "var(--surface-2)" }}>
        <div className="row">{dep.status !== "running" && dep.status !== "failed" && <Loader2 size={16} className="spin-fast" />}<Badge>{dep.status}</Badge>
          <span className="small muted">{dep.revisions?.[0]?.reason}</span></div>
        {dep.status === "failed" && <div className="small mt" style={{ color: "var(--red)" }}>{dep.revisions?.[0]?.error}</div>}
      </div>}
    </>
  );
}

function CallStep({ dep, ds, preview, onCalled }: { dep: any; ds: any; preview: any; onCalled: () => void }) {
  const { project, toast } = useApp();
  const pid = project?.id;
  const nav = useNavigate();
  const example = useMemo(() => { const r = { ...(preview?.rows?.[0] || {}) }; delete r[ds?.target_column]; return r; }, [preview, ds]);
  const [key, setKey] = useState<string | null>(null);
  const [resp, setResp] = useState<any>(null);
  const url = `${window.location.origin}/inference/v1/deployments/${dep.name}/predict`;
  const send = async () => {
    const r = await fetch(url, { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) },
      body: JSON.stringify({ inputs: example }) });
    const j = await r.json();
    setResp({ status: r.status, body: j });
    if (r.ok) onCalled();
  };
  return (
    <>
      <div className="row wrap">
        <Button icon={<KeyRound />} onClick={async () => { try { const k = await api.post("api-keys", { name: `${dep.name}-guide`, project_id: pid, scopes: ["inference"], expires_in_days: 90 }); setKey(k.key); } catch (e: any) { toast(e.message, "err"); } }} disabled={!!key}>
          {key ? "API key created" : "Create an API key"}</Button>
        <Button kind="primary" icon={<Play />} onClick={send}>Send a test prediction</Button>
        <span className="small muted">using the first row of your dataset</span>
      </div>
      {key && <div className="small" style={{ color: "var(--amber)" }}>Copy this key now — it is shown only once (expires in 90 days):</div>}
      {key && <CodeBlock code={key} />}
      <div className="grid g2">
        <div><div className="small muted">cURL</div><CodeBlock code={`curl -X POST '${url}' \\\n  -H 'Authorization: Bearer ${key || "$ORRERY_API_KEY"}' \\\n  -H 'Content-Type: application/json' \\\n  -d '${JSON.stringify({ inputs: example })}'`} /></div>
        <div><div className="small muted">Python</div><CodeBlock code={`from orrery.sdk import Client\n\nclient = Client("${window.location.origin}", api_key="${key ? key.slice(0, 10) + "…" : "ork_…"}")\nresult = client.predict("${dep.name}", ${JSON.stringify(example)})\nprint(result.outputs)`} /></div>
      </div>
      {resp && <div><div className="small muted">Response · HTTP {resp.status}</div><CodeBlock code={JSON.stringify(resp.body, null, 2)} /></div>}
    </>
  );
}

export { Circle };
