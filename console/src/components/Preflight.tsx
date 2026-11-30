// Deployment readiness checklist: runs a preflight (control-plane + agent dry run) and renders the verdict.
import { AlertTriangle, CheckCircle2, CircleDashed, ClipboardCheck, PackageCheck, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../hooks";
import { Badge, Button, Modal, Field } from "./ui";

const ICON: Record<string, any> = { pass: <CheckCircle2 color="var(--green)" />, warn: <AlertTriangle color="var(--amber)" />, fail: <XCircle color="var(--red)" />, skip: <CircleDashed /> };
const VERDICT_TONE: Record<string, string> = { ready: "green", ready_with_warnings: "amber", blocked: "red", running: "blue" };
const CATEGORY: Record<string, string> = { control_plane: "Platform", environment: "Environment", model: "Model", runtime: "Dry run", network: "Network & access" };

export type PreflightRequest = { project_id: string; model_version_id: string; environment_id?: string | null; adapter?: string; replicas?: number;
  resources?: any; serving?: any; deployment_name?: string; auth_required?: boolean; dry_run?: boolean };

export function usePreflight() {
  const [report, setReport] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  useEffect(() => {
    if (!jobId) return;
    let alive = true;
    const t = setInterval(async () => {
      try {
        const r = await api.get(`preflight/${jobId}`);
        if (!alive) return;
        setReport(r);
        if (r.complete) { setBusy(false); clearInterval(t); }
      } catch { /* keep polling */ }
    }, 1200);
    return () => { alive = false; clearInterval(t); };
  }, [jobId]);
  const run = async (req: PreflightRequest) => {
    setBusy(true); setReport(null);
    try { const r = await api.post("preflight", req); setReport(r); setJobId(r.id); if (r.complete) setBusy(false); }
    catch (e: any) { setBusy(false); setReport({ verdict: "blocked", checks: [{ id: "request", status: "fail", category: "control_plane", title: "preflight request", detail: e.message }] }); }
  };
  return { report, busy, run, reset: () => { setReport(null); setJobId(null); } };
}

export function PreflightReport({ report, busy }: { report: any; busy?: boolean }) {
  if (!report) return null;
  const groups: Record<string, any[]> = {};
  for (const c of report.checks || []) (groups[c.category] ||= []).push(c);
  const verdict = busy && !report.complete ? "running" : report.verdict;
  return (
    <div className="stack">
      <div className="row"><ClipboardCheck size={16} /><b>Readiness</b><Badge tone={VERDICT_TONE[verdict]}>{verdict}</Badge>
        {report.summary && <span className="tiny muted">{report.summary.pass} passed · {report.summary.warn} warnings · {report.summary.fail} blocking</span>}
        {report.agent && <span className="tiny muted">· agent {report.agent}</span>}</div>
      {Object.entries(groups).map(([cat, items]) => (
        <div key={cat}>
          <div className="tiny muted mb">{CATEGORY[cat] || cat}</div>
          <div className="checklist">{items.map((c) => (
            <div key={c.id} className={`item ${c.status}`}>{ICON[c.status] || ICON.skip}
              <div><b className="small">{c.title}</b> <span className="small muted">— {c.detail}</span>
                {c.remediation && c.status !== "pass" && <div className="tiny" style={{ color: "var(--brass)" }}>→ {c.remediation}</div>}
                {c.id === "libraries" && c.data?.libraries?.some((l: any) => l.status !== "match") && (
                  <div className="tiny mono muted">{c.data.libraries.filter((l: any) => l.status !== "match").map((l: any) => `${l.library} ${l.installed || "missing"} → ${l.required} (${l.status})`).join(" · ")}</div>)}
              </div></div>))}</div>
        </div>))}
      {busy && !report.complete && <div className="tiny muted">The agent is downloading the model, checking libraries and starting a throw-away server…</div>}
    </div>
  );
}

/** Readiness check + environment preparation for a chosen model version on one environment. */
export function ReadinessModal({ env, onClose }: { env: any; onClose: () => void }) {
  const { project, toast } = useApp();
  const [models, setModels] = useState<any[]>([]);
  const [versions, setVersions] = useState<any[]>([]);
  const [f, setF] = useState<any>({ model: "", mv: "", adapter: (env.capabilities?.adapters || ["process"])[0], replicas: 1, isolated: false, memory_mb: "" });
  const pf = usePreflight();
  const [prep, setPrep] = useState<any>(null);
  useEffect(() => { if (project) api.get(`models?project_id=${project.id}`).then(setModels).catch(() => {}); }, [project]);
  useEffect(() => { if (f.model) api.get(`models/${f.model}/versions`).then((v) => { setVersions(v); setF((x: any) => ({ ...x, mv: v[0]?.id || "" })); }); }, [f.model]);
  useEffect(() => {
    if (!prep?.job_id || ["succeeded", "failed"].includes(prep.status)) return;
    const t = setInterval(async () => { const j = await api.get(`jobs/${prep.job_id}`); setPrep({ ...prep, status: j.status, result: j.result, error: j.error }); }, 1500);
    return () => clearInterval(t);
  }, [prep]);
  const req = (): PreflightRequest => ({ project_id: project.id, model_version_id: f.mv, environment_id: env.id, adapter: f.adapter, replicas: Number(f.replicas),
    resources: f.memory_mb ? { memory_mb: Number(f.memory_mb) } : {}, serving: f.isolated ? { environment: "isolated" } : {} });
  const prepare = async () => {
    try { const r = await api.post(`environments/${env.id}/prepare`, { project_id: project.id, model_version_id: f.mv }); setPrep({ ...r, status: "queued" }); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal wide title={`Readiness · ${env.name}`} onClose={onClose}
      footer={<><Button icon={<PackageCheck />} disabled={!f.mv || ["queued", "running"].includes(prep?.status)} onClick={prepare}>Prepare isolated environment</Button>
        <Button kind="primary" icon={<ClipboardCheck />} disabled={!f.mv || pf.busy} onClick={() => pf.run(req())}>{pf.busy ? "Checking…" : "Run readiness check"}</Button></>}>
      <div className="small muted">Checks that this environment can serve the model before you deploy: tooling, artifact integrity, disk, library versions vs. training, GPU, and a dry run that loads the model, smoke-tests it and measures memory.</div>
      <div className="grid g3">
        <Field label="Model"><select value={f.model} onChange={(e) => setF({ ...f, model: e.target.value })}><option value="">—</option>{models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
        <Field label="Version"><select value={f.mv} onChange={(e) => setF({ ...f, mv: e.target.value })}>{versions.map((v) => <option key={v.id} value={v.id}>v{v.version} · {v.stage} · {v.framework}</option>)}</select></Field>
        <Field label="Adapter"><select value={f.adapter} onChange={(e) => setF({ ...f, adapter: e.target.value })}>{(env.capabilities?.adapters || ["process"]).map((a: string) => <option key={a}>{a}</option>)}</select></Field>
        <Field label="Replicas"><input className="input" type="number" min={1} value={f.replicas} onChange={(e) => setF({ ...f, replicas: e.target.value })} /></Field>
        <Field label="Memory limit (MB)" hint="optional"><input className="input" type="number" value={f.memory_mb} onChange={(e) => setF({ ...f, memory_mb: e.target.value })} /></Field>
        <label className="check"><input type="checkbox" checked={f.isolated} onChange={(e) => setF({ ...f, isolated: e.target.checked })} /> Isolated environment (pin training library versions)</label>
      </div>
      {prep && <div className="card card-pad small">
        <b>Environment preparation</b> <Badge>{prep.status}</Badge>
        {prep.status === "succeeded" && <div className="tiny mt">{prep.result?.reused ? "already prepared" : `ready in ${prep.result?.duration_s}s`} · {prep.result?.installed?.length ? `installed ${prep.result.installed.join(", ")}` : "no extra packages needed"} · <span className="mono">{prep.result?.path}</span></div>}
        {prep.error && <div className="tiny mt" style={{ color: "var(--red)" }}>{prep.error}</div>}
      </div>}
      <PreflightReport report={pf.report} busy={pf.busy} />
    </Modal>
  );
}
