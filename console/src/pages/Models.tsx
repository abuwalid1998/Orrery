import { Boxes, CheckCircle2, Download, Rocket, ShieldCheck, Tag, XCircle } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { PreflightReport, usePreflight } from "../components/Preflight";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export function Models() {
  const { project } = useApp();
  const [models] = useFetch<any[]>(project ? `models?project_id=${project.id}` : null, 6000);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Model Registry" sub="Model families and their immutable, digest-pinned versions — with lineage, signatures, quality gates and lifecycle stages." />
      {!models?.length ? <Card><Empty title="No models registered" icon={<Boxes />}>Train with “register output as model”, or upload an Orrery model package.</Empty></Card> :
        <div className="grid g3">{models.map((m) => (
          <div key={m.id} className="card card-pad" style={{ cursor: "pointer" }} onClick={() => nav(`/models/${m.id}`)}>
            <div className="row"><Boxes size={18} color="var(--brass)" /><h2>{m.name}</h2><span className="spacer" /><span className="chip">{m.task_type}</span></div>
            <div className="small muted" style={{ margin: "8px 0 12px" }}>{m.versions} version(s) · latest v{m.latest?.version} ({m.latest?.framework})</div>
            <div className="row wrap">{Object.entries(m.stages || {}).map(([s, v]) => <Badge key={s}>{`${s} v${v}`}</Badge>)}</div>
            <div className="row wrap mt">{Object.keys(m.aliases || {}).map((a) => <span key={a} className="chip"><Tag size={10} /> {a}</span>)}</div>
          </div>))}</div>}
    </>
  );
}

export function ModelDetail() {
  const { id } = useParams();
  const { toast, project } = useApp();
  const [m] = useFetch<any>(`models/${id}`);
  const [versions, , reload] = useFetch<any[]>(`models/${id}/versions`, 4000);
  const [sel, setSel] = useState<string | null>(null);
  const v = (versions || []).find((x) => x.id === sel) || versions?.[0];
  const [detail] = useFetch<any>(v ? `model-versions/${v.id}` : null);
  const [tab, setTab] = useState("Overview");
  const [evalOpen, setEvalOpen] = useState(false);
  const [deployOpen, setDeployOpen] = useState(false);
  if (!m || !versions) return null;
  const stage = async (s: string) => {
    try { const r = await api.post(`model-versions/${v.id}/stage`, { stage: s, reason: "console" }); reload(); if (!r.approval_required) toast(`v${v.version} → ${s}`); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead crumbs={<><Link to="/models">Registry</Link> / {m.name}</>} title={m.name} sub={m.description || `${m.task_type} · ${versions.length} immutable versions`}
        actions={<>
          <select value={v?.id} onChange={(e) => setSel(e.target.value)} style={{ width: 180 }}>{versions.map((x) => <option key={x.id} value={x.id}>v{x.version} · {x.stage}</option>)}</select>
          <Button icon={<ShieldCheck />} onClick={() => setEvalOpen(true)}>Evaluate</Button>
          <Button kind="primary" icon={<Rocket />} onClick={() => setDeployOpen(true)}>Deploy v{v?.version}</Button>
        </>} />
      <Tabs tabs={["Overview", "Versions", "Evaluation", "Lineage", "Model card", "Contract", "Deployments"]} active={tab} onChange={setTab} />
      {tab === "Overview" && v && (
        <div className="grid g-main">
          <Card title={<>Version {v.version} <Badge>{v.stage}</Badge></>} sub={<span className="mono">{v.digest}</span>}
            actions={<a className="btn sm" href={`/api/v1/model-versions/${v.id}/download`}><Download />package</a>}>
            <div className="grid g4 mb">{Object.entries(v.metrics || {}).slice(0, 8).map(([k, val]) => (
              <div key={k}><div className="tiny muted">{k.replace("test_", "")}</div><div style={{ fontFamily: "var(--font-display)", fontSize: 20, fontWeight: 600 }}>{fmt.num(val, 4)}</div></div>))}</div>
            <KV items={[["Framework", v.framework], ["Format", v.format], ["Trusted artifact", v.trusted ? "yes (built on-platform)" : <Badge tone="amber">untrusted upload</Badge>],
              ["Training run", v.run_id ? <Link to={`/runs/${v.run_id}`} className="mono small">{v.run_id}</Link> : "external"],
              ["Aliases", (v.aliases || []).map((a: string) => <span key={a} className="chip">{a}</span>)], ["Registered", fmt.date(v.created_at)]]} />
          </Card>
          <Card title="Lifecycle" sub="transitions are audited; production requires passed gates">
            <div className="stack">{["validated", "staging", "production", "archived", "deprecated"].map((s) => (
              <Button key={s} kind={s === "production" ? "primary" : ""} onClick={() => stage(s)} disabled={v.stage === s}>Move to {s}</Button>))}
              <Button onClick={async () => { const a = prompt("Alias name (e.g. champion)"); if (!a) return; try { await api.post(`models/${id}/aliases`, { alias: a, model_version_id: v.id }); reload(); toast(`alias ${a} → v${v.version}`); } catch (e: any) { toast(e.message, "err"); } }} icon={<Tag />}>Set alias…</Button>
            </div>
          </Card>
        </div>)}
      {tab === "Versions" && (
        <Card pad={false}><table className="table"><thead><tr><th>Version</th><th>Stage</th><th>Digest</th><th>Framework</th><th>Key metrics</th><th>Gates</th><th>Registered</th></tr></thead>
          <tbody>{versions.map((x) => (
            <tr key={x.id} className="click" onClick={() => { setSel(x.id); setTab("Overview"); }}><td><span className="chip">v{x.version}</span> {(x.aliases || []).map((a: string) => <span key={a} className="chip">{a}</span>)}</td>
              <td><Badge>{x.stage}</Badge></td><td className="mono tiny">{fmt.digest(x.digest)}</td><td>{x.framework}</td>
              <td className="mono small">{Object.entries(x.metrics || {}).filter(([k]) => /(f1|roc_auc|r2|rmse)$/.test(k)).map(([k, val]) => `${k.replace("test_", "")} ${fmt.num(val, 3)}`).join(" · ")}</td>
              <td>{x.evaluations?.[0] ? <Badge>{x.evaluations[0].status}</Badge> : "—"}</td><td className="tiny muted">{fmt.ago(x.created_at)}</td></tr>))}</tbody></table></Card>)}
      {tab === "Evaluation" && v && (
        <div className="stack">{(v.evaluations || []).length === 0 ? <Card><Empty title="No evaluations yet">Run one with quality gates to promote this version.</Empty></Card> :
          v.evaluations.map((e: any) => (
            <Card key={e.id} title={<>Evaluation <Badge>{e.status}</Badge></>} sub={`${fmt.date(e.finished_at || e.created_at)} · averaging: ${e.metrics?.averaging ?? "n/a"}`}>
              <div className="grid g2">
                <div>{(e.gate_results || []).map((g: any, i: number) => (
                  <div key={i} className="row small" style={{ marginBottom: 6 }}>{g.passed ? <CheckCircle2 size={16} color="var(--green)" /> : <XCircle size={16} color="var(--red)" />}<span className="mono">{g.message}</span></div>))}
                  <KV items={Object.entries(e.metrics?.metrics || {}).map(([k, val]) => [<span title={e.metrics?.definitions?.[k]}>{k}</span>, <span className="mono">{fmt.num(val, 4)}</span>])} />
                </div>
                {e.metrics?.confusion_matrix && (
                  <div><div className="small muted">Confusion matrix (rows = truth)</div>
                    <table className="table"><thead><tr><th></th>{e.metrics.confusion_matrix.labels.map((l: string) => <th key={l}>{l}</th>)}</tr></thead>
                      <tbody>{e.metrics.confusion_matrix.matrix.map((row: number[], i: number) => (
                        <tr key={i}><th>{e.metrics.confusion_matrix.labels[i]}</th>{row.map((c, j) => {
                          const max = Math.max(...e.metrics.confusion_matrix.matrix.flat());
                          return <td key={j} className="mono" style={{ background: `color-mix(in srgb, ${i === j ? "var(--green)" : "var(--red)"} ${Math.round((c / max) * 40)}%, transparent)` }}>{c}</td>;
                        })}</tr>))}</tbody></table></div>)}
              </div>
            </Card>))}</div>)}
      {tab === "Lineage" && detail && (
        <Card title="Provenance" sub="which inputs produced this exact artifact">
          <div className="lineage">
            {detail.lineage_graph.source_datasets.map((s: string) => <div key={s} className="node"><div className="k">source dataset</div><Link to={`/data/${s}`} className="mono small">{fmt.short(s, 14)}</Link></div>)}
            {detail.lineage_graph.dataset && <><span className="arrow">→</span><div className="node"><div className="k">training data</div><Link to={`/data/${detail.lineage_graph.dataset.id}`}><b>{detail.lineage_graph.dataset.name} v{detail.lineage_graph.dataset.version}</b></Link><div className="tiny muted">{detail.lineage_graph.dataset.validation_status}</div></div></>}
            {detail.lineage_graph.training_run && <><span className="arrow">→</span><div className="node"><div className="k">training run</div><Link to={`/runs/${detail.lineage_graph.training_run.id}`}><b>{detail.lineage_graph.training_run.template}</b></Link><div className="tiny muted">seed {detail.lineage_graph.training_run.seed}</div></div></>}
            <span className="arrow">→</span><div className="node" style={{ borderColor: "var(--brass)" }}><div className="k">model version</div><b>{m.name} v{v.version}</b><div className="tiny mono muted">{fmt.digest(v.digest)}</div></div>
            {detail.deployment_history.length > 0 && <><span className="arrow">→</span><div className="node"><div className="k">deployments</div>{detail.deployment_history.map((d: any) => <div key={d.deployment_id + d.revision} className="small"><Link to={`/deployments/${d.deployment_id}`}>{d.deployment}</Link> r{d.revision}</div>)}</div></>}
          </div>
          <CodeBlock className="mt" code={JSON.stringify(v.lineage, null, 2)} />
        </Card>)}
      {tab === "Model card" && v && <ModelCard model={m} mv={v} />}
      {tab === "Contract" && detail && <Card title="Serving contract" sub="generated from the reviewed model signature"><CodeBlock code={JSON.stringify(detail.contract.request_schema, null, 2)} /></Card>}
      {tab === "Deployments" && (
        <Card pad={false}>{(m.deployments || []).length === 0 ? <Empty title="Not deployed" /> :
          <table className="table"><tbody>{m.deployments.map((d: any) => <tr key={d.id} className="click" onClick={() => (window.location.href = `/deployments/${d.id}`)}><td style={{ fontWeight: 600 }}>{d.name}</td><td>r{d.current_revision}</td><td><Badge>{d.status}</Badge></td><td className="tiny muted">{fmt.ago(d.updated_at)}</td></tr>)}</tbody></table>}</Card>)}
      {evalOpen && v && <EvaluateModal mv={v} onClose={() => { setEvalOpen(false); reload(); }} />}
      {deployOpen && v && project && <DeployModal mv={v} model={m} onClose={() => setDeployOpen(false)} />}
    </>
  );
}

const CARD_FIELDS: [string, string, string][] = [
  ["summary", "Summary", "What the model does, in one paragraph"],
  ["owners", "Owners", "Accountable team / people"],
  ["intended_use", "Intended use", "Decisions and populations it is designed for"],
  ["out_of_scope", "Out-of-scope uses", "Uses that are not supported or validated"],
  ["limitations", "Known limitations", "One per line — added to the auto-detected list"],
  ["ethical_considerations", "Ethical & fairness considerations", "Sensitive attributes, potential harms, mitigations"],
  ["caveats", "Caveats & recommendations", "Thresholds, monitoring, human review"],
  ["contact", "Contact", "Where to report issues"],
];

function ModelCard({ model, mv }: { model: any; mv: any }) {
  const { toast } = useApp();
  const [form, setForm] = useState<any>(model.card || {});
  const [nonce, setNonce] = useState(0);
  const url = `/api/v1/model-versions/${mv.id}/card?fmt=html`;
  const save = async () => {
    try { await api.patch(`models/${model.id}/card`, form); toast("Model card saved"); setNonce((n) => n + 1); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <div className="grid g-main">
      <Card title={`Model card · v${mv.version}`} sub="generated from registry, lineage, validation, evaluation and live telemetry" pad={false}
        actions={<><a className="btn sm" href={url} target="_blank" rel="noreferrer">Open printable (Save as PDF)</a>
          <a className="btn sm" href={`/api/v1/model-versions/${mv.id}/card?fmt=md`} target="_blank" rel="noreferrer">Markdown</a></>}>
        <iframe key={nonce} title="model card" src={url} style={{ width: "100%", height: 760, border: 0, borderRadius: "0 0 12px 12px", background: "#fffdf8" }} />
      </Card>
      <Card title="Authored sections" sub="shared by all versions of this model" actions={<Button kind="primary" size="sm" onClick={save}>Save</Button>}>
        <div className="stack">{CARD_FIELDS.map(([k, label, hint]) => (
          <Field key={k} label={label} hint={hint}><textarea rows={k === "summary" || k === "limitations" ? 4 : 2} style={{ fontFamily: "var(--font-body)" }}
            value={form[k] || ""} onChange={(e) => setForm({ ...form, [k]: e.target.value })} /></Field>))}</div>
      </Card>
    </div>
  );
}

function EvaluateModal({ mv, onClose }: { mv: any; onClose: () => void }) {
  const { project, toast } = useApp();
  const [datasets] = useFetch<any[]>(`datasets?project_id=${project.id}`);
  const [ds, setDs] = useState("");
  const [split, setSplit] = useState("");
  const [gates, setGates] = useState(JSON.stringify([{ metric: mv.metrics?.test_f1 !== undefined ? "f1" : "r2", op: ">=", threshold: 0.5 }], null, 2));
  const run = async () => {
    try { await api.post(`model-versions/${mv.id}/evaluate`, { dataset_id: ds || datasets?.[0]?.id, gates: JSON.parse(gates), split: split || null }); toast("Evaluation queued"); onClose(); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal title={`Evaluate v${mv.version} with quality gates`} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={run}>Run evaluation</Button></>}>
      <Field label="Evaluation dataset"><select value={ds} onChange={(e) => setDs(e.target.value)}>{(datasets || []).map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version} · {d.validation_status}</option>)}</select></Field>
      <Field label="Split filter" hint="optional, e.g. test"><input className="input" value={split} onChange={(e) => setSplit(e.target.value)} /></Field>
      <Field label="Gates" hint='use {"relative_to": "baseline"} to compare with production'><textarea rows={7} value={gates} onChange={(e) => setGates(e.target.value)} /></Field>
    </Modal>
  );
}

export function DeployModal({ mv, model, onClose }: { mv: any; model: any; onClose: () => void }) {
  const { project, toast } = useApp();
  const [envs] = useFetch<any[]>("environments");
  const nav = useNavigate();
  const [f, setF] = useState<any>({ name: model.name.toLowerCase().replace(/[^a-z0-9-]/g, "-"), environment_id: "", replicas: 1, adapter: "process", memory_mb: 512, timeout_s: 30, auth_required: true, autoscale: false, min: 1, max: 4, rps: 20, skip: mv.stage === "candidate", reason: "",
    isolated: false, override_blocked: false });
  const pf = usePreflight();
  const serving = () => ({ timeout_s: Number(f.timeout_s), ...(f.isolated ? { environment: "isolated" } : {}) });
  const check = () => pf.run({ project_id: project.id, model_version_id: mv.id, environment_id: f.environment_id || null, adapter: f.adapter,
    replicas: Number(f.replicas), resources: { memory_mb: Number(f.memory_mb) }, serving: serving(), deployment_name: f.name, auth_required: f.auth_required });
  const blocked = pf.report?.complete && pf.report.verdict === "blocked";
  const submit = async () => {
    try {
      const d = await api.post("deployments", {
        project_id: project.id, name: f.name, model_version_id: mv.id, environment_id: f.environment_id || null, replicas: Number(f.replicas),
        adapter: f.adapter, resources: { memory_mb: Number(f.memory_mb) }, serving: serving(), auth_required: f.auth_required,
        autoscaling: f.autoscale ? { enabled: true, min_replicas: Number(f.min), max_replicas: Number(f.max), target_rps_per_replica: Number(f.rps) } : {},
        skip_quality_gates: f.skip, reason: f.reason || null,
        require_preflight: !!pf.report?.complete && !blocked,
      });
      if (d.approval_required) { nav(`/approvals/${d.approval.id}`); return; }
      toast("Deployment started"); nav(`/deployments/${d.id}`);
    } catch (e: any) { toast(e.message, "err"); }
  };
  const env = (envs || []).find((e) => e.id === f.environment_id) || envs?.[0];
  return (
    <Modal wide title={`Deploy ${model.name} v${mv.version}`} onClose={onClose} footer={<>
      <Button onClick={onClose}>Cancel</Button>
      <Button icon={<ShieldCheck />} disabled={pf.busy} onClick={check}>{pf.busy ? "Checking…" : pf.report ? "Re-check readiness" : "Check readiness"}</Button>
      <Button kind="primary" icon={<Rocket />} onClick={submit} disabled={blocked && !f.override_blocked}>{pf.report?.complete && !blocked ? "Deploy (checked)" : "Deploy"}</Button></>}>
      <div className="grid g2">
        <Field label="Endpoint name" hint="stable public slug"><input className="input" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
        <Field label="Target environment"><select value={f.environment_id} onChange={(e) => setF({ ...f, environment_id: e.target.value })}>
          {(envs || []).map((e) => <option key={e.id} value={e.id}>{e.name} · {e.type} · {e.status}</option>)}</select></Field>
        <Field label="Runtime adapter"><select value={f.adapter} onChange={(e) => setF({ ...f, adapter: e.target.value })}>
          {(env?.capabilities?.adapters || ["process"]).map((a: string) => <option key={a}>{a}</option>)}</select></Field>
        <Field label="Replicas"><input className="input" type="number" min={1} value={f.replicas} onChange={(e) => setF({ ...f, replicas: e.target.value })} /></Field>
        <Field label="Memory (MB)"><input className="input" type="number" value={f.memory_mb} onChange={(e) => setF({ ...f, memory_mb: e.target.value })} /></Field>
        <Field label="Timeout (s)"><input className="input" type="number" value={f.timeout_s} onChange={(e) => setF({ ...f, timeout_s: e.target.value })} /></Field>
      </div>
      <label className="check"><input type="checkbox" checked={f.auth_required} onChange={(e) => setF({ ...f, auth_required: e.target.checked })} /> Require API key on the endpoint</label>
      <label className="check"><input type="checkbox" checked={f.isolated} onChange={(e) => setF({ ...f, isolated: e.target.checked })} /> Isolated serving environment — pin the exact library versions the model was trained with</label>
      <label className="check"><input type="checkbox" checked={f.autoscale} onChange={(e) => setF({ ...f, autoscale: e.target.checked })} /> Autoscale on request rate</label>
      {f.autoscale && <div className="grid g3"><Field label="Min"><input className="input" type="number" value={f.min} onChange={(e) => setF({ ...f, min: e.target.value })} /></Field>
        <Field label="Max"><input className="input" type="number" value={f.max} onChange={(e) => setF({ ...f, max: e.target.value })} /></Field>
        <Field label="Target req/s per replica"><input className="input" type="number" value={f.rps} onChange={(e) => setF({ ...f, rps: e.target.value })} /></Field></div>}
      {mv.stage === "candidate" && <>
        <div className="small" style={{ color: "var(--amber)" }}>This version has not passed quality gates. Deploying requires an audited override.</div>
        <Field label="Override reason"><input className="input" value={f.reason} onChange={(e) => setF({ ...f, reason: e.target.value })} placeholder="e.g. staging smoke test" /></Field></>}
      {!pf.report && <div className="tiny muted">Tip: <b>Check readiness</b> runs a preflight on the target — artifact integrity, libraries, disk, memory and a dry-run smoke test — before anything changes.</div>}
      <PreflightReport report={pf.report} busy={pf.busy} />
      {blocked && <label className="check" style={{ color: "var(--red)" }}><input type="checkbox" checked={f.override_blocked} onChange={(e) => setF({ ...f, override_blocked: e.target.checked })} /> Deploy anyway (the rollout will probably fail; the previous revision stays live)</label>}
    </Modal>
  );
}
