import { CalendarClock, Play, Plus, Trash2, Zap } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Modal, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const ACTIONS: Record<string, string> = {
  retrain: "Retrain a model (controlled retraining)",
  pipeline: "Run a preprocessing pipeline",
  ingest: "Ingest from a data source",
  scenario: "Run a scenario suite against a deployment",
  kb_refresh: "Refresh a knowledge base from its sources",
};

function describeTrigger(t: any) {
  if (!t) return "—";
  if (t.type === "cron") return <span style={{ whiteSpace: "nowrap" }}><span className="chip">{t.cron}</span> <span className="tiny muted">UTC</span></span>;
  if (t.type === "alert") return <span className="small">on alert{t.rule_id ? " (rule)" : ""}{t.min_severity ? ` ≥ ${t.min_severity}` : ""} · cooldown {Math.round((t.min_interval_s ?? 3600) / 60)}m</span>;
  return <span className="small muted">manual</span>;
}

export default function Automation() {
  const { project, toast } = useApp();
  const [rows, , reload] = useFetch<any[]>(project ? `schedules?project_id=${project.id}` : null, 6000);
  const [open, setOpen] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const [runs, , reloadRuns] = useFetch<any[]>(sel ? `schedules/${sel}/runs?limit=30` : null, 5000);
  const act = async (fn: () => Promise<any>, msg: string) => { try { await fn(); toast(msg); reload(); reloadRuns(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <>
      <PageHead title="Automation" sub="Cron schedules and event triggers for pipelines, ingestion, scenario suites and controlled retraining. Retrained models only roll out after their quality gates pass, and canary analysis decides whether to promote them."
        actions={<Button kind="primary" icon={<Plus />} disabled={!project} onClick={() => setOpen(true)}>New automation</Button>} />
      <div className="grid g-main">
        <Card pad={false} title="Schedules & triggers">
          {!rows?.length ? <Empty title="Nothing automated yet" icon={<CalendarClock />}>Retrain weekly, re-run pipelines nightly, or launch a regression suite whenever a drift alert fires.</Empty> :
            <div className="table-wrap"><table className="table"><thead><tr><th>Name</th><th>Action</th><th>Trigger</th><th>Next run</th><th>Last</th><th>On</th><th></th></tr></thead>
              <tbody>{rows.map((s) => (
                <tr key={s.id} className="click" onClick={() => setSel(s.id)} style={{ background: s.id === sel ? "var(--surface-2)" : undefined }}>
                  <td><b>{s.name}</b></td>
                  <td><span className="chip">{s.action}</span>{s.action === "retrain" && s.params?.deploy_to && <div className="tiny muted">→ gated {s.params.strategy || "canary"} rollout</div>}</td>
                  <td>{describeTrigger(s.trigger)}</td>
                  <td className="small">{s.next_run_at ? fmt.date(s.next_run_at) : "—"}</td>
                  <td>{s.last_status ? <Badge tone={s.last_status === "failed" ? "red" : "green"}>{s.last_status}</Badge> : <span className="muted small">never</span>}<div className="tiny muted">{fmt.ago(s.last_run_at)}</div></td>
                  <td onClick={(e) => e.stopPropagation()}><input type="checkbox" checked={s.enabled} onChange={(e) => act(() => api.patch(`schedules/${s.id}`, { enabled: e.target.checked }), e.target.checked ? "Enabled" : "Paused")} /></td>
                  <td className="right" style={{ whiteSpace: "nowrap" }} onClick={(e) => e.stopPropagation()}>
                    <Button size="sm" icon={<Play />} title="Run now" aria-label="Run now" onClick={() => act(() => api.post(`schedules/${s.id}/run`), `Fired ${s.name}`)} />{" "}
                    <Button size="sm" kind="danger" icon={<Trash2 />} title="Delete" aria-label="Delete" onClick={() => confirm(`Delete ${s.name}?`) && act(() => api.del(`schedules/${s.id}`), "Deleted")} />
                  </td>
                </tr>))}</tbody></table></div>}
        </Card>
        <Card title="Run history" sub={sel ? rows?.find((r) => r.id === sel)?.name : "select a schedule"} pad={false}>
          {!sel ? <Empty title="Select a schedule" icon={<Zap />} /> : !runs?.length ? <Empty title="No runs yet" /> :
            <table className="table"><tbody>{runs.map((r) => (
              <tr key={r.id}><td><Badge tone={r.status === "failed" ? "red" : r.status === "skipped" ? "" : "green"}>{r.status}</Badge></td>
                <td><span className="chip">{r.reason.split(":")[0]}</span><div className="tiny muted">{fmt.ago(r.created_at)}</div></td>
                <td className="small">{r.error ? <span style={{ color: "var(--red)" }}>{r.error.slice(0, 160)}</span> :
                  Object.entries(r.detail || {}).map(([k, v]) => <div key={k} className="tiny"><span className="muted">{k}</span> <span className="mono">{String(v)}</span></div>)}</td></tr>))}</tbody></table>}
        </Card>
      </div>
      {open && <NewSchedule onClose={() => { setOpen(false); reload(); }} />}
    </>
  );
}

function NewSchedule({ onClose }: { onClose: () => void }) {
  const { project, toast } = useApp();
  const pid = project.id;
  const [action, setAction] = useState("retrain");
  const [name, setName] = useState("weekly-retrain");
  const [target, setTarget] = useState("");
  const [triggerType, setTriggerType] = useState("cron");
  const [cron, setCron] = useState("0 3 * * 1");
  const [preview, setPreview] = useState<any>(null);
  const [ruleId, setRuleId] = useState("");
  const [cooldown, setCooldown] = useState(86400);
  const [gates, setGates] = useState('[{"metric": "roc_auc", "op": ">=", "relative_to": "baseline", "tolerance": 0.005}]');
  const [deployTo, setDeployTo] = useState("");
  const [strategy, setStrategy] = useState("canary");
  const [weight, setWeight] = useState(10);
  const [dataset, setDataset] = useState("latest");
  const [deploymentId, setDeploymentId] = useState("");
  const [runs] = useFetch<any[]>(action === "retrain" ? `training-runs?project_id=${pid}` : null);
  const [pipes] = useFetch<any[]>(action === "pipeline" ? `pipelines?project_id=${pid}` : null);
  const [sources] = useFetch<any[]>(action === "ingest" ? `data-sources?project_id=${pid}` : null);
  const [suites] = useFetch<any[]>(action === "scenario" ? `scenario-suites?project_id=${pid}` : null);
  const [kbs] = useFetch<any[]>(action === "kb_refresh" ? `knowledge-bases?project_id=${pid}` : null);
  const [deps] = useFetch<any[]>(`deployments?project_id=${pid}`);
  const [rules] = useFetch<any[]>(`alert-rules?project_id=${pid}`);
  const targets: { id: string; label: string }[] =
    action === "retrain" ? (runs || []).filter((r) => r.status === "succeeded").map((r) => ({ id: r.id, label: `${r.name || r.template} · ${fmt.ago(r.created_at)}${r.register_as ? ` → ${r.register_as}` : ""}` })) :
    action === "pipeline" ? (pipes || []).map((p) => ({ id: p.id, label: `${p.name} v${p.version}` })) :
    action === "ingest" ? (sources || []).map((s) => ({ id: s.id, label: `${s.name} (${s.connector_type})` })) :
    action === "kb_refresh" ? (kbs || []).map((k) => ({ id: k.id, label: k.name })) :
    (suites || []).map((s) => ({ id: s.id, label: `${s.name} v${s.version}` }));
  useEffect(() => { setTarget(targets[0]?.id || ""); }, [action, runs, pipes, sources, suites, kbs]);
  useEffect(() => {
    if (triggerType !== "cron") return;
    const t = setTimeout(() => api.get(`cron/preview?expr=${encodeURIComponent(cron)}&count=3`).then(setPreview).catch((e) => setPreview({ error: e.message })), 300);
    return () => clearTimeout(t);
  }, [cron, triggerType]);
  const submit = async () => {
    try {
      const params: any = {};
      if (action === "retrain") {
        params.dataset = dataset;
        const g = JSON.parse(gates || "[]");
        if (g.length) params.gates = g;
        if (deployTo) Object.assign(params, { deploy_to: deployTo, strategy, canary_weight: weight });
      }
      if (action === "scenario") params.deployment_id = deploymentId || deps?.[0]?.id;
      const trigger = triggerType === "cron" ? { type: "cron", cron } : triggerType === "alert" ? { type: "alert", rule_id: ruleId || undefined, min_interval_s: cooldown } : { type: "manual" };
      await api.post("schedules", { project_id: pid, name, action, target_id: target, params, trigger });
      toast("Automation created");
      onClose();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal wide title="New automation" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={submit} disabled={!target || !name}>Create</Button></>}>
      <div className="grid g2">
        <Field label="Name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="Action"><select value={action} onChange={(e) => setAction(e.target.value)}>{Object.entries(ACTIONS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></Field>
      </div>
      <Field label={action === "retrain" ? "Base training run (configuration to repeat)" : "Target"}>
        <select value={target} onChange={(e) => setTarget(e.target.value)}>{targets.length === 0 && <option value="">nothing available</option>}{targets.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}</select></Field>
      {action === "retrain" && (
        <div className="card card-pad stack" style={{ background: "var(--surface-2)" }}>
          <div className="grid g2">
            <Field label="Training data"><select value={dataset} onChange={(e) => setDataset(e.target.value)}><option value="latest">latest version of the same dataset</option><option value="same">the exact same dataset version</option></select></Field>
            <Field label="Then roll out to" hint="optional — only if gates pass"><select value={deployTo} onChange={(e) => setDeployTo(e.target.value)}><option value="">— register & evaluate only —</option>{(deps || []).filter((d) => d.role !== "shadow").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>
          </div>
          <Field label="Quality gates" hint='relative_to "baseline" compares with the current production version'><textarea rows={3} value={gates} onChange={(e) => setGates(e.target.value)} /></Field>
          {deployTo && <div className="grid g2">
            <Field label="Rollout strategy"><select value={strategy} onChange={(e) => setStrategy(e.target.value)}><option value="canary">canary + automatic analysis (recommended)</option><option value="rolling">rolling</option></select></Field>
            {strategy === "canary" && <Field label={`Canary traffic: ${weight}%`}><input type="range" min={1} max={50} value={weight} onChange={(e) => setWeight(Number(e.target.value))} /></Field>}
          </div>}
        </div>)}
      {action === "scenario" && <Field label="Deployment to test"><select value={deploymentId} onChange={(e) => setDeploymentId(e.target.value)}>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>}
      <div className="grid g2">
        <Field label="Trigger"><select value={triggerType} onChange={(e) => setTriggerType(e.target.value)}><option value="cron">schedule (cron, UTC)</option><option value="alert">when an alert fires</option><option value="manual">manual only</option></select></Field>
        {triggerType === "cron" && <Field label="Cron expression" hint="min hour day month weekday"><input className="input mono" value={cron} onChange={(e) => setCron(e.target.value)} /></Field>}
        {triggerType === "alert" && <Field label="Alert rule"><select value={ruleId} onChange={(e) => setRuleId(e.target.value)}><option value="">any alert in this project</option>{(rules || []).map((r) => <option key={r.id} value={r.id}>{r.name} ({r.metric} {r.op} {r.threshold})</option>)}</select></Field>}
      </div>
      {triggerType === "cron" && preview && (preview.error ? <div className="small" style={{ color: "var(--red)" }}>{preview.error}</div> :
        <div className="small muted">Next runs: {preview.next.map((t: string) => new Date(t).toLocaleString()).join(" · ")}</div>)}
      {triggerType === "alert" && <Field label={`Cooldown: ${Math.round(cooldown / 3600)} h`}><input type="range" min={600} max={7 * 86400} step={600} value={cooldown} onChange={(e) => setCooldown(Number(e.target.value))} /></Field>}
    </Modal>
  );
}

export { CodeBlock, KV };
