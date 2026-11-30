import { Cpu, FlaskConical, Play, RotateCcw, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Legend, LineChart } from "../components/charts";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Modal, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const COLORS = ["var(--brass)", "var(--blue)", "var(--green)", "var(--violet)", "var(--amber)", "var(--red)"];

export function Training() {
  const { project } = useApp();
  const [runs] = useFetch<any[]>(project ? `training-runs?project_id=${project.id}` : null, 4000);
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Training Jobs" sub="Templates or your own code, executed in isolated workers on localhost, remote agents or clusters. Every run captures data digest, code, parameters, seed and environment."
        actions={<Button kind="primary" icon={<Play />} disabled={!project} onClick={() => setOpen(true)}>New training run</Button>} />
      <Card pad={false}>
        {!runs?.length ? <Empty title="No training runs yet" icon={<Cpu />} /> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Run</th><th>Template</th><th>Status</th><th>Key metrics</th><th>Dataset</th><th>Registered</th><th>Started</th><th>Duration</th></tr></thead>
            <tbody>{runs.map((r) => (
              <tr key={r.id} className="click" onClick={() => nav(`/runs/${r.id}`)}>
                <td><div style={{ fontWeight: 600 }}>{r.name || r.id}</div><div className="tiny muted mono">{r.id}</div></td>
                <td><span className="chip">{r.template}</span></td><td><Badge>{r.status}</Badge></td>
                <td className="mono small">{Object.entries(r.metrics || {}).filter(([k]) => /test_(f1|accuracy|roc_auc|r2|rmse)$/.test(k)).slice(0, 3).map(([k, v]) => `${k.replace("test_", "")} ${fmt.num(v, 3)}`).join(" · ") || "—"}</td>
                <td className="mono tiny">{fmt.digest(r.dataset_digest)}</td><td>{r.register_as ? <span className="chip">{r.register_as}</span> : "—"}</td>
                <td className="tiny muted">{fmt.ago(r.created_at)}</td>
                <td className="small">{r.ended_at && r.started_at ? `${((new Date(r.ended_at).getTime() - new Date(r.started_at).getTime()) / 1000).toFixed(1)}s` : "—"}</td>
              </tr>))}</tbody></table></div>}
      </Card>
      {open && <NewRun onClose={() => setOpen(false)} onDone={(r) => nav(`/runs/${r.id}`)} />}
    </>
  );
}

function NewRun({ onClose, onDone }: { onClose: () => void; onDone: (r: any) => void }) {
  const { project, toast } = useApp();
  const [templates] = useFetch<any[]>("training-templates");
  const [datasets] = useFetch<any[]>(`datasets?project_id=${project.id}`);
  const [envs] = useFetch<any[]>("environments");
  const [f, setF] = useState<any>({ template: "gradient_boosting", task_type: "classification", experiment: "default", params: "{}", seed: 42, test_size: 0.2, register_as: "", environment_id: "", name: "" });
  const [code, setCode] = useState<File | null>(null);
  const ds = (datasets || []).find((d) => d.id === f.dataset_id);
  const tpl = (templates || []).find((t) => t.name === f.template);
  useEffect(() => { if (datasets?.length && !f.dataset_id) setF((x: any) => ({ ...x, dataset_id: datasets[0].id, target: datasets[0].target_column || "" })); }, [datasets]);
  useEffect(() => { if (tpl) setF((x: any) => ({ ...x, params: JSON.stringify(tpl.default_params, null, 2) })); }, [f.template, templates]);
  const submit = async () => {
    const body: any = { project_id: project.id, dataset_id: f.dataset_id, template: f.template, task_type: f.task_type, target: f.target || null,
      params: JSON.parse(f.params || "{}"), experiment: f.experiment, seed: Number(f.seed), test_size: Number(f.test_size), name: f.name || null,
      register_as: f.register_as || null, environment_id: f.environment_id || null,
      allow_warnings: ds?.validation_status === "PASS_WITH_WARNINGS", override_reason: ds?.validation_status === "PASS_WITH_WARNINGS" ? "accepted in console" : null };
    try {
      let r;
      if (f.template === "custom") {
        const fd = new FormData(); fd.append("spec", JSON.stringify(body)); fd.append("code", code!);
        r = await api.form("/api/v1/training-runs/custom", fd);
      } else r = await api.post("training-runs", body);
      toast("Training run queued"); onDone(r);
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal wide title="New training run" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={submit} disabled={!f.dataset_id || (f.template === "custom" && !code)}>Launch</Button></>}>
      <div className="grid g2">
        <Field label="Dataset"><select value={f.dataset_id} onChange={(e) => { const d = datasets?.find((x) => x.id === e.target.value); setF({ ...f, dataset_id: e.target.value, target: d?.target_column || f.target }); }}>
          {(datasets || []).map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version} · {d.validation_status}</option>)}</select></Field>
        <Field label="Target column"><select value={f.target} onChange={(e) => setF({ ...f, target: e.target.value })}>
          <option value="">—</option>{(ds?.schema?.columns || []).map((c: any) => <option key={c.name}>{c.name}</option>)}</select></Field>
        <Field label="Task"><select value={f.task_type} onChange={(e) => setF({ ...f, task_type: e.target.value })}><option>classification</option><option>regression</option></select></Field>
        <Field label="Template"><select value={f.template} onChange={(e) => setF({ ...f, template: e.target.value })}>
          {(templates || []).filter((t) => t.task_types.includes(f.task_type) || t.name === "custom").map((t) => <option key={t.name} value={t.name} disabled={!t.available}>{t.name} ({t.framework}){t.available ? "" : " — not installed"}</option>)}</select></Field>
        <Field label="Experiment"><input className="input" value={f.experiment} onChange={(e) => setF({ ...f, experiment: e.target.value })} /></Field>
        <Field label="Run name"><input className="input" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} placeholder={f.template} /></Field>
        <Field label="Register output as model" hint="optional"><input className="input" value={f.register_as} onChange={(e) => setF({ ...f, register_as: e.target.value })} placeholder="e.g. churn-model" /></Field>
        <Field label="Execution environment"><select value={f.environment_id} onChange={(e) => setF({ ...f, environment_id: e.target.value })}>
          <option value="">default (localhost)</option>{(envs || []).map((e) => <option key={e.id} value={e.id}>{e.name} · {e.type} · {e.status}</option>)}</select></Field>
        <Field label="Seed"><input className="input" type="number" value={f.seed} onChange={(e) => setF({ ...f, seed: e.target.value })} /></Field>
        <Field label="Test split"><input className="input" type="number" step="0.05" value={f.test_size} onChange={(e) => setF({ ...f, test_size: e.target.value })} /></Field>
      </div>
      {tpl && <div className="small muted">{tpl.description}</div>}
      {f.template === "custom" ? (
        <Field label="train.py" hint="define train(ctx) and return a fitted estimator (ctx.train, ctx.target, ctx.params, ctx.log_metric)">
          <input type="file" accept=".py" onChange={(e) => setCode(e.target.files?.[0] || null)} /></Field>
      ) : <Field label="Hyperparameters (JSON)"><textarea rows={6} value={f.params} onChange={(e) => setF({ ...f, params: e.target.value })} /></Field>}
      {ds?.validation_status === "PASS_WITH_WARNINGS" && <div className="small" style={{ color: "var(--amber)" }}>This dataset passed with warnings — launching records an audited override.</div>}
      {ds?.validation_status === "FAIL" && <div className="small" style={{ color: "var(--red)" }}>This dataset failed validation; training will be blocked.</div>}
    </Modal>
  );
}

export function RunDetail() {
  const { id } = useParams();
  const { toast } = useApp();
  const [r, , reload] = useFetch<any>(`training-runs/${id}`, 2500);
  const [logs, setLogs] = useState("");
  const offset = useRef(0);
  const nav = useNavigate();
  useEffect(() => {
    offset.current = 0; setLogs("");
    const t = setInterval(async () => {
      try {
        const l = await api.get(`training-runs/${id}/logs?offset=${offset.current}`);
        if (l.text) { setLogs((x) => x + l.text); offset.current = l.offset; }
      } catch { /* ignore */ }
    }, 1500);
    return () => clearInterval(t);
  }, [id]);
  if (!r) return null;
  const series = Object.entries(r.metric_series || {}).filter(([, v]: any) => v.length > 1) as [string, any[]][];
  const finals = Object.entries(r.metrics || {});
  return (
    <>
      <PageHead crumbs={<><Link to="/training">Training</Link> / {r.name || r.id}</>} title={<>{r.name || r.template} <Badge>{r.status}</Badge></>}
        sub={<>Experiment <b>{r.experiment?.name}</b> · template <span className="chip">{r.template}</span> · run <span className="mono">{r.id}</span></>}
        actions={<>
          {["queued", "running"].includes(r.status) && <Button kind="danger" icon={<Square />} onClick={async () => { await api.post(`training-runs/${id}/cancel`); toast("Cancellation requested"); reload(); }}>Cancel</Button>}
          {["succeeded", "failed", "cancelled"].includes(r.status) && <Button icon={<RotateCcw />} onClick={async () => { try { const n = await api.post(`training-runs/${id}/retry`, {}); nav(`/runs/${n.id}`); } catch (e: any) { toast(e.message, "err"); } }}>Retry / retrain</Button>}
          {r.model_version_id && <Button kind="primary" onClick={() => nav(`/models`)}>View in registry</Button>}
        </>} />
      <div className="grid g4 mb">{finals.filter(([k]) => k.startsWith("test_")).slice(0, 4).map(([k, v]) => (
        <div key={k} className="card kpi"><div className="label">{k.replace("test_", "")}</div><div className="value">{fmt.num(v, 4)}</div><div className="delta">holdout</div></div>))}</div>
      <div className="grid g-main">
        <div className="stack">
          {series.length > 0 && (
            <Card title="Training curves" actions={<Legend items={series.map(([k], i) => ({ name: k, color: COLORS[i % COLORS.length] }))} />}>
              <LineChart height={220} yFormat={(v) => v.toFixed(3)} series={series.map(([k, v], i) => ({ name: k, color: COLORS[i % COLORS.length], values: v.map((p: any) => p.value) }))} />
            </Card>)}
          <Card title="Live logs" sub={r.job?.agent_id ? `agent ${r.job.agent_id}` : "waiting for an agent"}>
            <CodeBlock className="logs" code={logs || "waiting for output…"} />
            {r.error && <div className="small mt" style={{ color: "var(--red)" }}>{r.error}</div>}
          </Card>
        </div>
        <div className="stack">
          <Card title="Reproducibility record">
            <KV items={[
              ["Dataset", r.dataset ? <Link to={`/data/${r.dataset.id}`}>{r.dataset.name} v{r.dataset.version}</Link> : "—"],
              ["Data digest", <span className="mono tiny">{r.dataset_digest}</span>],
              ["Code", <span className="mono tiny">{r.code_ref}</span>],
              ["Code digest", <span className="mono tiny">{r.code_digest || "template"}</span>],
              ["Seed", r.seed], ["Target", <span className="mono">{r.target_column}</span>],
              ["Params", <span className="mono tiny">{JSON.stringify(r.params)}</span>],
              ["Python", r.runtime_env?.python || "—"],
              ["Libraries", <span className="tiny">{Object.entries(r.runtime_env?.libraries || {}).map(([k, v]) => `${k} ${v}`).join(" · ") || "—"}</span>],
              ["Hardware", r.runtime_env?.cpu_count ? `${r.runtime_env.cpu_count} CPU · ${r.runtime_env.memory_gb} GB${r.runtime_env.gpus ? " · " + r.runtime_env.gpus.join(", ") : ""}` : "—"],
              ["Artifact", <span className="mono tiny">{r.artifact_digest || "—"}</span>],
              ["Parent run", r.parent_run_id ? <Link to={`/runs/${r.parent_run_id}`} className="mono tiny">{r.parent_run_id}</Link> : "—"],
              ["Validation override", r.validation_override ? <Badge tone="amber">audited</Badge> : "no"],
            ]} />
          </Card>
          <Card title="All final metrics"><KV items={finals.map(([k, v]) => [k, <span className="mono">{fmt.num(v, 5)}</span>])} /></Card>
        </div>
      </div>
    </>
  );
}

export function Experiments() {
  const { project } = useApp();
  const [exps] = useFetch<any[]>(project ? `experiments?project_id=${project.id}` : null);
  const [sel, setSel] = useState<string | null>(null);
  const active = sel || exps?.[0]?.id;
  const [cmp] = useFetch<any>(active ? `experiments/${active}/runs` : null, 5000);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Experiments" sub="Compare runs side by side and identify the exact inputs — data digest, code, parameters, seed, libraries — that produced each model." />
      {!exps?.length ? <Card><Empty title="No experiments" icon={<FlaskConical />} /></Card> : (
        <>
          <div className="row wrap mb">{exps.map((e) => <button key={e.id} className={`btn sm ${e.id === active ? "primary" : ""}`} onClick={() => setSel(e.id)}>{e.name} · {e.runs}</button>)}</div>
          {cmp && (
            <Card pad={false} title={cmp.experiment.name} sub={`${cmp.runs.length} runs`}>
              <div className="table-wrap"><table className="table"><thead><tr><th>Run</th><th>Status</th><th>Template</th>{cmp.metric_keys.filter((k: string) => k.startsWith("test_")).map((k: string) => <th key={k}>{k.replace("test_", "")}</th>)}<th>Params</th><th>Data</th><th>Seed</th></tr></thead>
                <tbody>{cmp.runs.map((r: any) => {
                  return (
                    <tr key={r.id} className="click" onClick={() => nav(`/runs/${r.id}`)}><td style={{ fontWeight: 600 }}>{r.name || fmt.short(r.id)}</td><td><Badge>{r.status}</Badge></td><td><span className="chip">{r.template}</span></td>
                      {cmp.metric_keys.filter((k: string) => k.startsWith("test_")).map((k: string) => {
                        const best = Math.max(...cmp.runs.map((x: any) => x.metrics?.[k] ?? -Infinity));
                        const v = r.metrics?.[k];
                        const lowerBetter = /(mse|mae|rmse|mape|log_loss)$/.test(k);
                        const isBest = !lowerBetter && v === best && v !== undefined;
                        return <td key={k} className="mono small" style={{ color: isBest ? "var(--brass)" : undefined, fontWeight: isBest ? 700 : 400 }}>{fmt.num(v, 4)}</td>;
                      })}
                      <td className="mono tiny" style={{ maxWidth: 220 }}><div className="trunc">{JSON.stringify(r.params)}</div></td><td className="mono tiny">{r.dataset}</td><td>{r.seed}</td></tr>);
                })}</tbody></table></div>
            </Card>)}
        </>)}
    </>
  );
}
