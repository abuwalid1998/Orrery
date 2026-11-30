import { Brain, Cpu, FlaskConical, RotateCcw, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Legend, LineChart } from "../components/charts";
import ModelBuilder, { metricSummary } from "../components/ModelBuilder";
import { Badge, Button, Card, CodeBlock, Empty, KV, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const COLORS = ["var(--brass)", "var(--blue)", "var(--green)", "var(--violet)", "var(--amber)", "var(--red)"];

export function Training() {
  const { project } = useApp();
  const [runs] = useFetch<any[]>(project ? `training-runs?project_id=${project.id}` : null, 4000);
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Training Jobs" sub="Build models from scratch: pick a goal (supervised, unsupervised or LLM fine-tuning), let the advisor rank algorithms, set typed parameters or auto-tune them. Every run captures data digest, code, parameters, seed and environment."
        actions={<Button kind="primary" icon={<Brain />} disabled={!project} onClick={() => setOpen(true)}>Build a model</Button>} />
      <Card pad={false}>
        {!runs?.length ? <Empty title="No training runs yet" icon={<Cpu />} /> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Run</th><th>Template</th><th>Status</th><th>Key metrics</th><th>Dataset</th><th>Registered</th><th>Started</th><th>Duration</th></tr></thead>
            <tbody>{runs.map((r) => (
              <tr key={r.id} className="click" onClick={() => nav(`/runs/${r.id}`)}>
                <td><div style={{ fontWeight: 600 }}>{r.name || r.id}</div><div className="tiny muted mono">{r.id}</div></td>
                <td><span className="chip">{r.template}</span> <span className="tiny muted">{r.task_type?.replace(/_/g, " ")}</span></td><td><Badge>{r.status}</Badge></td>
                <td className="mono small">{metricSummary(r.metrics)}</td>
                <td className="mono tiny">{fmt.digest(r.dataset_digest)}</td><td>{r.register_as ? <span className="chip">{r.register_as}</span> : "—"}</td>
                <td className="tiny muted">{fmt.ago(r.created_at)}</td>
                <td className="small">{r.ended_at && r.started_at ? `${((new Date(r.ended_at).getTime() - new Date(r.started_at).getTime()) / 1000).toFixed(1)}s` : "—"}</td>
              </tr>))}</tbody></table></div>}
      </Card>
      {open && <ModelBuilder onClose={() => setOpen(false)} onDone={(rs) => nav(rs.length === 1 ? `/runs/${rs[0].id}` : "/experiments")} />}
    </>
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
              ["Learning", <Badge tone={{ supervised: "blue", unsupervised: "violet", generative: "brass" }[r.config?.learning as string] || ""} pulse={false}>{r.config?.learning || "supervised"}</Badge>],
              ["Task", r.task_type?.replace(/_/g, " ")],
              ["Seed", r.seed], ["Target", <span className="mono">{r.target_column || "— (none)"}</span>],
              ["Auto-tune", r.config?.tuning?.enabled ? `${r.config.tuning.method} · ${r.config.tuning.trials} trials · ${r.config.tuning.cv}-fold CV` : "off"],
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
