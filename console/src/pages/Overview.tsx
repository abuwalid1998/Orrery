import { Activity, AlertTriangle, Boxes, Cpu, Database, Gauge, GraduationCap, Rocket, Zap } from "lucide-react";
import { Link } from "react-router-dom";
import { Legend, LineChart, Spark } from "../components/charts";
import { Badge, Card, Empty, Kpi, Meter, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export default function Overview() {
  const { project, user } = useApp();
  const [ov] = useFetch<any>(`overview${project ? `?project_id=${project.id}` : ""}`, 8000);
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null, 8000);
  if (!ov) return null;
  const c = ov.counts;
  const t = ov.traffic;
  const labels = ov.traffic_series.map((s: any) => new Date(s.t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
  return (
    <>
      <PageHead title={`Good ${new Date().getHours() < 12 ? "morning" : new Date().getHours() < 18 ? "afternoon" : "evening"}, ${user?.display_name || user?.username}`}
        sub={project ? <>Mission control for <b>{project.name}</b>. Telemetry refreshes every few seconds.</> : "Create a project to begin."} />
      {c.deployments === 0 && (
        <Link to="/start" className="card card-pad mb row" style={{ borderColor: "var(--brass)", display: "flex" }}>
          <GraduationCap size={26} color="var(--brass)" />
          <div><b>New here? Build and deploy your first model in 7 guided steps.</b>
            <div className="small muted">Start from an example dataset or import one from Hugging Face or Kaggle — about five minutes.</div></div>
          <span className="spacer" /><span className="btn primary">Get started →</span>
        </Link>)}
      <div className="grid g4">
        <Kpi label="Requests · 1h" icon={<Zap />} value={fmt.num(t.requests, 0)} delta={`${fmt.num(t.request_rate, 2)} req/s`}
          spark={<Spark values={ov.traffic_series.map((s: any) => s.requests)} />} />
        <Kpi label="p95 latency" icon={<Gauge />} value={fmt.ms(t.p95_latency_ms)} delta={`p50 ${fmt.ms(t.p50_latency_ms)} · p99 ${fmt.ms(t.p99_latency_ms)}`}
          spark={<Spark values={ov.traffic_series.map((s: any) => s.p95)} color="var(--blue)" />} />
        <Kpi label="Error rate" icon={<AlertTriangle />} value={fmt.pct(t.error_rate, 2)} delta={`${t.client_errors} rejected by contract`}
          spark={<Spark values={ov.traffic_series.map((s: any) => s.error_rate)} color="var(--red)" />} />
        <Kpi label="Deployments" icon={<Rocket />} value={<>{c.healthy_deployments}<span className="muted" style={{ fontSize: 16 }}> / {c.deployments}</span></>}
          delta={c.unhealthy_deployments ? <span style={{ color: "var(--amber)" }}>{c.unhealthy_deployments} need attention</span> : "all healthy"} />
      </div>
      <div className="grid g-main mt">
        <Card title="Inference traffic" sub="last hour, all deployments" actions={<Legend items={[{ name: "requests", color: "var(--brass)" }, { name: "p95 ms", color: "var(--blue)" }]} />}>
          <LineChart labels={labels} height={220} series={[
            { name: "requests", color: "var(--brass)", values: ov.traffic_series.map((s: any) => s.requests), area: true },
            { name: "p95 ms", color: "var(--blue)", values: ov.traffic_series.map((s: any) => s.p95), dashed: true },
          ]} />
        </Card>
        <Card title="Platform" sub="registry & execution">
          <div className="stack">
            {[["Datasets", c.datasets, Database], ["Models · versions", `${c.models} · ${c.model_versions}`, Boxes],
              ["Active training jobs", c.active_training, Cpu], ["Open alerts", c.open_alerts, AlertTriangle],
              ["Agents online", `${c.agents_connected} / ${c.agents_total}`, Activity]].map(([k, v, I]: any) => (
              <div key={k} className="row"><I size={16} color="var(--brass)" /><span className="muted">{k}</span><span className="spacer" /><b style={{ fontFamily: "var(--font-display)", fontSize: 17 }}>{v}</b></div>
            ))}
            <div className="mt">
              <div className="small muted mb" style={{ marginBottom: 8 }}>Compute utilisation</div>
              {ov.compute.map((a: any) => (
                <div key={a.agent} className="stack" style={{ gap: 4, marginBottom: 10 }}>
                  <div className="row small"><span className="trunc">{a.agent}</span><span className="spacer" /><Badge>{a.status}</Badge></div>
                  <div className="row tiny muted"><span style={{ width: 34 }}>CPU</span><div style={{ flex: 1 }}><Meter value={(a.cpu_percent || 0) / 100} /></div><span style={{ width: 40 }} className="right">{fmt.num(a.cpu_percent, 0)}%</span></div>
                  <div className="row tiny muted"><span style={{ width: 34 }}>RAM</span><div style={{ flex: 1 }}><Meter value={(a.memory_percent || 0) / 100} /></div><span style={{ width: 40 }} className="right">{fmt.num(a.memory_percent, 0)}%</span></div>
                  {a.gpus?.length > 0 && <div className="tiny muted">GPU: {a.gpus.join(", ")}</div>}
                </div>
              ))}
            </div>
          </div>
        </Card>
      </div>
      <div className="grid g3 mt">
        <Card title="Deployments" pad={false} actions={<Link className="btn sm" to="/deployments">All</Link>}>
          {(deps || []).length === 0 ? <Empty title="Nothing deployed yet" icon={<Rocket />}>Register a model and launch it.</Empty> :
            <table className="table"><tbody>{(deps || []).slice(0, 6).map((d) => (
              <tr key={d.id} className="click" onClick={() => (window.location.href = `/deployments/${d.id}`)}>
                <td><div style={{ fontWeight: 600 }}>{d.name}</div><div className="tiny muted">{d.model_name} v{d.model_version} · r{d.current_revision}</div></td>
                <td className="right"><Badge>{d.status}</Badge></td>
              </tr>))}</tbody></table>}
        </Card>
        <Card title="Recent training" pad={false} actions={<Link className="btn sm" to="/training">All</Link>}>
          {ov.recent_runs.length === 0 ? <Empty title="No runs yet" icon={<Cpu />} /> :
            <table className="table"><tbody>{ov.recent_runs.slice(0, 6).map((r: any) => (
              <tr key={r.id} className="click" onClick={() => (window.location.href = `/runs/${r.id}`)}>
                <td><div style={{ fontWeight: 600 }}>{r.name || r.template}</div><div className="tiny muted">{fmt.ago(r.created_at)}</div></td>
                <td className="mono small">{r.metrics?.test_f1 !== undefined ? `f1 ${fmt.num(r.metrics.test_f1, 3)}` : r.metrics?.test_r2 !== undefined ? `r² ${fmt.num(r.metrics.test_r2, 3)}` : ""}</td>
                <td className="right"><Badge>{r.status}</Badge></td>
              </tr>))}</tbody></table>}
        </Card>
        <Card title="Recent alerts" pad={false} actions={<Link className="btn sm" to="/alerts">All</Link>}>
          {ov.recent_alerts.length === 0 ? <Empty title="No alerts" icon={<AlertTriangle />}>Everything is in orbit.</Empty> :
            <table className="table"><tbody>{ov.recent_alerts.map((a: any) => (
              <tr key={a.id}><td><div className="small" style={{ fontWeight: 600 }}>{a.title}</div><div className="tiny muted">{fmt.ago(a.created_at)}</div></td>
                <td className="right"><Badge>{a.status === "open" ? a.severity : a.status}</Badge></td></tr>))}</tbody></table>}
        </Card>
      </div>
      <Card title="Activity" sub="latest audited operations" className="mt" pad={false} actions={<Link className="btn sm" to="/audit">Audit log</Link>}>
        <table className="table"><tbody>{ov.recent_events.map((e: any) => (
          <tr key={e.id}><td className="mono small muted" style={{ width: 70 }}>#{e.seq}</td><td><span className="chip">{e.action}</span></td>
            <td className="small">{e.actor_name || e.actor_type}</td><td className="small muted trunc">{e.resource_type} {e.resource_id}</td>
            <td className="right"><Badge>{e.result}</Badge></td><td className="right tiny muted">{fmt.ago(e.ts)}</td></tr>))}</tbody></table>
      </Card>
    </>
  );
}
