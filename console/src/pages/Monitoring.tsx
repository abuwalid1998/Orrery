import { Activity, Download } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Spark } from "../components/charts";
import { Badge, Button, Card, Empty, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const REPORTS: [string, string][] = [["runtime-performance", "Runtime performance"], ["deployment-operations", "Deployment operations"],
  ["model-performance", "Model performance"], ["data-quality", "Data quality & drift"]];

export default function Monitoring() {
  const { project } = useApp();
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null, 10000);
  const [rep, setRep] = useState("runtime-performance");
  const [report] = useFetch<any>(project ? `reports/${rep}?project_id=${project.id}` : null, 15000);
  return (
    <>
      <PageHead title="Monitoring & Reports" sub="Per-model, per-version and platform-wide views. Offline evaluation, online label-backed metrics and proxy indicators are always kept apart." />
      <div className="grid g3 mb">{(deps || []).filter((d) => d.status !== "deleted").map((d) => <DepTile key={d.id} d={d} />)}
        {!deps?.length && <Card><Empty title="No deployments to monitor" icon={<Activity />} /></Card>}</div>
      <Card title="Reports" pad={false} actions={project && <><a className="btn sm" href={`/api/v1/reports/${rep}?project_id=${project.id}&fmt=html`} target="_blank" rel="noreferrer">Printable / PDF</a>
          <a className="btn sm" href={`/api/v1/reports/${rep}?project_id=${project.id}&fmt=csv`}><Download />CSV</a></>}>
        <div className="card-pad" style={{ paddingBottom: 0 }}><Tabs tabs={REPORTS.map((r) => r[1])} active={REPORTS.find((r) => r[0] === rep)![1]} onChange={(t) => setRep(REPORTS.find((r) => r[1] === t)![0])} /></div>
        {report && (report.rows.length === 0 ? <Empty title="No data yet" /> : (
          <div className="table-wrap"><table className="table"><thead><tr>{Object.keys(report.rows.reduce((a: any, r: any) => ({ ...a, ...r }), {})).map((k) => <th key={k}>{k.replace(/_/g, " ")}</th>)}</tr></thead>
            <tbody>{report.rows.map((r: any, i: number) => (
              <tr key={i}>{Object.keys(report.rows.reduce((a: any, x: any) => ({ ...a, ...x }), {})).map((k) => <td key={k} className="small mono">{typeof r[k] === "number" ? fmt.num(r[k], 4) : String(r[k] ?? "—")}</td>)}</tr>))}</tbody></table></div>))}
      </Card>
    </>
  );
}

function DepTile({ d }: { d: any }) {
  const [m] = useFetch<any>(`deployments/${d.id}/metrics?window_s=3600&buckets=20`, 10000);
  const s = m?.summary;
  return (
    <Link to={`/deployments/${d.id}`} className="card card-pad" style={{ display: "block" }}>
      <div className="row"><b>{d.name}</b><span className="spacer" /><Badge>{d.status}</Badge></div>
      <div className="tiny muted">{d.model_name} v{d.model_version} · r{d.current_revision}</div>
      <div className="row mt" style={{ alignItems: "flex-end" }}>
        <div className="stack" style={{ gap: 2 }}>
          <span className="small">{fmt.num(s?.requests, 0)} req · p95 {fmt.ms(s?.p95_latency_ms)}</span>
          <span className="small" style={{ color: s?.error_rate > 0 ? "var(--red)" : "var(--muted)" }}>errors {fmt.pct(s?.error_rate, 2)}</span>
        </div>
        <span className="spacer" />
        {m && <Spark values={m.series.map((x: any) => x.requests)} w={120} />}
      </div>
    </Link>
  );
}

export { Button };
