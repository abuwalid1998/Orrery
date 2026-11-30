import { FileCode2, Gauge, History, Play, Rocket, Scale, Trash2, Undo2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Bars, Donut, Legend, LineChart } from "../components/charts";
import { Badge, Button, Card, CodeBlock, Empty, Field, Kpi, KV, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export function Deployments() {
  const { project } = useApp();
  const [rows] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null, 4000);
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Deployments" sub="Live model endpoints. Every rollout is an immutable revision with health checks, smoke tests and one-click rollback."
        actions={<Link className="btn primary" to="/models"><Rocket />Deploy from registry</Link>} />
      <Card pad={false}>{!rows?.length ? <Empty title="No deployments" icon={<Rocket />}>Pick a validated model version in the registry and deploy it.</Empty> :
        <div className="table-wrap"><table className="table"><thead><tr><th>Endpoint</th><th>Model</th><th>Revision</th><th>Environment</th><th>Replicas</th><th>Strategy</th><th>Health</th><th>Status</th><th>Updated</th></tr></thead>
          <tbody>{rows.map((d) => (
            <tr key={d.id} className="click" onClick={() => nav(`/deployments/${d.id}`)}>
              <td><div style={{ fontWeight: 600 }}>{d.name}</div>{d.role === "shadow" && <Badge tone="violet">shadow</Badge>}</td>
              <td>{d.model_name} <span className="chip">v{d.model_version}</span></td><td>r{d.current_revision}</td><td className="small">{d.environment_name}</td>
              <td>{(d.instances || []).filter((i: any) => i.healthy !== false).length}/{d.replicas}</td><td><span className="chip">{d.strategy?.type}{d.strategy?.type === "canary" ? ` ${d.strategy.weight}%` : ""}</span></td>
              <td>{d.health?.status ? <Badge>{d.health.status}</Badge> : "—"}</td><td><Badge>{d.status}</Badge></td><td className="tiny muted">{fmt.ago(d.updated_at)}</td>
            </tr>))}</tbody></table></div>}</Card>
    </>
  );
}

export function DeploymentDetail() {
  const { id } = useParams();
  const { toast } = useApp();
  const [d, , reload] = useFetch<any>(`deployments/${id}`, 3000);
  const [tab, setTab] = useState("Live metrics");
  const [win, setWin] = useState(3600);
  const [m] = useFetch<any>(tab === "Live metrics" ? `deployments/${id}/metrics?window_s=${win}` : null, 5000);
  const [drift] = useFetch<any>(tab === "Drift & quality" ? `deployments/${id}/drift?window_s=${win}` : null, 10000);
  const [quality] = useFetch<any>(tab === "Drift & quality" ? `deployments/${id}/quality` : null, 10000);
  const [kit] = useFetch<any>(tab === "Integrate" ? `deployments/${id}/integration` : null);
  const [preds] = useFetch<any[]>(tab === "Predictions" ? `deployments/${id}/predictions?limit=60` : null, 5000);
  const [scaleOpen, setScaleOpen] = useState(false);
  const [updateOpen, setUpdateOpen] = useState(false);
  if (!d) return null;
  const act = async (fn: () => Promise<any>, msg: string) => { try { await fn(); toast(msg); reload(); } catch (e: any) { toast(e.message, "err"); } };
  const s = m?.summary;
  const labels = (m?.series || []).map((x: any) => new Date(x.t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
  const healthy = (d.instances || []).filter((i: any) => i.healthy !== false).length;
  return (
    <>
      <PageHead crumbs={<><Link to="/deployments">Deployments</Link> / {d.name}</>}
        title={<span className="row">{d.name} <Badge>{d.status}</Badge>{d.role === "shadow" && <Badge tone="violet">shadow</Badge>}</span>}
        sub={<><Link to={`/models/${d.model.id}`}>{d.model.name}</Link> v{d.model_version.version} · revision {d.current_revision} · {d.environment.name} · <span className="mono small">{d.endpoint}</span></>}
        actions={<>
          <Button icon={<Scale />} onClick={() => setScaleOpen(true)}>Scale</Button>
          <Button icon={<Rocket />} onClick={() => setUpdateOpen(true)}>Update / canary</Button>
          <Button icon={<Undo2 />} onClick={() => act(() => api.post(`deployments/${id}/rollback`, { reason: "console rollback" }), "Rolling back to the previous healthy revision")}>Roll back</Button>
          <Button kind="danger" icon={<Trash2 />} onClick={() => confirm(`Delete deployment ${d.name}?`) && act(() => api.del(`deployments/${id}`), "Deleting")} />
        </>} />
      {d.strategy?.type === "canary" && (
        <div className="card card-pad mb row" style={{ borderColor: "var(--blue)" }}>
          <Badge tone="blue" pulse>canary</Badge><span>Revision {d.current_revision} receives <b>{d.strategy.weight}%</b> of live traffic; r{d.strategy.baseline_revision} serves the rest.</span><span className="spacer" />
          {[5, 25, 50].map((w) => <Button key={w} size="sm" onClick={() => act(() => api.post(`deployments/${id}/canary/weight`, { weight: w }), `canary weight ${w}%`)}>{w}%</Button>)}
          <Button size="sm" kind="primary" onClick={() => act(() => api.post(`deployments/${id}/canary/promote`, {}), "Canary promoted")}>Promote</Button>
          <Button size="sm" kind="danger" onClick={() => act(() => api.post(`deployments/${id}/canary/abort`, {}), "Canary aborted")}>Abort</Button>
        </div>)}
      {d.strategy?.type === "canary" && d.strategy.analysis && <CanaryAnalysis d={d} />}
      <Tabs tabs={["Live metrics", "Drift & quality", "Revisions", "Integrate", "Predictions", "Playground", "Configuration"]} active={tab} onChange={setTab} />
      {tab === "Live metrics" && (
        <>
          <div className="row mb">{[[900, "15m"], [3600, "1h"], [21600, "6h"], [86400, "24h"]].map(([w, l]) => <Button key={w} size="sm" kind={win === w ? "primary" : ""} onClick={() => setWin(w as number)}>{l}</Button>)}</div>
          {s && <div className="grid g4 mb">
            <Kpi label="Requests" value={fmt.num(s.requests, 0)} delta={`${fmt.num(s.request_rate, 2)} req/s · ${s.client_errors} rejected`} icon={<Gauge />} />
            <Kpi label="Latency p50 / p95 / p99" value={fmt.ms(s.p95_latency_ms)} delta={`${fmt.ms(s.p50_latency_ms)} · ${fmt.ms(s.p99_latency_ms)}`} icon={<Gauge />} />
            <Kpi label="Errors · timeouts" value={fmt.pct(s.error_rate, 2)} delta={`${s.server_errors} 5xx · ${s.timeouts} timeouts`} icon={<Gauge />} />
            <div className="card kpi row"><Donut value={s.availability ?? 0} label={`${healthy}/${(d.instances || []).length || d.replicas}`} /><div><div className="label">Availability</div><div className="delta">CPU {fmt.num(s.cpu_percent, 1)}% · {fmt.num(s.memory_mb, 0)} MB · {s.restarts} restarts</div></div></div>
          </div>}
          {m && <div className="grid g2">
            <Card title="Throughput" actions={<Legend items={[{ name: "req/s", color: "var(--brass)" }, { name: "error rate", color: "var(--red)" }]} />}>
              <LineChart labels={labels} yFormat={(v) => v.toFixed(2)} series={[{ name: "req/s", color: "var(--brass)", values: m.series.map((x: any) => x.rps), area: true },
                { name: "error rate", color: "var(--red)", values: m.series.map((x: any) => x.error_rate) }]} /></Card>
            <Card title="Latency" actions={<Legend items={[{ name: "p50", color: "var(--green)" }, { name: "p95", color: "var(--blue)" }, { name: "p99", color: "var(--violet)" }]} />}>
              <LineChart labels={labels} yFormat={(v) => `${v.toFixed(0)}ms`} series={[{ name: "p50", color: "var(--green)", values: m.series.map((x: any) => x.p50) },
                { name: "p95", color: "var(--blue)", values: m.series.map((x: any) => x.p95) }, { name: "p99", color: "var(--violet)", values: m.series.map((x: any) => x.p99), dashed: true }]} /></Card>
            <Card title="Resources" actions={<Legend items={[{ name: "CPU %", color: "var(--amber)" }, { name: "memory MB", color: "var(--blue)" }]} />}>
              <LineChart labels={labels} series={[{ name: "CPU %", color: "var(--amber)", values: m.series.map((x: any) => x.cpu) }, { name: "memory MB", color: "var(--blue)", values: m.series.map((x: any) => x.memory_mb), dashed: true }]} /></Card>
            <Card title="Replicas" sub="health reported by the environment agent">
              <table className="table"><tbody>{(d.instances || []).map((i: any) => (
                <tr key={i.id}><td className="mono small">{i.id}</td><td className="mono tiny">{i.url}</td><td>r{i.revision}</td><td><span className="chip">{i.adapter}</span></td><td className="right"><Badge>{i.healthy === false ? "unavailable" : "healthy"}</Badge></td></tr>))}</tbody></table>
            </Card>
          </div>}
        </>)}
      {tab === "Drift & quality" && drift && (
        <div className="grid g-main">
          <Card title="Feature drift" sub={`${drift.method} · threshold ${drift.threshold} · ${drift.samples} live samples vs ${drift.baseline}`}>
            {Object.keys(drift.features).length === 0 ? <Empty title="Not enough live traffic yet" /> : <>
              <Bars height={150} format={(v) => v.toFixed(3)} color="var(--brass)" data={Object.entries(drift.features).filter(([, f]: any) => f.psi !== undefined).map(([k, f]: any) => ({ label: k, value: f.psi }))} />
              <table className="table mt"><thead><tr><th>Feature</th><th>PSI</th><th>Live mean</th><th>Baseline mean</th><th>Missing</th><th>Out of range</th><th></th></tr></thead><tbody>
                {Object.entries(drift.features).map(([k, f]: any) => (
                  <tr key={k}><td className="mono">{k}</td><td className="mono">{fmt.num(f.psi, 3)}</td><td className="mono">{fmt.num(f.mean)}</td><td className="mono">{fmt.num(f.baseline_mean)}</td>
                    <td>{fmt.pct(f.missing_rate)}</td><td>{fmt.pct(f.out_of_range_rate)}</td><td>{f.drifted ? <Badge tone="red">drifted</Badge> : <Badge tone="green">stable</Badge>}</td></tr>))}
              </tbody></table></>}
          </Card>
          <div className="stack">
            <Card title="Prediction drift"><div style={{ fontSize: 28, fontFamily: "var(--font-display)", fontWeight: 600 }}>{fmt.num(drift.prediction_drift_psi, 3)}</div><div className="small muted">PSI of predicted classes vs the training holdout</div></Card>
            <Card title="Online quality" sub="computed only from ground-truth feedback">
              {quality?.available ? <KV items={Object.entries(quality.metrics).map(([k, v]) => [k, <span><b className="mono">{fmt.num(v, 3)}</b> <span className="tiny muted">offline {fmt.num(quality.offline_metrics?.[k], 3)}</span></span>])} />
                : <div className="small muted">{quality?.note}</div>}
              {quality?.available && <div className="tiny muted mt">{quality.labeled} labeled predictions · {quality.note}</div>}
            </Card>
          </div>
        </div>)}
      {tab === "Revisions" && (
        <Card title="Rollout history" sub="immutable; rollback creates a new revision" pad>
          <div className="timeline">{d.revisions.map((r: any) => (
            <div key={r.id} className="item" style={{ ["--c" as any]: r.status === "active" ? "var(--green)" : r.status === "failed" ? "var(--red)" : "var(--border-strong)" }}>
              <div className="row"><b>Revision {r.revision}</b><Badge>{r.status}</Badge>{r.config?.rollback_of && <Badge tone="amber">{`rollback of r${r.config.rollback_of}`}</Badge>}<span className="chip">{r.config?.strategy?.type}</span><span className="spacer" />
                {r.status === "superseded" && <Button size="sm" icon={<History />} onClick={() => act(() => api.post(`deployments/${id}/rollback`, { to_revision: r.revision }), `Restoring revision ${r.revision}`)}>Restore</Button>}</div>
              <div className="small muted">{r.reason} · {fmt.date(r.created_at)}</div>
              <div className="tiny mono muted">model {fmt.digest(r.model_digest)} · image {r.image_digest || "—"} · contract {r.contract_version} · {r.config?.replicas} replica(s)</div>
              {r.error && <div className="small" style={{ color: "var(--red)" }}>{r.error}</div>}
            </div>))}</div>
        </Card>)}
      {tab === "Integrate" && kit && <IntegrationKit kit={kit} depId={d.id} />}
      {tab === "Predictions" && (
        <Card pad={false}><div className="table-wrap"><table className="table"><thead><tr><th>Time</th><th>Request</th><th>Role</th><th>Rev</th><th>Status</th><th>Latency</th><th>Inputs (masked)</th><th>Output</th></tr></thead>
          <tbody>{(preds || []).map((p) => (
            <tr key={p.id}><td className="tiny muted">{fmt.ago(p.ts)}</td><td className="mono tiny">{fmt.short(p.request_id, 18)}</td><td><span className="chip">{p.role}</span></td><td>r{p.revision}</td>
              <td><Badge tone={p.status_code === 200 ? "green" : p.status_code < 500 ? "amber" : "red"}>{String(p.status_code)}</Badge></td><td className="mono small">{fmt.ms(p.latency_ms)}</td>
              <td className="mono tiny trunc" style={{ maxWidth: 280 }}>{JSON.stringify(p.inputs)}</td><td className="mono tiny trunc" style={{ maxWidth: 200 }}>{p.error || JSON.stringify(p.outputs?.prediction ?? p.outputs)}</td></tr>))}</tbody></table></div></Card>)}
      {tab === "Playground" && <Playground d={d} />}
      {tab === "Configuration" && <Config d={d} reload={reload} />}
      {scaleOpen && <ScaleModal d={d} onClose={() => { setScaleOpen(false); reload(); }} />}
      {updateOpen && <UpdateModal d={d} onClose={() => { setUpdateOpen(false); reload(); }} />}
    </>
  );
}

function IntegrationKit({ kit, depId }: { kit: any; depId: string }) {
  const [lang, setLang] = useState("curl");
  return (
    <div className="grid g-main">
      <Card title="Call this model" sub={kit.auth}>
        <div className="row wrap mb">{Object.keys(kit.snippets).map((l) => <Button key={l} size="sm" kind={l === lang ? "primary" : ""} onClick={() => setLang(l)}>{l}</Button>)}</div>
        <CodeBlock code={kit.snippets[lang]} />
        <div className="small muted mt">Request schema (contract {kit.contract_version})</div>
        <CodeBlock code={JSON.stringify(kit.request_schema, null, 2)} />
      </Card>
      <div className="stack">
        <Card title="Endpoints"><KV items={[["Predict", <span className="mono tiny">{kit.endpoint}</span>], ["Health", <span className="mono tiny">{kit.health_url}</span>],
          ["OpenAPI", <a className="mono tiny" href={kit.openapi_url} target="_blank" rel="noreferrer" style={{ color: "var(--brass)" }}>{kit.openapi_url}</a>], ["Deployment ID", <span className="mono tiny">{kit.deployment_id}</span>]]} /></Card>
        <Card title="Error codes"><KV items={Object.entries(kit.errors).map(([k, v]) => [<span className="mono tiny">{k}</span>, <span className="small">{v as string}</span>])} /></Card>
        <Card title="Recommendations"><KV items={Object.entries(kit.recommendations).map(([k, v]) => [k, <span className="small">{String(v)}</span>])} /></Card>
        <Card title="Export manifests" sub="run the same revision anywhere">
          <div className="row wrap">{["kubernetes", "compose", "systemd", "json"].map((f) => <a key={f} className="btn sm" href={`/api/v1/deployments/${depId}/manifests?format=${f}`} target="_blank" rel="noreferrer"><FileCode2 />{f}</a>)}</div>
        </Card>
      </div>
    </div>
  );
}

function Playground({ d }: { d: any }) {
  const ex = d.model_version?.signature?.inputs?.reduce((a: any, f: any) => ({ ...a, [f.name]: f.type === "string" ? "" : 0 }), {});
  const [body, setBody] = useState("");
  const [resp, setResp] = useState<any>(null);
  const [mv] = useFetch<any>(`model-versions/${d.model_version_id}`);
  useEffect(() => { if (mv) setBody(JSON.stringify({ inputs: mv.lineage?.manifest?.input_example || ex }, null, 2)); }, [mv]);
  const send = async () => {
    const t0 = performance.now();
    const r = await fetch(`/inference/v1/deployments/${d.name}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body, credentials: "same-origin" });
    setResp({ status: r.status, ms: performance.now() - t0, headers: Object.fromEntries([...r.headers].filter(([k]) => k.startsWith("x-orrery") || k === "x-request-id")), body: await r.json() });
  };
  return (
    <div className="grid g2">
      <Card title="Request" actions={<Button kind="primary" icon={<Play />} onClick={send}>Send</Button>}><textarea rows={16} value={body} onChange={(e) => setBody(e.target.value)} /></Card>
      <Card title="Response" sub={resp ? `HTTP ${resp.status} · ${resp.ms.toFixed(0)} ms round-trip` : "uses your console session"}>
        {resp ? <><CodeBlock code={JSON.stringify(resp.body, null, 2)} /><div className="mt"><KV items={Object.entries(resp.headers).map(([k, v]) => [<span className="mono tiny">{k}</span>, <span className="mono tiny">{v as string}</span>])} /></div></> : <Empty title="Send a request to see the response" />}
      </Card>
    </div>
  );
}

function Config({ d, reload }: { d: any; reload: () => void }) {
  const { toast } = useApp();
  const [auto, setAuto] = useState(JSON.stringify(d.autoscaling?.enabled ? d.autoscaling : { enabled: true, min_replicas: 1, max_replicas: 4, target_rps_per_replica: 20, target_p95_latency_ms: 250, scale_up_cooldown_s: 60, scale_down_cooldown_s: 300 }, null, 2));
  const [res, setRes] = useState(JSON.stringify(d.resources || {}, null, 2));
  const [policy, setPolicy] = useState(JSON.stringify(d.serving?.auto_rollback || { enabled: true, max_error_rate: 0.05, max_p95_ms: 500, window_s: 300, min_requests: 20, within_s: 3600 }, null, 2));
  return (
    <div className="grid g2">
      <Card title="Autoscaling policy" sub="horizontal: replicas follow request rate & latency within min/max; Kubernetes deployments use an HPA"
        actions={<Button size="sm" kind="primary" onClick={async () => { try { await api.put(`deployments/${d.id}/autoscaling`, JSON.parse(auto)); toast("Autoscaling saved"); reload(); } catch (e: any) { toast(e.message, "err"); } }}>Save</Button>}>
        <textarea rows={12} value={auto} onChange={(e) => setAuto(e.target.value)} /></Card>
      <Card title="Resources" sub="vertical scaling — rolls out as a new revision (restart)"
        actions={<Button size="sm" onClick={async () => { try { await api.post(`deployments/${d.id}/resources`, { resources: JSON.parse(res) }); toast("Resize rolling out"); reload(); } catch (e: any) { toast(e.message, "err"); } }}>Apply</Button>}>
        <textarea rows={6} value={res} onChange={(e) => setRes(e.target.value)} />
        <div className="mt"><KV items={[["Serving", <span className="mono tiny">{JSON.stringify({ ...d.serving, auto_rollback: undefined })}</span>], ["Auth required", String(d.auth_required)], ["Contract", d.contract?.contract_version], ["Created", fmt.date(d.created_at)]]} /></div>
      </Card>
      <Card title="Automatic rollback policy" sub="if a newly rolled-out revision breaches these limits within `within_s`, Orrery rolls back to the previous healthy revision"
        actions={<Button size="sm" kind="primary" onClick={async () => { try { await api.put(`deployments/${d.id}/rollout-policy`, { auto_rollback: JSON.parse(policy) }); toast("Rollback policy saved"); reload(); } catch (e: any) { toast(e.message, "err"); } }}>Save</Button>}>
        <textarea rows={9} value={policy} onChange={(e) => setPolicy(e.target.value)} />
        <div className="small muted mt">Status: {d.serving?.auto_rollback?.enabled ? <Badge tone="green">armed</Badge> : <Badge>off</Badge>}</div>
      </Card>
    </div>
  );
}

function CanaryAnalysis({ d }: { d: any }) {
  const [a] = useFetch<any>(`deployments/${d.id}/canary-analysis`, 5000);
  const r = a?.result;
  if (!r) return null;
  const cfg = a.config || {};
  const tone = r.verdict === "fail" ? "red" : r.verdict === "pass" ? "green" : r.verdict === "healthy" ? "blue" : "";
  return (
    <div className="card card-pad mb">
      <div className="row wrap"><b>Automatic canary analysis</b><Badge tone={tone} pulse={r.verdict === "observing" || r.verdict === "healthy"}>{r.verdict}</Badge>
        <span className="small muted">baked {Math.round(r.elapsed_s / 60)} / {Math.round((cfg.bake_s ?? 900) / 60)} min · needs ≥ {cfg.min_requests} canary requests ·
          aborts if error rate +{((cfg.max_error_rate_delta ?? 0.02) * 100).toFixed(1)} pts or p95 × {cfg.max_p95_ratio}</span></div>
      <table className="table mt"><thead><tr><th></th><th>Requests</th><th>Error rate</th><th>p95</th></tr></thead><tbody>
        {["canary", "baseline"].map((k) => <tr key={k}><td><Badge tone={k === "canary" ? "blue" : "brass"}>{k}</Badge></td><td>{r[k].requests}</td><td>{fmt.pct(r[k].error_rate, 2)}</td><td>{fmt.ms(r[k].p95_latency_ms)}</td></tr>)}
      </tbody></table>
      {r.reasons?.length > 0 && <div className="small" style={{ color: "var(--red)" }}>{r.reasons.join(" · ")}</div>}
    </div>
  );
}

function ScaleModal({ d, onClose }: { d: any; onClose: () => void }) {
  const { toast } = useApp();
  const [n, setN] = useState(d.replicas);
  const [reason, setReason] = useState("");
  return (
    <Modal title={`Scale ${d.name}`} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={async () => { try { await api.post(`deployments/${d.id}/scale`, { replicas: Number(n), reason }); toast(`Scaling to ${n}`); onClose(); } catch (e: any) { toast(e.message, "err"); } }}>Apply</Button></>}>
      <Field label={`Replicas: ${n}`}><input type="range" min={0} max={10} value={n} onChange={(e) => setN(Number(e.target.value))} /></Field>
      <Field label="Reason" hint="recorded in the audit trail"><input className="input" value={reason} onChange={(e) => setReason(e.target.value)} /></Field>
    </Modal>
  );
}

function UpdateModal({ d, onClose }: { d: any; onClose: () => void }) {
  const { toast } = useApp();
  const [versions] = useFetch<any[]>(`models/${d.model.id}/versions`);
  const [mv, setMv] = useState("");
  const [strategy, setStrategy] = useState("rolling");
  const [weight, setWeight] = useState(10);
  const [skip, setSkip] = useState(false);
  const [auto, setAuto] = useState(true);
  const [bake, setBake] = useState(15);
  const [minReq, setMinReq] = useState(50);
  return (
    <Modal title={`Roll out a new version to ${d.name}`} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={async () => {
      try {
        await api.post(`deployments/${d.id}/update`, { model_version_id: mv || versions?.[0]?.id, strategy, canary_weight: weight, skip_quality_gates: skip,
          reason: skip ? "console override" : null, analysis: strategy === "canary" && auto ? { bake_s: bake * 60, min_requests: minReq } : null });
        toast("Rollout started"); onClose();
      }
      catch (e: any) { toast(e.message, "err"); } }}>Start rollout</Button></>}>
      <Field label="Model version"><select value={mv} onChange={(e) => setMv(e.target.value)}>{(versions || []).map((v) => <option key={v.id} value={v.id}>v{v.version} · {v.stage}</option>)}</select></Field>
      <Field label="Strategy"><select value={strategy} onChange={(e) => setStrategy(e.target.value)}><option value="rolling">rolling (start new, verify, retire old)</option><option value="blue_green">blue/green</option><option value="canary">canary (split live traffic)</option></select></Field>
      {strategy === "canary" && <Field label={`Canary weight: ${weight}%`}><input type="range" min={1} max={50} value={weight} onChange={(e) => setWeight(Number(e.target.value))} /></Field>}
      {strategy === "canary" && <label className="check"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Automatic canary analysis: abort on error/latency regressions, promote when healthy</label>}
      {strategy === "canary" && auto && <div className="grid g2">
        <Field label={`Bake time: ${bake} min`}><input type="range" min={1} max={240} value={bake} onChange={(e) => setBake(Number(e.target.value))} /></Field>
        <Field label="Minimum canary requests"><input className="input" type="number" value={minReq} onChange={(e) => setMinReq(Number(e.target.value))} /></Field></div>}
      <label className="check"><input type="checkbox" checked={skip} onChange={(e) => setSkip(e.target.checked)} /> Override quality gates (audited)</label>
    </Modal>
  );
}
