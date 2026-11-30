import { BellRing, Plus, Siren } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, Empty, Field, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const METRICS = ["error_rate", "client_error_rate", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms", "request_rate", "drift_psi_max", "prediction_drift_psi", "availability", "cpu_percent", "memory_mb"];

export default function Alerts() {
  const { project, toast } = useApp();
  const [tab, setTab] = useState("Alerts");
  const [status, setStatus] = useState("");
  const [alerts, , reloadA] = useFetch<any[]>(project ? `alerts?project_id=${project.id}${status ? `&status=${status}` : ""}` : null, 5000);
  const [rules, , reloadR] = useFetch<any[]>(project ? `alert-rules?project_id=${project.id}` : null);
  const [channels, , reloadC] = useFetch<any[]>(project ? `notification-channels?project_id=${project.id}` : null);
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null);
  const [ruleOpen, setRuleOpen] = useState(false);
  const [chOpen, setChOpen] = useState(false);
  const [r, setR] = useState<any>({ name: "p95 latency SLO", metric: "p95_latency_ms", op: ">", threshold: 250, window_s: 300, severity: "warning", deployment_id: "", channel_ids: [] });
  const [c, setC] = useState<any>({ name: "", type: "webhook", url: "", to: "", secret_ref: "" });
  const act = async (id: string, a: string) => { try { await api.post(`alerts/${id}/${a}`, {}); reloadA(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <>
      <PageHead title="Alerts & Notifications" sub="Threshold rules on service, resource, drift and availability metrics. Deduplicated, with cooldowns; delivered in-platform and to email, webhooks, Slack or Teams." />
      <Tabs tabs={["Alerts", "Rules", "Channels"]} active={tab} onChange={setTab} />
      {tab === "Alerts" && (
        <Card pad={false} actions={<select style={{ width: 160 }} value={status} onChange={(e) => setStatus(e.target.value)}><option value="">all</option><option>open</option><option>acknowledged</option><option>resolved</option></select>} title="History">
          {!alerts?.length ? <Empty title="No alerts" icon={<Siren />}>Everything is in orbit.</Empty> :
            <table className="table"><thead><tr><th>Severity</th><th>Alert</th><th>Value</th><th>Seen</th><th>Status</th><th></th></tr></thead><tbody>{alerts.map((a) => (
              <tr key={a.id}><td><Badge>{a.severity}</Badge></td><td><b className="small">{a.title}</b><div className="tiny muted">{a.message}</div></td><td className="mono small">{fmt.num(a.value, 3)}</td>
                <td className="tiny muted">{a.occurrences}× · last {fmt.ago(a.last_seen_at)}</td><td><Badge>{a.status}</Badge></td>
                <td className="right">{a.status === "open" && <Button size="sm" onClick={() => act(a.id, "acknowledge")}>Acknowledge</Button>} {a.status !== "resolved" && <Button size="sm" onClick={() => act(a.id, "resolve")}>Resolve</Button>}</td></tr>))}</tbody></table>}
        </Card>)}
      {tab === "Rules" && (
        <Card pad={false} title="Alert rules" actions={<Button kind="primary" icon={<Plus />} onClick={() => setRuleOpen(true)}>New rule</Button>}>
          {!rules?.length ? <Empty title="No rules" /> : <table className="table"><thead><tr><th>Rule</th><th>Condition</th><th>Scope</th><th>Window</th><th>Severity</th><th>Enabled</th></tr></thead><tbody>{rules.map((x) => (
            <tr key={x.id}><td><b>{x.name}</b></td><td className="mono small">{x.metric} {x.op} {x.threshold}</td><td className="small">{deps?.find((d) => d.id === x.deployment_id)?.name || "all deployments"}</td>
              <td className="small">{x.window_s}s · min {x.min_samples}</td><td><Badge>{x.severity}</Badge></td>
              <td><input type="checkbox" checked={x.enabled} onChange={async (e) => { await api.patch(`alert-rules/${x.id}`, { enabled: e.target.checked }); reloadR(); }} /></td></tr>))}</tbody></table>}
        </Card>)}
      {tab === "Channels" && (
        <Card pad={false} title="Notification channels" actions={<Button kind="primary" icon={<Plus />} onClick={() => setChOpen(true)}>New channel</Button>}>
          {!channels?.length ? <Empty title="In-platform notifications only" icon={<BellRing />}>Add email, webhook, Slack or Teams channels.</Empty> : <table className="table"><tbody>{channels.map((x) => (
            <tr key={x.id}><td><b>{x.name}</b></td><td><span className="chip">{x.type}</span></td><td className="mono tiny">{x.config.url || (x.config.to || []).join(", ") || x.secret_ref}</td>
              <td className="right"><Button size="sm" onClick={async () => { const res = await api.post(`notification-channels/${x.id}/test`); toast(res.delivered ? "Test delivered" : `Failed: ${res.error}`, res.delivered ? "ok" : "err"); }}>Send test</Button></td></tr>))}</tbody></table>}
        </Card>)}
      {ruleOpen && (
        <Modal title="New alert rule" onClose={() => setRuleOpen(false)} footer={<><Button onClick={() => setRuleOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => {
          try { await api.post("alert-rules", { ...r, project_id: project.id, threshold: Number(r.threshold), window_s: Number(r.window_s), deployment_id: r.deployment_id || null }); setRuleOpen(false); reloadR(); toast("Rule created"); } catch (e: any) { toast(e.message, "err"); } }}>Create</Button></>}>
          <Field label="Name"><input className="input" value={r.name} onChange={(e) => setR({ ...r, name: e.target.value })} /></Field>
          <div className="grid g3">
            <Field label="Metric"><select value={r.metric} onChange={(e) => setR({ ...r, metric: e.target.value })}>{METRICS.map((m) => <option key={m}>{m}</option>)}</select></Field>
            <Field label="Operator"><select value={r.op} onChange={(e) => setR({ ...r, op: e.target.value })}>{[">", ">=", "<", "<="].map((o) => <option key={o}>{o}</option>)}</select></Field>
            <Field label="Threshold"><input className="input" type="number" value={r.threshold} onChange={(e) => setR({ ...r, threshold: e.target.value })} /></Field>
          </div>
          <div className="grid g3">
            <Field label="Deployment"><select value={r.deployment_id} onChange={(e) => setR({ ...r, deployment_id: e.target.value })}><option value="">all</option>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>
            <Field label="Window (s)"><input className="input" type="number" value={r.window_s} onChange={(e) => setR({ ...r, window_s: e.target.value })} /></Field>
            <Field label="Severity"><select value={r.severity} onChange={(e) => setR({ ...r, severity: e.target.value })}><option>info</option><option>warning</option><option>critical</option></select></Field>
          </div>
          {(channels || []).length > 0 && <Field label="Route to channels">{channels!.map((ch) => <label key={ch.id} className="check"><input type="checkbox" checked={r.channel_ids.includes(ch.id)} onChange={(e) => setR({ ...r, channel_ids: e.target.checked ? [...r.channel_ids, ch.id] : r.channel_ids.filter((x: string) => x !== ch.id) })} />{ch.name}</label>)}</Field>}
        </Modal>)}
      {chOpen && (
        <Modal title="New notification channel" onClose={() => setChOpen(false)} footer={<><Button onClick={() => setChOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => {
          try { await api.post("notification-channels", { project_id: project.id, name: c.name, type: c.type, secret_ref: c.secret_ref || null,
            config: c.type === "email" ? { to: c.to.split(",").map((s: string) => s.trim()) } : c.url ? { url: c.url } : {} }); setChOpen(false); reloadC(); toast("Channel added"); } catch (e: any) { toast(e.message, "err"); } }}>Add</Button></>}>
          <Field label="Name"><input className="input" value={c.name} onChange={(e) => setC({ ...c, name: e.target.value })} /></Field>
          <Field label="Type"><select value={c.type} onChange={(e) => setC({ ...c, type: e.target.value })}><option>webhook</option><option>email</option><option>slack</option><option>teams</option></select></Field>
          {c.type === "email" ? <Field label="Recipients"><input className="input" value={c.to} onChange={(e) => setC({ ...c, to: e.target.value })} placeholder="ml-oncall@example.org" /></Field>
            : <Field label="URL" hint={c.type !== "webhook" ? "or store the incoming-webhook URL as a secret below" : undefined}><input className="input" value={c.url} onChange={(e) => setC({ ...c, url: e.target.value })} /></Field>}
          <Field label="Secret reference" hint="secret://name — bearer token or Slack/Teams URL"><input className="input" value={c.secret_ref} onChange={(e) => setC({ ...c, secret_ref: e.target.value })} /></Field>
        </Modal>)}
    </>
  );
}
