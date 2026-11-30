import { ClipboardCheck, Cpu, Plus, Server } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { ReadinessModal } from "../components/Preflight";
import { Badge, Button, Card, CodeBlock, Empty, Field, Modal, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export default function Environments() {
  const { toast } = useApp();
  const [envs, , reload] = useFetch<any[]>("environments", 5000);
  const [jobs] = useFetch<any[]>("jobs?limit=30", 4000);
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({ name: "", type: "remote", description: "", max_replicas: "" });
  const [created, setCreated] = useState<any>(null);
  const [checking, setChecking] = useState<any>(null);
  const create = async () => {
    try {
      const e = await api.post("environments", { name: f.name, type: f.type, description: f.description, quota: f.max_replicas ? { max_replicas: Number(f.max_replicas) } : {} });
      setCreated(e); setOpen(false); reload();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead title="Environments" sub="Registered execution targets. Agents connect outbound only — remote servers never need to expose a port to the internet."
        actions={<Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>Register environment</Button>} />
      <div className="grid g2">{(envs || []).map((e) => (
        <Card key={e.id} title={<span className="row"><Server size={17} color="var(--brass)" />{e.name}</span>} sub={e.description || e.type}
          actions={<><span className="chip">{e.type}</span><Badge>{e.status}</Badge><Button size="sm" icon={<ClipboardCheck />} onClick={() => setChecking(e)}>Check readiness</Button></>}>
          <div className="row wrap small mb">
            <span className="muted">adapters</span>{(e.capabilities?.adapters || []).map((a: string) => <span key={a} className="chip">{a}</span>)}
            <span className="muted">· {e.active_deployments} deployments · {e.queued_jobs} queued</span>
            {e.quota?.max_replicas && <span className="chip">quota {e.quota.max_replicas} replicas</span>}
          </div>
          {e.capabilities?.frameworks && <div className="row wrap tiny mb"><span className="muted">frameworks</span>{Object.entries(e.capabilities.frameworks).filter(([, v]) => v).map(([k, v]) => <span key={k} className="chip">{k} {String(v)}</span>)}</div>}
          {e.agents.length === 0 ? <div className="small muted">No agent connected yet.</div> :
            <table className="table"><tbody>{e.agents.map((a: any) => (
              <tr key={a.id}><td><div style={{ fontWeight: 600 }}>{a.name}</div><div className="tiny muted">{a.hostname} · v{a.version || "?"}</div></td>
                <td className="small">{a.capabilities?.cpu_count ? <><Cpu size={12} /> {a.capabilities.cpu_count} CPU · {a.capabilities.memory_gb} GB</> : "—"}{a.capabilities?.gpus?.length ? ` · ${a.capabilities.gpus.length} GPU` : ""}</td>
                <td className="tiny muted">♥ {fmt.ago(a.heartbeat_at)}</td><td className="right"><Badge>{a.status}</Badge></td>
                <td className="right">{a.status !== "revoked" && <Button size="sm" kind="danger" onClick={async () => { await api.post(`agents/${a.id}/revoke`); reload(); toast("Agent revoked"); }}>Revoke</Button>}</td></tr>))}</tbody></table>}
        </Card>))}</div>
      <Card title="Job queue" sub="durable, lease-based; survives control-plane restarts" className="mt" pad={false}>
        {!jobs?.length ? <Empty title="No jobs" /> : <div className="table-wrap"><table className="table"><thead><tr><th>Job</th><th>Kind</th><th>Status</th><th>Attempts</th><th>Agent</th><th>Created</th><th>Error</th></tr></thead>
          <tbody>{jobs.map((j) => (
            <tr key={j.id}><td className="mono small">{j.id}</td><td><span className="chip">{j.kind}</span></td><td><Badge>{j.status}</Badge></td><td>{j.attempts}/{j.max_attempts}</td>
              <td className="mono tiny">{fmt.short(j.agent_id, 14)}</td><td className="tiny muted">{fmt.ago(j.created_at)}</td><td className="small trunc" style={{ maxWidth: 300, color: "var(--red)" }}>{j.error}</td></tr>))}</tbody></table></div>}
      </Card>
      {open && (
        <Modal title="Register execution environment" onClose={() => setOpen(false)} footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button kind="primary" onClick={create} disabled={!f.name}>Create & get enrollment token</Button></>}>
          <Field label="Name"><input className="input" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} placeholder="gpu-server-01" /></Field>
          <Field label="Type"><select value={f.type} onChange={(e) => setF({ ...f, type: e.target.value })}>{["remote", "docker", "kubernetes", "external", "local"].map((t) => <option key={t}>{t}</option>)}</select></Field>
          <Field label="Description"><input className="input" value={f.description} onChange={(e) => setF({ ...f, description: e.target.value })} /></Field>
          <Field label="Replica quota" hint="optional capacity guard"><input className="input" type="number" value={f.max_replicas} onChange={(e) => setF({ ...f, max_replicas: e.target.value })} /></Field>
        </Modal>
      )}
      {checking && <ReadinessModal env={checking} onClose={() => setChecking(null)} />}
      {created && (
        <Modal wide title={`Connect an agent to ${created.name}`} onClose={() => setCreated(null)} footer={<Button kind="primary" onClick={() => setCreated(null)}>Done</Button>}>
          <div className="small">The enrollment token is shown <b>once</b>. Run one of these on the target machine — the agent dials out to this control plane:</div>
          <div className="small muted">pip</div><CodeBlock code={created.install.replace("<CONTROL_PLANE_URL>", window.location.origin)} />
          <div className="small muted">docker</div><CodeBlock code={created.docker.replace("<CONTROL_PLANE_URL>", window.location.origin)} />
        </Modal>
      )}
    </>
  );
}
