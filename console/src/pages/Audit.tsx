import { Download, ShieldAlert, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { Badge, Button, Card, CodeBlock, Empty, Modal, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export default function Audit() {
  const { project } = useApp();
  const [q, setQ] = useState("");
  const [scope, setScope] = useState("project");
  const [events] = useFetch<any[]>(`audit-events?limit=200${q ? `&q=${encodeURIComponent(q)}` : ""}${scope === "project" && project ? `&project_id=${project.id}` : ""}`, 8000);
  const [verify, , reverify] = useFetch<any>("audit-events/verify");
  const [sel, setSel] = useState<any>(null);
  return (
    <>
      <PageHead title="Audit Logs" sub="Append-only and hash-chained: every event's SHA-256 covers its predecessor, so any alteration, deletion or reordering is detectable."
        actions={<>
          {verify && (verify.valid ? <Badge tone="green">{`chain verified · ${verify.checked} events`}</Badge> : <Badge tone="red">{`chain broken at #${verify.broken_at_seq}`}</Badge>)}
          <Button icon={verify?.valid ? <ShieldCheck /> : <ShieldAlert />} onClick={reverify}>Verify</Button>
          <a className="btn" href="/api/v1/audit-events/export?fmt=jsonl"><Download />SIEM export</a>
        </>} />
      <div className="row mb">
        <input className="input" style={{ maxWidth: 360 }} placeholder="Search action, actor or resource…" value={q} onChange={(e) => setQ(e.target.value)} />
        <select style={{ width: 180 }} value={scope} onChange={(e) => setScope(e.target.value)}><option value="project">this project</option><option value="all">all my projects</option></select>
      </div>
      <Card pad={false}>{!events?.length ? <Empty title="No events" /> :
        <div className="table-wrap"><table className="table"><thead><tr><th>#</th><th>Time (UTC)</th><th>Actor</th><th>Action</th><th>Resource</th><th>Result</th><th>Correlation</th><th>Hash</th></tr></thead>
          <tbody>{events.map((e) => (
            <tr key={e.id} className="click" onClick={() => setSel(e)}><td className="mono small muted">{e.seq}</td><td className="small">{fmt.date(e.ts)}</td>
              <td><div className="small">{e.actor_name || "—"}</div><div className="tiny muted">{e.actor_type}{e.ip ? ` · ${e.ip}` : ""}</div></td>
              <td><span className="chip">{e.action}</span>{e.reason && <div className="tiny muted trunc" style={{ maxWidth: 220 }}>“{e.reason}”</div>}</td>
              <td className="small"><span className="muted">{e.resource_type}</span> <span className="mono tiny">{fmt.short(e.resource_id, 18)}</span></td>
              <td><Badge>{e.result}</Badge></td><td className="mono tiny muted">{fmt.short(e.correlation_id, 10)}</td><td className="mono tiny muted">{e.hash.slice(0, 10)}</td></tr>))}</tbody></table></div>}</Card>
      {sel && <Modal wide title={`Event #${sel.seq} · ${sel.action}`} onClose={() => setSel(null)}><CodeBlock code={JSON.stringify(sel, null, 2)} /></Modal>}
    </>
  );
}
