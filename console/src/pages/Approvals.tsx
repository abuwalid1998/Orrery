// Four-eyes approvals: sensitive actions wait here for a second person.
import { Check, ClipboardCheck, X } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const TONE: Record<string, string> = { pending: "amber", approved: "green", rejected: "red", failed: "red", cancelled: "", expired: "" };
const KIND: Record<string, string> = { model_stage: "Production promotion", deployment_create: "New deployment",
  deployment_update: "Deployment rollout", kb_activate: "Knowledge-base override" };

export function Approvals() {
  const [tab, setTab] = useState("To decide");
  const [rows, , reload] = useFetch<any[]>(tab === "My requests" ? "approvals?mine=true" : tab === "To decide" ? "approvals?status=pending" : "approvals", 5000);
  const list = tab === "To decide" ? (rows || []).filter((a) => a.can_decide) : rows || [];
  const nav = useNavigate();
  return (
    <>
      <PageHead title="Approvals" sub="Four-eyes control: under a project's approval policy, production promotions, quality-gate overrides, knowledge-base overrides and changes to protected environments wait for a second person. The requester can never approve their own request." />
      <Tabs tabs={["To decide", "My requests", "All"]} active={tab} onChange={setTab} />
      <Card pad={false}>
        {!list.length ? <Empty title={tab === "To decide" ? "Nothing waiting for you" : "No requests"} icon={<ClipboardCheck />}>
          Turn approvals on per project in <Link to="/settings">Settings → Members &amp; roles</Link>.</Empty> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Request</th><th>Project</th><th>Requested by</th><th>Reason</th><th>Status</th><th>When</th><th /></tr></thead>
            <tbody>{list.map((a) => (
              <tr key={a.id} className="click" onClick={() => nav(`/approvals/${a.id}`)}>
                <td><b>{a.summary}</b><div className="tiny muted">{KIND[a.kind] || a.kind}</div></td>
                <td className="small">{a.project_name}</td><td className="small">{a.requested_by_name}</td>
                <td className="small trunc" style={{ maxWidth: 240 }}>{a.reason || "—"}</td>
                <td><Badge tone={TONE[a.status]} pulse={a.status === "pending"}>{a.status}</Badge>{a.decided_by_name && <div className="tiny muted">by {a.decided_by_name}</div>}</td>
                <td className="tiny muted">{fmt.ago(a.created_at)}</td>
                <td className="right">{a.can_decide && <Decide a={a} onDone={reload} compact />}</td></tr>))}</tbody></table></div>}
      </Card>
    </>
  );
}

function Decide({ a, onDone, compact }: { a: any; onDone: () => void; compact?: boolean }) {
  const { toast } = useApp();
  const [note, setNote] = useState("");
  const act = async (verb: "approve" | "reject", e?: React.MouseEvent) => {
    e?.stopPropagation();
    if (verb === "reject" && compact) { const n = prompt("Reason for rejecting (shared with the requester):"); if (n === null) return; return send(verb, n); }
    return send(verb, note);
  };
  const send = async (verb: "approve" | "reject", n: string) => {
    try {
      const r = await api.post(`approvals/${a.id}/${verb}`, { note: n || null });
      toast(r.status === "failed" ? `Approved, but the action failed: ${r.error}` : verb === "approve" ? "Approved and applied" : "Rejected", r.status === "failed" ? "err" : "ok");
      onDone();
    } catch (err: any) { toast(err.message, "err"); }
  };
  if (compact) return <div className="row" style={{ justifyContent: "flex-end" }}>
    <Button size="sm" kind="primary" icon={<Check />} onClick={(e) => act("approve", e)}>Approve</Button>
    <Button size="sm" icon={<X />} onClick={(e) => act("reject", e)}>Reject</Button></div>;
  return (
    <div className="stack">
      <Field label="Note" hint="recorded in the audit trail"><textarea rows={3} value={note} onChange={(e) => setNote(e.target.value)} /></Field>
      <div className="row"><Button kind="primary" icon={<Check />} onClick={() => act("approve")}>Approve and apply</Button><Button icon={<X />} onClick={() => act("reject")}>Reject</Button></div>
    </div>);
}

export function ApprovalDetail() {
  const { id } = useParams();
  const { user, toast } = useApp();
  const [a, , reload] = useFetch<any>(`approvals/${id}`, 4000);
  if (!a) return null;
  return (
    <>
      <PageHead crumbs={<><Link to="/approvals">Approvals</Link> / {a.id}</>} title={<>{a.summary} <Badge tone={TONE[a.status]} pulse={a.status === "pending"}>{a.status}</Badge></>}
        sub={KIND[a.kind] || a.kind} />
      <div className="grid g-main">
        <div className="stack">
          <Card title="Request">
            <KV items={[["Requested by", a.requested_by_name], ["When", fmt.date(a.created_at)], ["Reason", a.reason || "—"],
              ["Expires", a.status === "pending" ? fmt.date(a.expires_at) : "—"], ["Resource", <span className="mono tiny">{a.resource_type}:{a.resource_id}</span>]]} />
          </Card>
          <Card title="What will happen" sub="the exact parameters that run on approval"><CodeBlock code={JSON.stringify(a.payload, null, 2)} /></Card>
          {(a.result && Object.keys(a.result).length > 0) && <Card title="Result"><CodeBlock code={JSON.stringify(a.result, null, 2)} /></Card>}
          {a.error && <Card title="Execution failed"><div className="small" style={{ color: "var(--red)" }}>{a.error}</div></Card>}
        </div>
        <div className="stack">
          {a.can_decide ? <Card title="Your decision"><Decide a={a} onDone={reload} /></Card> :
            <Card title="Decision">
              {a.status === "pending" ? <div className="small muted">{a.requested_by === user?.id ? "Waiting for an approver. You cannot approve your own request (four-eyes rule)." : "You don't have the approver role in this project."}</div> :
                <KV items={[["Decided by", a.decided_by_name || "—"], ["When", fmt.date(a.decided_at)], ["Note", a.decision_note || "—"]]} />}
              {a.status === "pending" && a.requested_by === user?.id && <div className="mt"><Button onClick={async () => { try { await api.post(`approvals/${a.id}/cancel`); toast("Request cancelled"); reload(); } catch (e: any) { toast(e.message, "err"); } }}>Cancel request</Button></div>}
            </Card>}
        </div>
      </div>
    </>
  );
}
