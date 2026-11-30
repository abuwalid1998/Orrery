import { KeyRound, Plus, UserPlus } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, CodeBlock, Empty, Field, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export default function SettingsPage() {
  const { project, toast } = useApp();
  const [tab, setTab] = useState("API keys");
  const [keys, , reloadK] = useFetch<any[]>("api-keys");
  const [sessions, , reloadS] = useFetch<any[]>("auth/sessions");
  const [users, , reloadU] = useFetch<any[]>("users");
  const [secrets, , reloadSec] = useFetch<any[]>(project ? `secrets?project_id=${project.id}` : null);
  const [newKey, setNewKey] = useState<any>(null);
  const [keyForm, setKeyForm] = useState({ name: "", scopes: "inference", projectOnly: true, expires: "90" });
  const [keyOpen, setKeyOpen] = useState(false);
  const [userOpen, setUserOpen] = useState(false);
  const [u, setU] = useState({ username: "", password: "", display_name: "" });
  const [secOpen, setSecOpen] = useState(false);
  const [sec, setSec] = useState({ name: "", value: "" });
  const [pw, setPw] = useState({ current_password: "", new_password: "" });
  return (
    <>
      <PageHead title="Settings" sub="Credentials for people and workloads are separate: humans sign in with sessions, applications use scoped, rotatable API keys." />
      <Tabs tabs={["API keys", "Secrets", "Users", "Sessions", "Password"]} active={tab} onChange={setTab} />
      {tab === "API keys" && (
        <Card pad={false} title="API keys" actions={<Button kind="primary" icon={<Plus />} onClick={() => setKeyOpen(true)}>Create key</Button>}>
          {!keys?.length ? <Empty title="No API keys" icon={<KeyRound />}>Create a key with the <span className="chip">inference</span> scope for applications.</Empty> :
            <table className="table"><thead><tr><th>Name</th><th>Prefix</th><th>Scopes</th><th>Project</th><th>Last used</th><th>Expires</th><th>Status</th><th></th></tr></thead><tbody>{keys.map((k) => (
              <tr key={k.id}><td><b>{k.name}</b></td><td className="mono small">{k.prefix}…</td><td>{k.scopes.map((s: string) => <span key={s} className="chip">{s}</span>)}</td>
                <td className="tiny mono">{k.project_id || "all"}</td><td className="tiny muted">{fmt.ago(k.last_used_at)}</td><td className="tiny">{k.expires_at ? fmt.date(k.expires_at) : "never"}</td>
                <td><Badge>{k.revoked_at ? "revoked" : k.expires_at && new Date(k.expires_at) < new Date() ? "expired" : "active"}</Badge></td>
                <td className="right">{!k.revoked_at && <><Button size="sm" onClick={async () => { setNewKey(await api.post(`api-keys/${k.id}/rotate`)); reloadK(); }}>Rotate</Button>{" "}
                  <Button size="sm" kind="danger" onClick={async () => { await api.del(`api-keys/${k.id}`); reloadK(); toast("Key revoked"); }}>Revoke</Button></>}</td></tr>))}</tbody></table>}
        </Card>)}
      {tab === "Secrets" && (
        <Card pad={false} title="Project secrets" sub="encrypted at rest (or stored in Vault); values are never returned" actions={<Button kind="primary" icon={<Plus />} onClick={() => setSecOpen(true)}>Add secret</Button>}>
          {!secrets?.length ? <Empty title="No secrets" /> : <table className="table"><tbody>{secrets.map((s) => (
            <tr key={s.name}><td className="mono">{s.ref}</td><td className="tiny muted">updated {fmt.ago(s.updated_at)}</td>
              <td className="right"><Button size="sm" kind="danger" onClick={async () => { await api.del(`secrets/${s.name}?project_id=${project.id}`); reloadSec(); }}>Delete</Button></td></tr>))}</tbody></table>}
        </Card>)}
      {tab === "Users" && (
        <Card pad={false} title="Users" sub="single role (ML engineer) in this release; the model is RBAC-ready" actions={<Button kind="primary" icon={<UserPlus />} onClick={() => setUserOpen(true)}>Add user</Button>}>
          <table className="table"><tbody>{(users || []).map((x) => <tr key={x.id}><td><b>{x.username}</b><div className="tiny muted">{x.display_name}</div></td><td><Badge>{x.status}</Badge></td><td className="tiny muted">joined {fmt.ago(x.created_at)}</td></tr>)}</tbody></table>
        </Card>)}
      {tab === "Sessions" && (
        <Card pad={false} title="Your sessions">
          <table className="table"><tbody>{(sessions || []).map((s) => (
            <tr key={s.id}><td className="mono tiny">{s.id}</td><td className="small">{s.ip}</td><td className="tiny muted trunc" style={{ maxWidth: 260 }}>{s.user_agent}</td><td className="tiny">{fmt.ago(s.created_at)}</td>
              <td>{s.current ? <Badge tone="brass">this session</Badge> : s.revoked_at ? <Badge>revoked</Badge> : <Badge tone="green">active</Badge>}</td>
              <td className="right">{!s.current && !s.revoked_at && <Button size="sm" kind="danger" onClick={async () => { await api.del(`auth/sessions/${s.id}`); reloadS(); }}>Revoke</Button>}</td></tr>))}</tbody></table>
        </Card>)}
      {tab === "Password" && (
        <Card title="Change password" sub="other sessions are revoked on change">
          <div className="stack" style={{ maxWidth: 380 }}>
            <Field label="Current password"><input className="input" type="password" value={pw.current_password} onChange={(e) => setPw({ ...pw, current_password: e.target.value })} /></Field>
            <Field label="New password" hint="min 8 characters"><input className="input" type="password" value={pw.new_password} onChange={(e) => setPw({ ...pw, new_password: e.target.value })} /></Field>
            <Button kind="primary" onClick={async () => { try { await api.post("auth/password", pw); toast("Password changed"); setPw({ current_password: "", new_password: "" }); } catch (e: any) { toast(e.message, "err"); } }}>Update password</Button>
          </div>
        </Card>)}
      {keyOpen && (
        <Modal title="Create API key" onClose={() => setKeyOpen(false)} footer={<><Button onClick={() => setKeyOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => {
          try { setNewKey(await api.post("api-keys", { name: keyForm.name, scopes: keyForm.scopes.split(","), project_id: keyForm.projectOnly ? project?.id : null, expires_in_days: keyForm.expires ? Number(keyForm.expires) : null })); setKeyOpen(false); reloadK(); } catch (e: any) { toast(e.message, "err"); } }}>Create</Button></>}>
          <Field label="Name"><input className="input" value={keyForm.name} onChange={(e) => setKeyForm({ ...keyForm, name: e.target.value })} placeholder="loan-origination-service" /></Field>
          <Field label="Scopes"><select value={keyForm.scopes} onChange={(e) => setKeyForm({ ...keyForm, scopes: e.target.value })}><option value="inference">inference</option><option value="inference,management">inference + management (CI/CD)</option></select></Field>
          <Field label="Expires"><select value={keyForm.expires} onChange={(e) => setKeyForm({ ...keyForm, expires: e.target.value })}>
            <option value="30">in 30 days</option><option value="90">in 90 days (recommended)</option><option value="365">in 1 year</option><option value="">never</option></select></Field>
          <label className="check"><input type="checkbox" checked={keyForm.projectOnly} onChange={(e) => setKeyForm({ ...keyForm, projectOnly: e.target.checked })} /> Restrict to project {project?.name}</label>
        </Modal>)}
      {newKey && <Modal title="Your new API key" onClose={() => setNewKey(null)} footer={<Button kind="primary" onClick={() => setNewKey(null)}>I stored it safely</Button>}>
        <div className="small" style={{ color: "var(--amber)" }}>{newKey.note}</div><CodeBlock code={newKey.key} /></Modal>}
      {userOpen && (
        <Modal title="Add user" onClose={() => setUserOpen(false)} footer={<><Button onClick={() => setUserOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => { try { await api.post("users", u); setUserOpen(false); reloadU(); toast("User created"); } catch (e: any) { toast(e.message, "err"); } }}>Create</Button></>}>
          <Field label="Username"><input className="input" value={u.username} onChange={(e) => setU({ ...u, username: e.target.value })} /></Field>
          <Field label="Display name"><input className="input" value={u.display_name} onChange={(e) => setU({ ...u, display_name: e.target.value })} /></Field>
          <Field label="Initial password"><input className="input" type="password" value={u.password} onChange={(e) => setU({ ...u, password: e.target.value })} /></Field>
        </Modal>)}
      {secOpen && (
        <Modal title="Add secret" onClose={() => setSecOpen(false)} footer={<><Button onClick={() => setSecOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => { try { const r = await api.put("secrets", { ...sec, project_id: project.id }); toast(`Stored as ${r.ref}`); setSecOpen(false); reloadSec(); } catch (e: any) { toast(e.message, "err"); } }}>Store</Button></>}>
          <Field label="Name"><input className="input" value={sec.name} onChange={(e) => setSec({ ...sec, name: e.target.value })} placeholder="warehouse-password" /></Field>
          <Field label="Value"><input className="input" type="password" value={sec.value} onChange={(e) => setSec({ ...sec, value: e.target.value })} /></Field>
        </Modal>)}
    </>
  );
}
