// Access management: project members & roles, approval policy, users (admin), single sign-on providers (admin).
import { KeyRound, Plus, ShieldCheck, Trash2, UserPlus } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { fmt, useApp, useFetch } from "../hooks";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Modal } from "./ui";

const ROLES = ["viewer", "approver", "editor", "owner"];
const ROLE_HELP: Record<string, string> = {
  viewer: "read everything in the project", approver: "read + approve requests (changes nothing)",
  editor: "read + build, train, evaluate, deploy", owner: "everything + members, roles and approval policy",
};

export function MembersAndPolicy() {
  const { project, toast, can } = useApp();
  const [members, , reload] = useFetch<any[]>(project ? `projects/${project.id}/members` : null);
  const [users] = useFetch<any[]>("users");
  const [policy, , reloadPolicy] = useFetch<any>(project ? `projects/${project.id}/approval-policy` : null);
  const [envs] = useFetch<any[]>("environments");
  const [add, setAdd] = useState({ username: "", role: "editor" });
  const manage = can("manage");
  if (!project) return <Card><Empty title="Pick a project first" /></Card>;
  const setRole = async (uid: string, role: string) => {
    try { await api.patch(`projects/${project.id}/members/${uid}`, { role }); toast("Role updated"); reload(); } catch (e: any) { toast(e.message, "err"); }
  };
  const savePolicy = async (p: any) => {
    try { await api.put(`projects/${project.id}/approval-policy`, p); toast("Approval policy saved"); reloadPolicy(); } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <div className="grid g-main">
      <Card pad={false} title={`Members of ${project.name}`} sub={manage ? "owners manage members and roles" : "only owners can change members"}>
        <table className="table"><thead><tr><th>User</th><th>Role</th><th>Source</th><th /></tr></thead><tbody>
          {(members || []).map((m) => (
            <tr key={m.user_id}><td><b>{m.username}</b>{m.global_role === "admin" && <Badge tone="brass" pulse={false}>admin</Badge>}<div className="tiny muted">{m.display_name}</div></td>
              <td>{manage ? <select value={m.role} onChange={(e) => setRole(m.user_id, e.target.value)} style={{ width: 130 }}>{ROLES.map((r) => <option key={r}>{r}</option>)}</select> : <span className="chip">{m.role}</span>}</td>
              <td className="tiny">{m.source === "manual" ? "added manually" : `${m.source} (group)`}</td>
              <td className="right">{manage && <Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { try { await api.del(`projects/${project.id}/members/${m.user_id}`); reload(); } catch (e: any) { toast(e.message, "err"); } }} />}</td></tr>))}
        </tbody></table>
        {manage && <div className="card-pad row">
          <select value={add.username} onChange={(e) => setAdd({ ...add, username: e.target.value })} style={{ flex: 1 }}>
            <option value="">Add a person…</option>{(users || []).filter((u) => !(members || []).find((m) => m.user_id === u.id)).map((u) => <option key={u.id} value={u.username}>{u.username}{u.display_name ? ` — ${u.display_name}` : ""}</option>)}</select>
          <select value={add.role} onChange={(e) => setAdd({ ...add, role: e.target.value })} style={{ width: 130 }}>{ROLES.map((r) => <option key={r}>{r}</option>)}</select>
          <Button kind="primary" icon={<UserPlus />} disabled={!add.username} onClick={async () => { try { await api.post(`projects/${project.id}/members`, add); toast("Member added"); setAdd({ username: "", role: "editor" }); reload(); } catch (e: any) { toast(e.message, "err"); } }}>Add</Button>
        </div>}
      </Card>
      <div className="stack">
        <Card title="Roles"><KV items={ROLES.map((r) => [<span className="chip">{r}</span>, <span className="small">{ROLE_HELP[r]}</span>])} /></Card>
        {policy && <Card title={<span className="row"><ShieldCheck size={16} /> Approval policy</span>} sub="actions that need a second person (four-eyes)">
          <div className="stack">
            {[["production_promotion", "Promoting a model version to production"], ["quality_gate_override", "Deploying a version that has not passed its quality gates"],
              ["knowledge_override", "Activating a knowledge-base version that failed validation"]].map(([k, label]) => (
              <label key={k} className="check"><input type="checkbox" disabled={!manage} checked={!!policy[k]} onChange={(e) => savePolicy({ ...policy, [k]: e.target.checked })} /> {label}</label>))}
            <Field label="Protected environments" hint="every deployment or rollout there needs approval">
              <div className="stack">{(envs || []).map((e) => (
                <label key={e.id} className="check"><input type="checkbox" disabled={!manage} checked={policy.protected_environments.includes(e.id)}
                  onChange={(ev) => savePolicy({ ...policy, protected_environments: ev.target.checked ? [...policy.protected_environments, e.id] : policy.protected_environments.filter((x: string) => x !== e.id) })} /> {e.name} <span className="tiny muted">{e.type}</span></label>))}</div>
            </Field>
          </div>
        </Card>}
      </div>
    </div>
  );
}

export function UsersAdmin() {
  const { toast, me } = useApp();
  const [users, , reload] = useFetch<any[]>("users");
  const [open, setOpen] = useState(false);
  const [u, setU] = useState({ username: "", password: "", display_name: "", role: "user" });
  if (me && me.role !== "admin") return <Card><Empty title="Administrators only" icon={<ShieldCheck />}>Ask an administrator to add people or change platform roles.</Empty></Card>;
  const patch = async (id: string, body: any) => { try { await api.patch(`users/${id}`, body); toast("User updated"); reload(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <Card pad={false} title="Users" sub="platform roles: admin (everything) or user (what their project roles allow)" actions={<Button kind="primary" icon={<UserPlus />} onClick={() => setOpen(true)}>Add user</Button>}>
      <table className="table"><thead><tr><th>User</th><th>Sign-in</th><th>Platform role</th><th>Status</th><th>Last login</th></tr></thead><tbody>
        {(users || []).map((x) => (
          <tr key={x.id}><td><b>{x.username}</b><div className="tiny muted">{x.display_name} {x.email ? `· ${x.email}` : ""}</div></td>
            <td className="tiny">{x.auth_provider ? <span className="chip">SSO: {x.auth_provider}</span> : "password"}</td>
            <td><select value={x.role || "user"} onChange={(e) => patch(x.id, { role: e.target.value })} style={{ width: 110 }}><option>user</option><option>admin</option></select></td>
            <td><select value={x.status} onChange={(e) => patch(x.id, { status: e.target.value })} style={{ width: 120 }}><option>active</option><option>disabled</option></select></td>
            <td className="tiny muted">{fmt.ago(x.last_login_at)}</td></tr>))}
      </tbody></table>
      {open && <Modal title="Add user" onClose={() => setOpen(false)} footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => { try { await api.post("users", u); setOpen(false); reload(); toast("User created"); } catch (e: any) { toast(e.message, "err"); } }}>Create</Button></>}>
        <div className="small muted">With single sign-on, people are created automatically at their first login — you only need this for service or break-glass accounts.</div>
        <Field label="Username"><input className="input" value={u.username} onChange={(e) => setU({ ...u, username: e.target.value })} /></Field>
        <Field label="Display name"><input className="input" value={u.display_name} onChange={(e) => setU({ ...u, display_name: e.target.value })} /></Field>
        <Field label="Initial password" hint="min 8 characters"><input className="input" type="password" value={u.password} onChange={(e) => setU({ ...u, password: e.target.value })} /></Field>
        <Field label="Platform role"><select value={u.role} onChange={(e) => setU({ ...u, role: e.target.value })}><option>user</option><option>admin</option></select></Field>
      </Modal>}
    </Card>
  );
}

export function SingleSignOn() {
  const { toast, me } = useApp();
  const [idps, , reload] = useFetch<any[]>(me?.role === "admin" ? "identity-providers" : null);
  const [presets] = useFetch<any[]>("identity-providers/presets");
  const [projects] = useFetch<any[]>("projects");
  const [edit, setEdit] = useState<any>(null);
  const [tests, setTests] = useState<Record<string, any>>({});
  if (me && me.role !== "admin") return <Card><Empty title="Administrators only" icon={<KeyRound />} /></Card>;
  return (
    <div className="stack">
      <Card pad={false} title="Single sign-on (OpenID Connect)" sub="Microsoft Entra ID, Okta, ADFS, Keycloak, Ping, Google — users are created at first login and their groups map to roles"
        actions={<Button kind="primary" icon={<Plus />} onClick={() => setEdit({ preset: "entra", name: "", display_name: "", issuer: "", client_id: "", secret: "", scopes: "openid profile email", claims: { username: "preferred_username", groups: "roles" }, group_mappings: [], allowed_domains: "", auto_create_users: true, sync_roles: true, enabled: true })}>Add identity provider</Button>}>
        {!idps?.length ? <Empty title="No identity providers" icon={<KeyRound />}>Until one is added, people sign in with passwords.</Empty> :
          <table className="table"><thead><tr><th>Provider</th><th>Issuer</th><th>Group mappings</th><th>Status</th><th /></tr></thead><tbody>
            {idps.map((p) => {
              const t = tests[p.id];
              return (
                <tr key={p.id}><td><b>{p.display_name}</b><div className="tiny mono muted">{p.name}</div></td>
                  <td className="tiny mono">{fmt.short(p.issuer, 48)}<div className="muted">redirect: {p.redirect_uri}</div></td>
                  <td className="tiny">{(p.group_mappings || []).length} mapping(s){p.allowed_domains?.length ? ` · domains ${p.allowed_domains.join(", ")}` : ""}</td>
                  <td><Badge tone={p.enabled ? "green" : ""} pulse={false}>{p.enabled ? "enabled" : "disabled"}</Badge>
                    {t && <div className="tiny" style={{ color: t.ok ? "var(--green)" : "var(--red)" }}>{t.ok ? `✓ discovery OK · ${t.signing_keys} key(s)` : `✕ ${t.error}`}</div>}</td>
                  <td className="right"><div className="row" style={{ justifyContent: "flex-end" }}>
                    <Button size="sm" onClick={async () => setTests({ ...tests, [p.id]: await api.post(`identity-providers/${p.id}/test`) })}>Test</Button>
                    <Button size="sm" onClick={() => setEdit({ ...p, allowed_domains: (p.allowed_domains || []).join(", "), secret: "" })}>Edit</Button>
                    <Button size="sm" kind="ghost" icon={<Trash2 />} onClick={async () => { if (confirm(`Remove ${p.display_name}?`)) { await api.del(`identity-providers/${p.id}`); reload(); } }} /></div></td></tr>);
            })}
          </tbody></table>}
      </Card>
      <Card title="Password sign-in" sub="set ORRERY_LOCAL_LOGIN on the server">
        <KV items={[["enabled", "everyone may use a password (default)"], ["admins_only", "only administrators — a break-glass path when SSO is the norm"], ["disabled", "single sign-on only"]]} />
      </Card>
      {edit && <ProviderModal value={edit} presets={presets || []} projects={projects || []} onClose={() => setEdit(null)} onSaved={() => { setEdit(null); reload(); toast("Identity provider saved"); }} />}
    </div>
  );
}

function ProviderModal({ value, presets, projects, onClose, onSaved }: { value: any; presets: any[]; projects: any[]; onClose: () => void; onSaved: () => void }) {
  const { toast } = useApp();
  const [f, setF] = useState<any>(value);
  const preset = presets.find((p) => p.key === f.preset);
  useEffect(() => { if (preset && !value.id) setF((x: any) => ({ ...x, issuer: x.issuer || preset.issuer, claims: { ...x.claims, ...preset.claims } })); }, [f.preset, presets.length]);
  const save = async () => {
    try {
      let secret_ref = f.secret_ref || null;
      if (f.secret) secret_ref = (await api.put("secrets", { name: `sso-${f.name}-client-secret`, value: f.secret })).ref;
      const body = { display_name: f.display_name, issuer: f.issuer.trim(), client_id: f.client_id.trim(), secret_ref, scopes: f.scopes, claims: f.claims,
        group_mappings: f.group_mappings.filter((m: any) => m.group), allowed_domains: String(f.allowed_domains || "").split(",").map((d: string) => d.trim()).filter(Boolean),
        auto_create_users: f.auto_create_users, sync_roles: f.sync_roles, enabled: f.enabled };
      if (value.id) await api.patch(`identity-providers/${value.id}`, body); else await api.post("identity-providers", { ...body, name: f.name });
      onSaved();
    } catch (e: any) { toast(e.message, "err"); }
  };
  const maps: any[] = f.group_mappings || [];
  return (
    <Modal wide title={value.id ? `Edit ${value.display_name}` : "Add identity provider"} onClose={onClose}
      footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" disabled={!f.name || !f.issuer || !f.client_id || !f.display_name} onClick={save}>Save</Button></>}>
      {!value.id && <div className="grid g3">{presets.map((p) => (
        <button key={p.key} className={`choice ${f.preset === p.key ? "on" : ""}`} onClick={() => setF({ ...f, preset: p.key, issuer: p.issuer, claims: { ...f.claims, ...p.claims } })}><b>{p.title}</b></button>))}</div>}
      {preset && !value.id && <div className="tiny muted">{preset.note}</div>}
      <div className="grid g2">
        <Field label="Name" hint="lowercase, used in URLs"><input className="input mono" disabled={!!value.id} value={f.name} placeholder="corp-sso" onChange={(e) => setF({ ...f, name: e.target.value.toLowerCase().replace(/[^a-z0-9-]/g, "-") })} /></Field>
        <Field label="Button label"><input className="input" value={f.display_name} placeholder="Contoso SSO" onChange={(e) => setF({ ...f, display_name: e.target.value })} /></Field>
        <Field label="Issuer URL"><input className="input mono" value={f.issuer} onChange={(e) => setF({ ...f, issuer: e.target.value })} /></Field>
        <Field label="Client ID"><input className="input mono" value={f.client_id} onChange={(e) => setF({ ...f, client_id: e.target.value })} /></Field>
        <Field label="Client secret" hint={value.id ? "leave empty to keep" : "stored in the vault"}><input className="input" type="password" value={f.secret} onChange={(e) => setF({ ...f, secret: e.target.value })} /></Field>
        <Field label="Allowed e-mail domains" hint="comma-separated; empty = any"><input className="input" value={f.allowed_domains} placeholder="bank.example" onChange={(e) => setF({ ...f, allowed_domains: e.target.value })} /></Field>
        <Field label="Username claim"><input className="input mono" value={f.claims.username || ""} placeholder="preferred_username" onChange={(e) => setF({ ...f, claims: { ...f.claims, username: e.target.value } })} /></Field>
        <Field label="Groups / roles claim"><input className="input mono" value={f.claims.groups || ""} placeholder="groups" onChange={(e) => setF({ ...f, claims: { ...f.claims, groups: e.target.value } })} /></Field>
      </div>
      {f.name && <div className="small">Register this redirect URI at the provider:</div>}
      {f.name && <CodeBlock code={`${window.location.origin}/api/v1/auth/sso/${f.name}/callback`} />}
      <Card title="Group → role mappings" sub="applied at every login; memberships granted by a group are removed when the group is">
        <div className="stack">{maps.map((m, i) => (
          <div key={i} className="row">
            <input className="input mono" style={{ flex: 1 }} placeholder="group or app role" value={m.group} onChange={(e) => { const n = [...maps]; n[i] = { ...m, group: e.target.value }; setF({ ...f, group_mappings: n }); }} />
            <select value={m.role} onChange={(e) => { const n = [...maps]; n[i] = { ...m, role: e.target.value, project_id: e.target.value === "admin" ? undefined : m.project_id || projects[0]?.id }; setF({ ...f, group_mappings: n }); }} style={{ width: 130 }}>
              <option value="admin">platform admin</option>{ROLES.map((r) => <option key={r}>{r}</option>)}</select>
            {m.role !== "admin" && <select value={m.project_id} onChange={(e) => { const n = [...maps]; n[i] = { ...m, project_id: e.target.value }; setF({ ...f, group_mappings: n }); }} style={{ width: 200 }}>
              {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}</select>}
            <Button size="sm" kind="ghost" icon={<Trash2 />} onClick={() => setF({ ...f, group_mappings: maps.filter((_, j) => j !== i) })} />
          </div>))}
          <Button size="sm" icon={<Plus />} onClick={() => setF({ ...f, group_mappings: [...maps, { group: "", role: "editor", project_id: projects[0]?.id }] })}>Add mapping</Button></div>
      </Card>
      <label className="check"><input type="checkbox" checked={f.auto_create_users} onChange={(e) => setF({ ...f, auto_create_users: e.target.checked })} /> Create accounts automatically at first login</label>
      <label className="check"><input type="checkbox" checked={f.sync_roles} onChange={(e) => setF({ ...f, sync_roles: e.target.checked })} /> Re-apply group mappings at every login</label>
      <label className="check"><input type="checkbox" checked={f.enabled} onChange={(e) => setF({ ...f, enabled: e.target.checked })} /> Show on the sign-in page</label>
    </Modal>
  );
}
