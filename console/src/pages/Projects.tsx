import { FolderKanban, Plus } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, Empty, Field, Modal, PageHead } from "../components/ui";
import { fmt, useApp } from "../hooks";

export default function Projects() {
  const { projects, reloadProjects, setProjectId, project, toast } = useApp();
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ name: "", description: "", tags: "" });
  const create = async () => {
    try {
      const p = await api.post("projects", { name: form.name, description: form.description, tags: form.tags.split(",").map((t) => t.trim()).filter(Boolean) });
      await reloadProjects();
      setProjectId(p.id);
      setOpen(false);
      toast(`Project ${p.name} created`);
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead title="Projects" sub="Workspaces that group datasets, pipelines, experiments, models, deployments and reports."
        actions={<Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>New project</Button>} />
      {projects.length === 0 ? <Card><Empty title="No projects yet" icon={<FolderKanban />}>Create your first project — or run <span className="chip">orrery demo</span> for a guided tour.</Empty></Card> :
        <div className="grid g3">{projects.map((p) => (
          <div key={p.id} className="card card-pad" style={{ cursor: "pointer", borderColor: p.id === project?.id ? "var(--brass)" : undefined }} onClick={() => setProjectId(p.id)}>
            <div className="row"><FolderKanban size={18} color="var(--brass)" /><h2>{p.name}</h2><span className="spacer" /><Badge>{p.status}</Badge></div>
            <p className="muted small" style={{ minHeight: 38 }}>{p.description || "No description"}</p>
            <div className="row wrap">{(p.tags || []).map((t: string) => <span key={t} className="chip">{t}</span>)}<span className="spacer" /><span className="tiny muted">created {fmt.ago(p.created_at)}</span></div>
          </div>))}</div>}
      {open && (
        <Modal title="New project" onClose={() => setOpen(false)} footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button kind="primary" onClick={create} disabled={!form.name}>Create</Button></>}>
          <Field label="Name"><input className="input" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} autoFocus /></Field>
          <Field label="Description"><input className="input" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} /></Field>
          <Field label="Tags" hint="comma separated"><input className="input" value={form.tags} onChange={(e) => setForm({ ...form, tags: e.target.value })} /></Field>
        </Modal>
      )}
    </>
  );
}
