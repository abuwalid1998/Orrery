import { Play, Plus, Workflow } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Badge, Button, Card, CodeBlock, Empty, Field, Modal, PageHead } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

const TEMPLATE = (dsId: string) => JSON.stringify({
  inputs: { raw: dsId || "<dataset_id>" },
  steps: [
    { id: "dedupe", op: "dedupe", input: "raw" },
    { id: "impute", op: "fillna", input: "dedupe", params: { strategy: "median" } },
    { id: "split", op: "train_test_split", input: "impute", params: { test_size: 0.2, seed: 42 } },
  ],
  outputs: { features: "split" },
  retry: 1,
  timeout_s: 1800,
}, null, 2);

export function Pipelines() {
  const { project, toast } = useApp();
  const [rows, , reload] = useFetch<any[]>(project ? `pipelines?project_id=${project.id}` : null);
  const [runs] = useFetch<any[]>(project ? `pipeline-runs?project_id=${project.id}` : null, 4000);
  const [datasets] = useFetch<any[]>(project ? `datasets?project_id=${project.id}` : null);
  const [ops] = useFetch<any[]>("pipeline-ops");
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("preprocess");
  const [def, setDef] = useState("");
  const nav = useNavigate();
  const save = async () => {
    try {
      const p = await api.post("pipelines", { project_id: project.id, name, definition: JSON.parse(def) });
      setOpen(false); reload(); toast(`Saved ${p.name} v${p.version}`); nav(`/pipelines/${p.id}`);
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead title="Pipelines" sub="Reusable preprocessing & feature-engineering DAGs, versioned as code and executed on registered compute."
        actions={<Button kind="primary" icon={<Plus />} disabled={!project} onClick={() => { setDef(TEMPLATE(datasets?.[0]?.id)); setOpen(true); }}>New pipeline</Button>} />
      <div className="grid g-main">
        <Card title="Definitions" pad={false}>
          {!rows?.length ? <Empty title="No pipelines" icon={<Workflow />} /> :
            <table className="table"><thead><tr><th>Name</th><th>Version</th><th>Steps</th><th>Outputs</th><th>Saved</th></tr></thead><tbody>{rows.map((p) => (
              <tr key={p.id} className="click" onClick={() => nav(`/pipelines/${p.id}`)}><td style={{ fontWeight: 600 }}>{p.name}</td><td><span className="chip">v{p.version}</span></td>
                <td>{p.definition.steps?.length}</td><td className="mono small">{Object.keys(p.definition.outputs || {}).join(", ")}</td><td className="tiny muted">{fmt.ago(p.created_at)}</td></tr>))}</tbody></table>}
        </Card>
        <Card title="Recent runs" pad={false}>
          {!runs?.length ? <Empty title="No runs" /> : <table className="table"><tbody>{runs.slice(0, 10).map((r) => (
            <tr key={r.id} className="click" onClick={() => nav(`/pipelines/${r.pipeline_id}`)}><td className="mono small">{fmt.short(r.id, 16)}</td><td><Badge>{r.status}</Badge></td><td className="tiny muted">{fmt.ago(r.created_at)}</td></tr>))}</tbody></table>}
        </Card>
      </div>
      {open && (
        <Modal wide title="New pipeline (configuration as code)" onClose={() => setOpen(false)} footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button kind="primary" onClick={save}>Save version</Button></>}>
          <Field label="Name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Field>
          <Field label="Definition" hint="DAG of steps; each step reads `input` and may join others"><textarea rows={16} value={def} onChange={(e) => setDef(e.target.value)} /></Field>
          <div className="row wrap">{(ops || []).map((o) => <span key={o.op} className="chip" title={o.description}>{o.op}</span>)}</div>
        </Modal>
      )}
    </>
  );
}

export function PipelineDetail() {
  const { id } = useParams();
  const { toast, project } = useApp();
  const [p] = useFetch<any>(project ? `pipelines?project_id=${project.id}` : null);
  const pipe = (p || []).find((x: any) => x.id === id);
  const [runs, , reload] = useFetch<any[]>(project ? `pipeline-runs?project_id=${project.id}` : null, 3000);
  const mine = (runs || []).filter((r) => r.pipeline_id === id);
  const [sel, setSel] = useState<string | null>(null);
  const [detail] = useFetch<any>(sel ? `pipeline-runs/${sel}` : null, 2000);
  if (!pipe) return null;
  const run = async () => {
    try { const r = await api.post("pipeline-runs", { pipeline_id: id }); setSel(r.id); reload(); toast("Pipeline run queued"); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead crumbs={<><Link to="/pipelines">Pipelines</Link> / {pipe.name}</>} title={<>{pipe.name} <span className="chip">v{pipe.version}</span></>}
        actions={<Button kind="primary" icon={<Play />} onClick={run}>Run</Button>} />
      <div className="grid g2">
        <Card title="DAG">
          <div className="lineage">
            {Object.keys(pipe.definition.inputs || {}).map((k) => <div key={k} className="node"><div className="k">input</div><b>{k}</b></div>)}
            {pipe.definition.steps.map((s: any) => (
              <span key={s.id} className="row"><span className="arrow">→</span>
                <div className="node"><div className="k">{s.op}</div><b>{s.id}</b>{detail?.step_status?.[s.id] && <div className="tiny"><Badge>{detail.step_status[s.id].status}</Badge></div>}</div></span>))}
          </div>
          <CodeBlock className="mt" code={JSON.stringify(pipe.definition, null, 2)} />
        </Card>
        <Card title="Runs" pad={false}>
          {mine.length === 0 ? <Empty title="Not run yet" /> : <table className="table"><tbody>{mine.map((r) => (
            <tr key={r.id} className="click" onClick={() => setSel(r.id)}><td className="mono small">{r.id}</td><td><Badge>{r.status}</Badge></td>
              <td className="small">{r.output_refs?.map((o: string) => <Link key={o} className="chip" to={`/data/${o}`}>{fmt.short(o, 10)}</Link>)}</td><td className="tiny muted">{fmt.ago(r.created_at)}</td></tr>))}</tbody></table>}
          {detail && <div className="card-pad"><div className="small muted">Step-level logs</div><CodeBlock className="logs" code={detail.logs || "…"} />{detail.error && <div style={{ color: "var(--red)" }}>{detail.error}</div>}</div>}
        </Card>
      </div>
    </>
  );
}
