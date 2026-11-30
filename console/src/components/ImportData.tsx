import { Database, Download, Eye, Search, Sparkles } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { useApp, useFetch, fmt } from "../hooks";
import { Badge, Button, Empty, Field, Modal, Tabs } from "./ui";

type Done = (dataset: any, extra?: { task_type?: string; recommended_template?: string; suggested_gate?: any }) => void;

/** Import a dataset from the built-in examples, Hugging Face or Kaggle. */
export default function ImportData({ onClose, onDone, initialTab = "Examples" }: { onClose: () => void; onDone: Done; initialTab?: string }) {
  const [tab, setTab] = useState(initialTab);
  return (
    <Modal wide title="Import a dataset" onClose={onClose}>
      <Tabs tabs={["Examples", "Hugging Face", "Kaggle"]} active={tab} onChange={setTab} />
      {tab === "Examples" && <Examples onDone={onDone} />}
      {tab === "Hugging Face" && <Hub provider="huggingface" onDone={onDone} />}
      {tab === "Kaggle" && <Hub provider="kaggle" onDone={onDone} />}
    </Modal>
  );
}

export function Examples({ onDone, compact }: { onDone: Done; compact?: boolean }) {
  const { project, toast } = useApp();
  const [samples] = useFetch<any[]>("samples");
  const [busy, setBusy] = useState<string | null>(null);
  const importSample = async (s: any) => {
    setBusy(s.key);
    try {
      const ds = await api.post(`samples/${s.key}/import`, { project_id: project.id });
      toast(`${s.title} imported — validation ${ds.validation_status}`);
      onDone(ds, { task_type: s.task_type, recommended_template: s.recommended_template, suggested_gate: s.suggested_gate });
    } catch (e: any) { toast(e.message, "err"); } finally { setBusy(null); }
  };
  if (!samples) return <div className="muted small">Loading examples…</div>;
  return (
    <div className={`grid ${compact ? "g3" : "g2"}`}>
      {samples.map((s, i) => (
        <div key={s.key} className="card card-pad stack" style={{ gap: 8, borderColor: i === 0 ? "var(--brass)" : undefined }}>
          <div className="row"><Sparkles size={16} color="var(--brass)" /><b>{s.title}</b><span className="spacer" />
            {i === 0 && <Badge tone="brass">recommended</Badge>}</div>
          <div className="small muted" style={{ minHeight: compact ? 54 : 40 }}>{s.description}</div>
          <div className="row wrap tiny"><span className="chip">{s.task_type}</span><span className="chip">{fmt.num(s.rows, 0)} rows</span>
            <span className="chip">{s.columns} features</span><span className="chip">target: {s.target}</span></div>
          <div className="row"><span className="tiny muted">{s.source}</span><span className="spacer" />
            <Button size="sm" kind={i === 0 ? "primary" : ""} icon={<Download />} disabled={!!busy} onClick={() => importSample(s)}>
              {busy === s.key ? "Importing…" : "Use this dataset"}</Button></div>
        </div>))}
    </div>
  );
}

function Hub({ provider, onDone }: { provider: "huggingface" | "kaggle"; onDone: Done }) {
  const { project, toast } = useApp();
  const hf = provider === "huggingface";
  const [ref, setRef] = useState(hf ? "scikit-learn/adult-census-income" : "");
  const [username, setUsername] = useState("");
  const [token, setToken] = useState("");
  const [secretRef, setSecretRef] = useState<string | null>(null);
  const [browse, setBrowse] = useState<any>(null);
  const [sel, setSel] = useState<string>("");
  const [file, setFile] = useState("");
  const [preview, setPreview] = useState<any>(null);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState<string | null>(null);

  const config = () => {
    if (hf) {
      const c: any = { repo: ref };
      if (file) c.file = file;
      else if (sel) { const [config, split] = sel.split("::"); c.config = config; c.split = split; }
      return c;
    }
    const c: any = { dataset: ref };
    if (username) c.username = username;
    if (sel) c.file = sel;
    return c;
  };
  const body = () => ({ project_id: project.id, provider, config: config(), secret_ref: secretRef, token: token || null });
  const run = async (what: string, fn: () => Promise<void>) => {
    setBusy(what);
    try { await fn(); } catch (e: any) { toast(e.message, "err"); } finally { setBusy(null); }
  };
  const doBrowse = () => run("browse", async () => {
    const r = await api.post("datasets/import/browse", body());
    setBrowse(r); setPreview(null);
    if (r.secret_ref) { setSecretRef(r.secret_ref); setToken(""); }
    if (hf && r.splits?.length) setSel(`${r.splits[0].config}::${(r.splits.find((s: any) => s.split === "train") || r.splits[0]).split}`);
    if (!hf) setSel((r.files.find((f: any) => f.tabular) || {}).name || "");
    setName((ref.split("/").pop() || "dataset").replace(/[^a-z0-9-]+/gi, "-").toLowerCase());
  });
  const doPreview = () => run("preview", async () => {
    const r = await api.post("datasets/import/preview", body());
    setPreview(r);
    if (!target && r.columns?.length) setTarget(r.columns[r.columns.length - 1]);
  });
  const doImport = () => run("import", async () => {
    const ds = await api.post("datasets/import", { ...body(), name, target_column: target || null });
    toast(`Imported ${ds.name} v${ds.version} — ${fmt.num(ds.row_count, 0)} rows · validation ${ds.validation_status}`);
    onDone(ds);
  });

  return (
    <div className="stack">
      <div className="small muted">{hf
        ? <>Any public dataset on <b>huggingface.co/datasets</b> with a dataset viewer (its Parquet export is used), or a CSV/Parquet/JSON file inside a dataset repo. Private and gated datasets need an access token.</>
        : <>Any dataset on <b>kaggle.com/datasets</b>. Requires your Kaggle username and API key (Kaggle → Settings → API → Create New Token). The key is stored encrypted as a project secret and never shown again.</>}</div>
      <div className="grid g2">
        <Field label={hf ? "Dataset" : "Dataset"} hint={hf ? "owner/name or URL" : "owner/dataset-slug or URL"}>
          <input className="input" value={ref} onChange={(e) => { setRef(e.target.value); setBrowse(null); setPreview(null); }} placeholder={hf ? "scikit-learn/adult-census-income" : "uciml/iris"} /></Field>
        {hf ? <Field label="Access token" hint="optional — for private/gated datasets"><input className="input" type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder={secretRef ? `using ${secretRef}` : "hf_…"} /></Field>
          : <Field label="Kaggle username"><input className="input" value={username} onChange={(e) => setUsername(e.target.value)} /></Field>}
      </div>
      {!hf && <Field label="Kaggle API key" hint={secretRef ? `stored as ${secretRef}` : "from kaggle.json"}><input className="input" type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder={secretRef ? "•••••• (saved)" : ""} /></Field>}
      <div className="row"><Button icon={<Search />} onClick={doBrowse} disabled={!ref || !!busy}>{busy === "browse" ? "Looking…" : hf ? "Find splits" : "List files"}</Button>
        {busy === "browse" && <span className="small muted">contacting {hf ? "Hugging Face" : "Kaggle"}…</span>}</div>
      {browse && (
        <div className="card card-pad stack" style={{ background: "var(--surface-2)" }}>
          {hf ? (<>
            <Field label="Config / split">{browse.splits.length === 0 ? <div className="small muted">No viewer splits — use a raw file path below.</div> :
              <select value={sel} onChange={(e) => { setSel(e.target.value); setFile(""); setPreview(null); }}>
                {browse.splits.map((s: any) => <option key={`${s.config}::${s.split}`} value={`${s.config}::${s.split}`}>{s.config} / {s.split}{s.parquet_bytes ? ` · ${fmt.bytes(s.parquet_bytes)}` : ""}</option>)}</select>}</Field>
            <Field label="…or a raw file in the repo" hint="optional, e.g. data/train.csv"><input className="input" value={file} onChange={(e) => { setFile(e.target.value); setPreview(null); }} /></Field>
          </>) : (
            <Field label="File">{browse.files.length === 0 ? <div className="small muted">No files listed.</div> :
              <select value={sel} onChange={(e) => { setSel(e.target.value); setPreview(null); }}>
                {browse.files.map((f: any) => <option key={f.name} value={f.name} disabled={!f.tabular}>{f.name}{f.bytes ? ` · ${fmt.bytes(f.bytes)}` : ""}{f.tabular ? "" : " (not tabular)"}</option>)}</select>}</Field>)}
          <div className="row"><Button icon={<Eye />} onClick={doPreview} disabled={!!busy}>{busy === "preview" ? "Loading preview…" : "Preview"}</Button></div>
          {preview && (<>
            <div className="table-wrap" style={{ maxHeight: 220, overflow: "auto" }}><table className="table"><thead><tr>{preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{preview.rows.slice(0, 8).map((r: any, i: number) => <tr key={i}>{preview.columns.map((c: string) => <td key={c} className="mono tiny">{String(r[c] ?? "∅").slice(0, 40)}</td>)}</tr>)}</tbody></table></div>
            <div className="grid g2">
              <Field label="Dataset name in Orrery"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Field>
              <Field label="Target column" hint="what the model should predict"><select value={target} onChange={(e) => setTarget(e.target.value)}>
                <option value="">— decide later —</option>{preview.columns.map((c: string) => <option key={c}>{c}</option>)}</select></Field>
            </div>
            <Button kind="primary" icon={<Database />} onClick={doImport} disabled={!name || !!busy}>{busy === "import" ? "Importing & validating…" : "Import dataset"}</Button>
          </>)}
        </div>)}
      {!browse && <Empty title={hf ? "Find a dataset on Hugging Face" : "Find a dataset on Kaggle"} icon={<Database />}>
        The import creates an immutable, validated dataset version and saves a data source, so you can re-import or schedule it later.</Empty>}
    </div>
  );
}
