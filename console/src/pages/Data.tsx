import { CheckCircle2, Database, DownloadCloud, FileUp, Plug, ShieldAlert, XCircle } from "lucide-react";
import ImportData from "../components/ImportData";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Bars } from "../components/charts";
import { Badge, Button, Card, CodeBlock, Empty, Field, KV, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export function Datasets() {
  const { project, toast } = useApp();
  const [rows, , reload] = useFetch<any[]>(project ? `datasets?project_id=${project.id}` : null);
  const [open, setOpen] = useState(false);
  const [srcOpen, setSrcOpen] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [sources, , reloadSources] = useFetch<any[]>(project ? `data-sources?project_id=${project.id}` : null);
  const nav = useNavigate();
  const ingest = async (s: any) => {
    try { const d = await api.post("datasets/ingest", { source_id: s.id }); toast(`Ingested ${d.name} v${d.version}`); reload(); nav(`/data/${d.id}`); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead title="Data & Datasets" sub="Every upload becomes an immutable, content-addressed version. Validation is mandatory before data can train or evaluate a model."
        actions={<><Button icon={<DownloadCloud />} onClick={() => setImportOpen(true)} disabled={!project} data-tour="import">Import · Hugging Face / Kaggle / examples</Button>
          <Button icon={<Plug />} onClick={() => setSrcOpen(true)} disabled={!project}>Connect source</Button>
          <Button kind="primary" icon={<FileUp />} onClick={() => setOpen(true)} disabled={!project}>Upload dataset</Button></>} />
      {(sources || []).length > 0 && (
        <Card title="Connected sources" className="mb" pad={false}>
          <table className="table"><tbody>{sources!.map((s) => (
            <tr key={s.id}><td><b>{s.name}</b><div className="tiny muted">{s.id}</div></td><td><span className="chip">{s.connector_type}</span></td>
              <td className="mono tiny trunc" style={{ maxWidth: 360 }}>{JSON.stringify(s.config)}</td><td className="small">{s.secret_ref || "—"}</td>
              <td className="right"><Button size="sm" onClick={async () => { const r = await api.post(`data-sources/${s.id}/test`); toast(r.healthy ? "Connection OK" : `Failed: ${r.error}`, r.healthy ? "ok" : "err"); }}>Test</Button>{" "}
                <Button size="sm" kind="primary" onClick={() => ingest(s)}>Ingest now</Button></td></tr>))}</tbody></table>
        </Card>)}
      <Card pad={false}>
        {!rows?.length ? <Empty title="No datasets" icon={<Database />}>Upload CSV, TSV, JSON, JSONL, Parquet, Avro, ORC, Excel or text; import from Hugging Face or Kaggle;
          connect databases, S3 or HTTP — or start with a built-in example dataset.</Empty> :
          <div className="table-wrap"><table className="table"><thead><tr><th>Dataset</th><th>Version</th><th>Rows</th><th>Columns</th><th>Format</th><th>Target</th><th>Validation</th><th>Digest</th><th>Created</th></tr></thead>
            <tbody>{rows.map((d) => (
              <tr key={d.id} className="click" onClick={() => nav(`/data/${d.id}`)}>
                <td style={{ fontWeight: 600 }}>{d.name}</td><td><span className="chip">v{d.version}</span></td>
                <td>{fmt.num(d.row_count, 0)}</td><td>{d.schema?.columns?.length}</td><td className="small">{d.original_format}</td>
                <td className="mono small">{d.target_column || "—"}</td><td><Badge>{d.validation_status}</Badge></td>
                <td className="mono tiny muted">{fmt.digest(d.digest)}</td><td className="tiny muted">{fmt.ago(d.created_at)}</td>
              </tr>))}</tbody></table></div>}
      </Card>
      {importOpen && <ImportData onClose={() => setImportOpen(false)} onDone={(d) => { setImportOpen(false); reload(); reloadSources(); nav(`/data/${d.id}`); }} />}
      {srcOpen && <SourceModal onClose={() => { setSrcOpen(false); reloadSources(); }} />}
      {open && <UploadModal onClose={() => setOpen(false)} onDone={(d) => { setOpen(false); reload(); toast(`${d.name} v${d.version} → ${d.validation_status}`, d.validation_status === "FAIL" ? "err" : "ok"); nav(`/data/${d.id}`); }} />}
    </>
  );
}

const SOURCE_TEMPLATES: Record<string, any> = {
  sql: { url: "postgresql+psycopg://reader@db.internal:5432/warehouse", table: "public.customers", incremental_column: "updated_at" },
  s3: { bucket: "datalake", key: "exports/customers.parquet", endpoint_url: "https://minio.internal:9000", access_key_id: "reader" },
  http: { url: "https://exports.internal/customers.csv" },
  file: { path: "/mnt/share/customers.csv" },
};

function SourceModal({ onClose }: { onClose: () => void }) {
  const { project, toast } = useApp();
  const [type, setType] = useState("sql");
  const [name, setName] = useState("warehouse-customers");
  const [config, setConfig] = useState(JSON.stringify(SOURCE_TEMPLATES.sql, null, 2));
  const [secret, setSecret] = useState("");
  const submit = async () => {
    try {
      await api.post("data-sources", { project_id: project.id, name, connector_type: type, config: JSON.parse(config), secret_ref: secret || null });
      toast("Source connected"); onClose();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal wide title="Connect a data source" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={submit}>Connect</Button></>}>
      <div className="grid g2">
        <Field label="Connector"><select value={type} onChange={(e) => { setType(e.target.value); setConfig(JSON.stringify(SOURCE_TEMPLATES[e.target.value], null, 2)); }}>
          <option value="sql">SQL database (PostgreSQL, SQL Server, Oracle, MySQL…)</option><option value="s3">Object storage (S3 / MinIO)</option>
          <option value="http">HTTP(S) export</option><option value="file">File share / mounted path</option></select></Field>
        <Field label="Name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Field>
      </div>
      <Field label="Configuration" hint="never put passwords here"><textarea rows={7} value={config} onChange={(e) => setConfig(e.target.value)} /></Field>
      <Field label="Credential" hint="secret:// reference — create it under Settings → Secrets"><input className="input" value={secret} onChange={(e) => setSecret(e.target.value)} placeholder="secret://warehouse-password" /></Field>
      <div className="tiny muted">SQL sources with <span className="chip">incremental_column</span> ingest only new rows on each run. Schedule regular ingestion on the Automation page.</div>
    </Modal>
  );
}

function UploadModal({ onClose, onDone }: { onClose: () => void; onDone: (d: any) => void }) {
  const { project, toast } = useApp();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<any>(null);
  const submit = async () => {
    if (!file || !project) return;
    const f = new FormData();
    f.append("project_id", project.id);
    f.append("name", name || file.name.replace(/\.[^.]+$/, ""));
    f.append("file", file);
    if (target) f.append("target_column", target);
    setBusy(true);
    try { onDone(await api.form("/api/v1/datasets/upload", f)); }
    catch (e: any) { setReport(e.details); toast(e.message, "err"); }
    finally { setBusy(false); }
  };
  return (
    <Modal title="Upload dataset" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={submit} disabled={!file || busy}>{busy ? "Ingesting…" : "Upload & validate"}</Button></>}>
      <label className="card card-pad" style={{ borderStyle: "dashed", textAlign: "center", cursor: "pointer" }}>
        <FileUp color="var(--brass)" /><div style={{ fontWeight: 600 }}>{file ? file.name : "Choose a file"}</div>
        <div className="tiny muted">{file ? fmt.bytes(file.size) : "csv · tsv · json · jsonl · parquet · avro · orc · xlsx · txt"}</div>
        <input type="file" hidden onChange={(e) => setFile(e.target.files?.[0] || null)} />
      </label>
      <Field label="Dataset name" hint="new uploads with the same name become new versions"><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder={file?.name.replace(/\.[^.]+$/, "")} /></Field>
      <Field label="Target column" hint="optional — enables label, balance and leakage checks"><input className="input" value={target} onChange={(e) => setTarget(e.target.value)} /></Field>
      {report && <ValidationReport report={report} />}
    </Modal>
  );
}

export function ValidationReport({ report }: { report: any }) {
  if (!report) return null;
  return (
    <div className="stack">
      <div className="row">{report.status === "FAIL" ? <XCircle color="var(--red)" /> : report.status === "PASS" ? <CheckCircle2 color="var(--green)" /> : <ShieldAlert color="var(--amber)" />}
        <Badge>{report.status}</Badge><span className="small muted">{report.summary?.passed} passed · {report.summary?.warnings} warnings · {report.summary?.errors} errors</span></div>
      <table className="table"><thead><tr><th>Rule</th><th>Severity</th><th>Result</th><th>Detail</th></tr></thead><tbody>
        {report.results.map((r: any, i: number) => (
          <tr key={i}><td><span className="chip">{r.type}</span><div className="tiny muted">{r.description}</div></td>
            <td><Badge tone={r.severity === "error" ? "red" : "amber"}>{r.severity}</Badge></td>
            <td>{r.passed ? <CheckCircle2 size={16} color="var(--green)" /> : <XCircle size={16} color={r.severity === "error" ? "var(--red)" : "var(--amber)"} />}</td>
            <td className="small">{r.message}{!r.passed && r.remediation && <div className="tiny" style={{ color: "var(--brass)" }}>→ {r.remediation}</div>}
              {r.columns?.length > 0 && <div className="tiny muted">columns: {r.columns.join(", ")}{r.affected_count ? ` · ${r.affected_count} rows` : ""}</div>}</td></tr>))}
      </tbody></table>
    </div>
  );
}

export function DatasetDetail() {
  const { id } = useParams();
  const { toast } = useApp();
  const [ds, , reload] = useFetch<any>(`datasets/${id}`);
  const [tab, setTab] = useState("Profile");
  const [preview] = useFetch<any>(tab === "Preview" ? `datasets/${id}/preview?rows=100` : null);
  const [versions] = useFetch<any[]>(ds ? `datasets?project_id=${ds.project_id}&name=${encodeURIComponent(ds.name)}` : null);
  const [rules, setRules] = useState<string | null>(null);
  if (!ds) return null;
  const cols = Object.entries(ds.profile?.columns || {}) as [string, any][];
  const validate = async (custom?: any) => {
    try { await api.post(`datasets/${id}/validate`, custom ? { rules: custom } : {}); reload(); toast("Validation complete"); setRules(null); }
    catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <>
      <PageHead crumbs={<><Link to="/data">Datasets</Link> / {ds.name}</>} title={<>{ds.name} <span className="chip">v{ds.version}</span></>}
        sub={ds.description || `${fmt.num(ds.row_count, 0)} rows · ${cols.length} columns · ${fmt.bytes(ds.size_bytes)} parquet snapshot`}
        actions={<><Badge>{ds.validation_status}</Badge><Button onClick={() => validate()}>Re-validate</Button>
          <Button onClick={() => setRules(JSON.stringify(ds.latest_validation?.ruleset || [], null, 2))}>Edit rules</Button></>} />
      <div className="grid g4 mb">
        <div className="card card-pad"><div className="tiny muted">DIGEST</div><div className="mono small trunc">{ds.digest}</div></div>
        <div className="card card-pad"><div className="tiny muted">DUPLICATE ROWS</div><div style={{ fontSize: 20, fontWeight: 600 }}>{fmt.num(ds.profile?.duplicate_rows, 0)}</div></div>
        <div className="card card-pad"><div className="tiny muted">TARGET</div><div className="mono">{ds.target_column || "—"}</div></div>
        <div className="card card-pad"><div className="tiny muted">LINEAGE</div><div className="small">{ds.lineage?.origin}{ds.lineage?.parents ? ` ← ${ds.lineage.parents.length} parent(s)` : ""}</div></div>
      </div>
      <Tabs tabs={["Profile", "Validation", "Preview", "Versions & lineage"]} active={tab} onChange={setTab} />
      {tab === "Profile" && (
        <div className="grid g3">{cols.map(([name, c]) => (
          <div key={name} className="card card-pad">
            <div className="row"><b className="mono">{name}</b><span className="spacer" /><span className="chip">{c.type}</span></div>
            <div className="tiny muted" style={{ margin: "4px 0 10px" }}>nulls {fmt.pct(c.null_fraction)} · unique {fmt.num(c.unique, 0)}{c.mean !== undefined ? ` · μ ${fmt.num(c.mean)}` : ""}</div>
            {c.histogram ? <Bars height={70} color="var(--brass)" data={c.histogram.counts.map((v: number, i: number) => ({ label: fmt.num(c.histogram.edges[i], 1), value: v }))} />
              : c.top_values ? <Bars height={70} color="var(--blue)" data={Object.entries(c.top_values).slice(0, 8).map(([k, v]) => ({ label: k, value: v as number }))} /> : null}
          </div>))}</div>
      )}
      {tab === "Validation" && <Card>{ds.latest_validation ? <ValidationReport report={ds.latest_validation.report} /> : <Empty title="Not validated yet" />}</Card>}
      {tab === "Preview" && preview && (
        <Card pad={false}><div className="table-wrap"><table className="table"><thead><tr>{preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{preview.rows.map((r: any, i: number) => <tr key={i}>{preview.columns.map((c: string) => <td key={c} className="mono small">{String(r[c] ?? "∅")}</td>)}</tr>)}</tbody></table></div></Card>
      )}
      {tab === "Versions & lineage" && (
        <div className="grid g2">
          <Card title="Versions" pad={false}><table className="table"><tbody>{(versions || []).map((v) => (
            <tr key={v.id}><td><Link to={`/data/${v.id}`}><span className="chip">v{v.version}</span></Link></td><td>{fmt.num(v.row_count, 0)} rows</td><td><Badge>{v.validation_status}</Badge></td><td className="mono tiny">{fmt.digest(v.digest)}</td><td className="tiny muted">{fmt.ago(v.created_at)}</td></tr>))}</tbody></table></Card>
          <Card title="Lineage"><KV items={Object.entries(ds.lineage || {}).map(([k, v]) => [k, <span className="mono small">{Array.isArray(v) ? v.map((x) => <Link key={x} to={`/data/${x}`} className="chip">{x}</Link>) : String(v)}</span>])} />
            {ds.lineage_children?.length > 0 && <div className="mt small">Derived datasets: {ds.lineage_children.map((c: string) => <Link key={c} to={`/data/${c}`} className="chip">{c}</Link>)}</div>}</Card>
        </div>
      )}
      {rules !== null && (
        <Modal wide title="Validation ruleset" onClose={() => setRules(null)} footer={<><Button onClick={() => setRules(null)}>Cancel</Button><Button kind="primary" onClick={() => { try { validate(JSON.parse(rules)); } catch { toast("Invalid JSON", "err"); } }}>Validate with these rules</Button></>}>
          <div className="small muted">Rules with <span className="chip">"severity": "error"</span> are mandatory and block training. Types: min_rows, required_columns, column_types, max_null_fraction, unique, max_duplicate_fraction, range, allowed_values, regex, outlier_fraction, target_present, class_balance, split_integrity, leakage, pii_scan.</div>
          <textarea rows={18} value={rules} onChange={(e) => setRules(e.target.value)} />
        </Modal>
      )}
    </>
  );
}

export { CodeBlock };
