import { CheckCircle2, FlaskRound, Pause, Play, Plus, Square, Telescope, Trophy, XCircle } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Badge, Button, Card, Empty, Field, KV, Modal, PageHead, Tabs } from "../components/ui";
import { fmt, useApp, useFetch } from "../hooks";

export default function Testing() {
  const [tab, setTab] = useState("Shadow deployments");
  return (
    <>
      <PageHead title="Shadow & Testing" sub="Shadow traffic never affects user responses; canary does. Fuzz, synthetic, replay and labeled evaluation are distinct — random inputs test robustness, not quality." />
      <Tabs tabs={["Shadow deployments", "Scenario suites", "Replay", "Synthetic traffic"]} active={tab} onChange={setTab} />
      {tab === "Shadow deployments" && <Shadows />}
      {tab === "Scenario suites" && <Suites />}
      {tab === "Replay" && <Replay />}
      {tab === "Synthetic traffic" && <Synthetic />}
    </>
  );
}

function Shadows() {
  const { project, toast } = useApp();
  const [tests, , reload] = useFetch<any[]>(project ? `shadow-tests?project_id=${project.id}` : null, 5000);
  const [sel, setSel] = useState<string | null>(null);
  const active = sel || tests?.[0]?.id;
  const [rep] = useFetch<any>(active ? `shadow-tests/${active}/report` : null, 4000);
  const [open, setOpen] = useState(false);
  const act = async (a: string) => { try { await api.post(`shadow-tests/${active}/${a}`, { reason: "console" }); toast(`shadow test ${a}`); reload(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <>
      <div className="row mb"><span className="spacer" /><Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>New shadow test</Button></div>
      {!tests?.length ? <Card><Empty title="No shadow tests" icon={<Telescope />}>Mirror a sample of production traffic to a candidate model and compare — with zero user impact.</Empty></Card> : (
        <div className="grid g-main">
          <Card title={rep ? <>Comparison report <Badge>{rep.status}</Badge></> : "Report"} actions={<>
            <Button size="sm" icon={<Pause />} onClick={() => act("pause")}>Pause</Button><Button size="sm" icon={<Play />} onClick={() => act("resume")}>Resume</Button>
            <Button size="sm" icon={<Square />} onClick={() => act("stop")}>Stop</Button><Button size="sm" kind="primary" icon={<Trophy />} onClick={() => confirm("Promote the shadow model to primary (as a new revision)?") && act("promote")}>Promote</Button></>}>
            {rep && <>
              <div className="grid g4 mb">
                <div><div className="tiny muted">MIRRORED</div><div style={{ fontSize: 22, fontWeight: 600 }}>{rep.mirrored_requests}</div></div>
                <div><div className="tiny muted">COVERAGE</div><div style={{ fontSize: 22, fontWeight: 600 }}>{fmt.pct(rep.coverage)}</div></div>
                <div><div className="tiny muted">AGREEMENT</div><div style={{ fontSize: 22, fontWeight: 600, color: "var(--brass)" }}>{fmt.pct(rep.agreement_rate)}</div></div>
                <div><div className="tiny muted">MEAN |Δ|</div><div style={{ fontSize: 22, fontWeight: 600 }}>{fmt.num(rep.output_difference.mean, 4)}</div></div>
              </div>
              <table className="table"><thead><tr><th></th><th>Deployment</th><th>Version</th><th>p50</th><th>p95</th><th>Error rate</th></tr></thead><tbody>
                {["primary", "shadow"].map((k) => <tr key={k}><td><Badge tone={k === "primary" ? "brass" : "violet"}>{k}</Badge></td><td>{rep[k].deployment}</td><td>v{rep[k].model_version}</td>
                  <td className="mono">{fmt.ms(rep[k].p50_latency_ms)}</td><td className="mono">{fmt.ms(rep[k].p95_latency_ms)}</td><td>{fmt.pct(rep[k].error_rate, 2)}</td></tr>)}</tbody></table>
              <div className="small muted mt">⚠ {rep.limitations}</div></>}
          </Card>
          <Card title="Tests" pad={false}><table className="table"><tbody>{tests.map((t) => (
            <tr key={t.id} className="click" onClick={() => setSel(t.id)} style={{ background: t.id === active ? "var(--surface-2)" : undefined }}>
              <td><b>{t.name}</b><div className="tiny muted">sample {fmt.pct(t.sample_rate, 0)} · masked {t.masked_fields.join(", ") || "none"}</div></td><td className="right"><Badge>{t.status}</Badge></td></tr>))}</tbody></table></Card>
        </div>)}
      {open && <NewShadow onClose={() => { setOpen(false); reload(); }} />}
    </>
  );
}

function NewShadow({ onClose }: { onClose: () => void }) {
  const { project, toast } = useApp();
  const [deps] = useFetch<any[]>(`deployments?project_id=${project.id}`);
  const [models] = useFetch<any[]>(`models?project_id=${project.id}`);
  const [f, setF] = useState<any>({ name: "challenger", primary: "", model: "", version: "", sample: 1, masked: "" });
  const [versions] = useFetch<any[]>(f.model || models?.[0]?.id ? `models/${f.model || models?.[0]?.id}/versions` : null);
  const submit = async () => {
    try {
      await api.post("shadow-tests", { project_id: project.id, name: f.name, primary_deployment_id: f.primary || deps?.filter((d) => d.role !== "shadow")[0]?.id,
        shadow_model_version_id: f.version || versions?.[0]?.id, sample_rate: Number(f.sample), masked_fields: f.masked.split(",").map((s: string) => s.trim()).filter(Boolean) });
      toast("Shadow deployment starting"); onClose();
    } catch (e: any) { toast(e.message, "err"); }
  };
  return (
    <Modal title="New shadow test" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button kind="primary" onClick={submit}>Start shadowing</Button></>}>
      <Field label="Name"><input className="input" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
      <Field label="Primary deployment"><select value={f.primary} onChange={(e) => setF({ ...f, primary: e.target.value })}>{(deps || []).filter((d) => d.role !== "shadow").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>
      <div className="grid g2">
        <Field label="Candidate model"><select value={f.model} onChange={(e) => setF({ ...f, model: e.target.value, version: "" })}>{(models || []).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
        <Field label="Version"><select value={f.version} onChange={(e) => setF({ ...f, version: e.target.value })}>{(versions || []).map((v) => <option key={v.id} value={v.id}>v{v.version} · {v.stage}</option>)}</select></Field>
      </div>
      <Field label={`Sample rate: ${Math.round(f.sample * 100)}%`}><input type="range" min={0.05} max={1} step={0.05} value={f.sample} onChange={(e) => setF({ ...f, sample: e.target.value })} /></Field>
      <Field label="Masked fields" hint="tokenised in stored shadow telemetry"><input className="input" value={f.masked} onChange={(e) => setF({ ...f, masked: e.target.value })} placeholder="email, national_id" /></Field>
    </Modal>
  );
}

const SUITE = JSON.stringify([
  { name: "typical applicant", input: {}, expect: {}, severity: "major", tags: ["smoke"] },
  { name: "rejects malformed input", input: { unexpected_field: 1 }, expect_error: "contract_violation", severity: "critical", tags: ["contract"] },
], null, 2);

function Suites() {
  const { project, toast } = useApp();
  const [suites, , reload] = useFetch<any[]>(project ? `scenario-suites?project_id=${project.id}` : null);
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("regression");
  const [body, setBody] = useState(SUITE);
  const [result, setResult] = useState<any>(null);
  const run = async (sid: string, depId: string) => { try { setResult(await api.post(`scenario-suites/${sid}/run`, { deployment_id: depId })); reload(); } catch (e: any) { toast(e.message, "err"); } };
  return (
    <>
      <div className="row mb"><span className="spacer" /><Button kind="primary" icon={<Plus />} onClick={() => setOpen(true)}>New suite</Button></div>
      <div className="grid g2">
        <Card title="Scenario suites" pad={false}>{!suites?.length ? <Empty title="No suites" icon={<FlaskRound />} /> : <table className="table"><tbody>{suites.map((s) => (
          <tr key={s.id}><td><b>{s.name}</b> <span className="chip">v{s.version}</span><div className="tiny muted">{s.scenarios.length} scenarios · last: {s.recent_runs?.[0]?.status || "never run"}</div></td>
            <td className="right"><select style={{ width: 170, display: "inline-block" }} id={`dep-${s.id}`}>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select>{" "}
              <Button size="sm" icon={<Play />} onClick={() => run(s.id, (document.getElementById(`dep-${s.id}`) as HTMLSelectElement).value)}>Run</Button></td></tr>))}</tbody></table>}</Card>
        <Card title="Last run">{!result ? <Empty title="Run a suite to see results" /> : <>
          <div className="row mb"><Badge>{result.status}</Badge><span className="small muted">{result.summary.passed}/{result.summary.total} passed · {result.summary.failed_critical} critical failures</span></div>
          <table className="table"><tbody>{result.results.map((r: any, i: number) => (
            <tr key={i}><td>{r.passed ? <CheckCircle2 size={16} color="var(--green)" /> : <XCircle size={16} color="var(--red)" />}</td><td><b>{r.name}</b><div className="tiny muted">{r.tags.join(", ")}</div></td>
              <td><Badge tone={r.severity === "critical" ? "red" : "amber"}>{r.severity}</Badge></td><td className="mono tiny trunc" style={{ maxWidth: 220 }}>{JSON.stringify(r.actual)}</td><td className="mono small">{fmt.ms(r.latency_ms)}</td></tr>))}</tbody></table></>}</Card>
      </div>
      {open && (
        <Modal wide title="New scenario suite" onClose={() => setOpen(false)} footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button kind="primary" onClick={async () => {
          try { await api.post("scenario-suites", { project_id: project.id, name, scenarios: JSON.parse(body) }); setOpen(false); reload(); toast("Suite saved"); } catch (e: any) { toast(e.message, "err"); } }}>Save</Button></>}>
          <Field label="Name"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Field>
          <Field label="Scenarios" hint="input · expect (partial match) · tolerance · expect_error · max_latency_ms · severity · tags"><textarea rows={14} value={body} onChange={(e) => setBody(e.target.value)} /></Field>
        </Modal>)}
    </>
  );
}

function Replay() {
  const { project, toast } = useApp();
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null);
  const [source, setSource] = useState("");
  const [target, setTarget] = useState("");
  const [hours, setHours] = useState(24);
  const [limit, setLimit] = useState(200);
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try { setRes(await api.post(`deployments/${target || deps?.[0]?.id}/replay`, { source_deployment_id: source || null, window_s: hours * 3600, limit })); }
    catch (e: any) { toast(e.message, "err"); } finally { setBusy(false); }
  };
  return (
    <div className="grid g2">
      <Card title="Replay production traffic" sub="re-send captured requests, oldest first, to a target deployment and compare answers (FR-SH-07)">
        <div className="stack">
          <Field label="Source of captured traffic"><select value={source} onChange={(e) => setSource(e.target.value)}><option value="">same as target</option>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>
          <Field label="Replay against"><select value={target} onChange={(e) => setTarget(e.target.value)}>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name} (v{d.model_version})</option>)}</select></Field>
          <div className="grid g2">
            <Field label={`Window: last ${hours} h`}><input type="range" min={1} max={168} value={hours} onChange={(e) => setHours(Number(e.target.value))} /></Field>
            <Field label="Max requests"><input className="input" type="number" value={limit} onChange={(e) => setLimit(Number(e.target.value))} /></Field>
          </div>
          <Button kind="primary" icon={<Play />} disabled={busy} onClick={run}>{busy ? "Replaying…" : "Replay"}</Button>
          <div className="tiny muted">Only requests captured under the privacy policy are replayable; masked (tokenised) payloads are skipped.</div>
        </div>
      </Card>
      <Card title="Replay report">{!res ? <Empty title="No replay yet" /> : <>
        <div className="grid g4 mb">
          <div><div className="tiny muted">REPLAYED</div><div style={{ fontSize: 22, fontWeight: 600 }}>{res.replayed}</div></div>
          <div><div className="tiny muted">AGREEMENT</div><div style={{ fontSize: 22, fontWeight: 600, color: "var(--brass)" }}>{fmt.pct(res.agreement_rate)}</div></div>
          <div><div className="tiny muted">ERRORS</div><div style={{ fontSize: 22, fontWeight: 600 }}>{res.errors}</div></div>
          <div><div className="tiny muted">SKIPPED</div><div style={{ fontSize: 22, fontWeight: 600 }}>{res.skipped_masked}</div></div>
        </div>
        <KV items={[["Source → target", `${res.source} → ${res.target}`], ["Mean |Δ| / max", `${fmt.num(res.output_difference.mean, 4)} / ${fmt.num(res.output_difference.max, 4)}`],
          ["p50 original / replayed", `${fmt.ms(res.latency_ms.original_p50)} / ${fmt.ms(res.latency_ms.replayed_p50)}`]]} />
        {res.disagreements?.length > 0 && <table className="table mt"><thead><tr><th>Request</th><th>Original</th><th>Replayed</th></tr></thead><tbody>
          {res.disagreements.map((x: any) => <tr key={x.request_id}><td className="mono tiny">{fmt.short(x.request_id, 18)}</td><td>{String(x.original)}</td><td>{String(x.replayed)}</td></tr>)}</tbody></table>}
        <div className="small muted mt">{res.note}</div></>}</Card>
    </div>
  );
}

function Synthetic() {
  const { project, toast } = useApp();
  const [deps] = useFetch<any[]>(project ? `deployments?project_id=${project.id}` : null);
  const [dep, setDep] = useState("");
  const [mode, setMode] = useState("synthetic");
  const [count, setCount] = useState(100);
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className="grid g2">
      <Card title="Generate traffic" sub="schema-conforming inputs drawn from the training profile (synthetic) or adversarial edge cases (fuzz)">
        <div className="stack">
          <Field label="Deployment"><select value={dep} onChange={(e) => setDep(e.target.value)}>{(deps || []).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></Field>
          <Field label="Mode"><select value={mode} onChange={(e) => setMode(e.target.value)}><option value="synthetic">synthetic — realistic distribution</option><option value="fuzz">fuzz — out-of-range, nulls, wrong types</option></select></Field>
          <Field label={`Requests: ${count}`}><input type="range" min={10} max={1000} step={10} value={count} onChange={(e) => setCount(Number(e.target.value))} /></Field>
          <Button kind="primary" disabled={busy} onClick={async () => { setBusy(true); try { setRes(await api.post(`deployments/${dep || deps?.[0]?.id}/synthetic-traffic`, { mode, count })); } catch (e: any) { toast(e.message, "err"); } finally { setBusy(false); } }}>{busy ? "Sending…" : "Send"}</Button>
        </div>
      </Card>
      <Card title="Result">{res ? <><KV items={[["Mode", res.mode], ["Sent", res.sent], ...Object.entries(res.status_codes).map(([k, v]) => [`HTTP ${k}`, String(v)] as [string, string])]} /><div className="small muted mt">{res.note}</div>
        <Link className="btn sm mt" to={`/deployments/${dep || deps?.[0]?.id}`}>Open dashboard</Link></> : <Empty title="Nothing sent yet" />}</Card>
    </div>
  );
}
