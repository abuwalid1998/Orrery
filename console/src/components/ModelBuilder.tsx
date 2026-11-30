// Model Builder: goal (learning type) → algorithm (with advisor) → typed parameters (+ auto-tune) → run settings.
import { Brain, Check, ChevronLeft, ChevronRight, Lightbulb, Sparkles, Wand2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { fmt, useApp, useFetch } from "../hooks";
import { Badge, Button, Field, Modal } from "./ui";

const STEPS = ["Data & goal", "Algorithm", "Parameters", "Run"];
const EXTRA: Record<string, string> = { peft: "llm", transformers: "llm", torch: "torch", xgboost: "xgboost", lightgbm: "lightgbm" };
const LEARNING_TONE: Record<string, string> = { supervised: "blue", unsupervised: "violet", generative: "brass" };

type Param = { name: string; type: string; default: any; min?: number; max?: number; choices?: any[]; description?: string; nullable?: boolean; advanced?: boolean; log?: boolean };

export default function ModelBuilder({ onClose, onDone, initialTask = "" }: { onClose: () => void; onDone: (runs: any[]) => void; initialTask?: string }) {
  const { project, toast } = useApp();
  const [catalog] = useFetch<any>("training-tasks");
  const [templates] = useFetch<any[]>("training-templates");
  const [datasets] = useFetch<any[]>(`datasets?project_id=${project.id}`);
  const [envs] = useFetch<any[]>("environments");
  const [step, setStep] = useState(0);
  const [datasetId, setDatasetId] = useState("");
  const [task, setTask] = useState<string>(initialTask);
  const [picked, setPicked] = useState<boolean>(!!initialTask);  // user chose the goal (vs. advisor's suggestion)
  const [suggested, setSuggested] = useState<any>(null);
  const [target, setTarget] = useState<string>("");
  const [advice, setAdvice] = useState<any>(null);
  const [adviceErr, setAdviceErr] = useState<string>("");
  const [selected, setSelected] = useState<string[]>([]);
  const [params, setParams] = useState<Record<string, Record<string, any>>>({});
  const [tuning, setTuning] = useState<Record<string, any>>({});
  const [focus, setFocus] = useState<string>("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [exclude, setExclude] = useState<string[]>([]);
  const [run, setRun] = useState<any>({ experiment: "default", name: "", register_as: "", environment_id: "", seed: 42, test_size: 0.2 });
  const [code, setCode] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);

  const ds = (datasets || []).find((d) => d.id === datasetId);
  const columns: string[] = (ds?.schema?.columns || []).map((c: any) => c.name);
  const tasks: any[] = catalog?.tasks || [];
  const taskInfo = tasks.find((t) => t.name === task);
  const learning = taskInfo?.learning;
  const tplBy = useMemo(() => Object.fromEntries((templates || []).map((t) => [t.name, t])), [templates]);

  useEffect(() => { if (datasets?.length && !datasetId) { setDatasetId(datasets[0].id); setTarget(datasets[0].target_column || ""); } }, [datasets]);

  // Ask the advisor whenever data, goal or target change.
  useEffect(() => {
    if (!datasetId) return;
    const t = setTimeout(() => {
      api.post("training/recommend", { dataset_id: datasetId, target: learning === "generative" ? null : target || null, task_type: picked ? task : null })
        .then((a) => { setAdvice(a); setAdviceErr(""); if (!picked) { setSuggested(a); setTask(a.task_type); } })
        .catch((e) => { setAdvice(null); setAdviceErr(e.message); });
    }, 250);
    return () => clearTimeout(t);
  }, [datasetId, task, target, picked]);
  const pickTask = (name: string) => { setPicked(true); setTask(name); setSelected([]); };

  const recs: any[] = advice?.task_type === task ? advice.recommendations : [];
  const others = (templates || []).filter((t) => t.task_types.includes(task) && !recs.find((r) => r.template === t.name));

  const choose = (name: string) => {
    setFocus(name);
    setSelected((s) => (s.includes(name) ? s.filter((x) => x !== name) : [...s, name]));
    if (!params[name]) {
      const rec = recs.find((r) => r.template === name);
      setParams((p) => ({ ...p, [name]: { ...(tplBy[name]?.default_params || {}), ...(rec?.params || {}) } }));
      setTuning((t) => ({ ...t, [name]: rec?.tuning?.enabled ? rec.tuning : { enabled: false, method: "random", trials: 20, cv: 3 } }));
    }
  };

  const canNext = [
    !!datasetId && !!task && (learning !== "supervised" || !!target),
    selected.length > 0,
    selected.every((s) => s !== "custom" || code),
    true,
  ][step];

  const launch = async () => {
    setBusy(true);
    const created: any[] = [];
    try {
      for (const name of selected) {
        const body: any = {
          project_id: project.id, dataset_id: datasetId, template: name, task_type: task,
          target: learning === "generative" ? null : target || null, params: params[name] || {},
          tuning: tuning[name]?.enabled ? tuning[name] : null, exclude_columns: exclude,
          experiment: run.experiment, seed: Number(run.seed), test_size: Number(run.test_size),
          name: run.name ? (selected.length > 1 ? `${run.name} · ${name}` : run.name) : null,
          register_as: run.register_as || null, environment_id: run.environment_id || null,
          allow_warnings: ds?.validation_status === "PASS_WITH_WARNINGS",
          override_reason: ds?.validation_status === "PASS_WITH_WARNINGS" ? "accepted in model builder" : null,
        };
        if (name === "custom") {
          const fd = new FormData(); fd.append("spec", JSON.stringify(body)); fd.append("code", code!);
          created.push(await api.form("/api/v1/training-runs/custom", fd));
        } else created.push(await api.post("training-runs", body));
      }
      toast(created.length > 1 ? `${created.length} candidate runs queued` : "Training run queued");
      onDone(created);
    } catch (e: any) { toast(e.message, "err"); } finally { setBusy(false); }
  };

  return (
    <Modal wide title={<span className="row"><Brain size={18} /> Model Builder</span>} onClose={onClose}
      footer={<>
        {step > 0 && <Button icon={<ChevronLeft />} onClick={() => setStep(step - 1)}>Back</Button>}
        <span className="spacer" />
        {step < 3 ? <Button kind="primary" disabled={!canNext} onClick={() => setStep(step + 1)}>Next <ChevronRight size={16} /></Button>
          : <Button kind="primary" icon={<Sparkles />} disabled={busy} onClick={launch}>{selected.length > 1 ? `Train ${selected.length} candidates` : "Train model"}</Button>}
      </>}>
      <div className="stepper">{STEPS.map((s, i) => (
        <button key={s} className={`step ${i === step ? "active" : ""} ${i < step ? "done" : ""}`} onClick={() => i < step && setStep(i)}>
          <span className="num">{i < step ? <Check size={12} /> : i + 1}</span>{s}</button>))}</div>

      {step === 0 && (
        <div className="stack">
          <div className="grid g2">
            <Field label="Dataset"><select value={datasetId} onChange={(e) => { const d = datasets?.find((x) => x.id === e.target.value); setDatasetId(e.target.value); setTarget(d?.target_column || ""); setPicked(false); setSelected([]); }}>
              {(datasets || []).map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version} · {d.row_count} rows · {d.validation_status}</option>)}</select></Field>
            {learning !== "generative" && (
              <Field label={learning === "supervised" ? "Target — the column to predict" : "Known labels (optional)"} hint={learning === "unsupervised" ? "used only to evaluate" : undefined}>
                <select value={target} onChange={(e) => { setTarget(e.target.value); if (!picked || learning === "supervised") { setPicked(false); setSelected([]); } }}>
                  <option value="">{learning === "supervised" ? "— choose —" : "none"}</option>{columns.map((c) => <option key={c}>{c}</option>)}</select></Field>)}
          </div>
          <div className="small muted">What do you want the model to do? The learning type decides whether a target column is needed.</div>
          {(["supervised", "unsupervised", "generative"] as const).map((lt) => (
            <div key={lt}>
              <div className="row mb"><Badge tone={LEARNING_TONE[lt]} pulse={false}>{lt}</Badge><span className="tiny muted">{catalog?.learning_types?.[lt]}</span></div>
              <div className="grid g3">{tasks.filter((t) => t.learning === lt).map((t) => (
                <button key={t.name} className={`choice ${task === t.name ? "on" : ""}`} onClick={() => pickTask(t.name)}>
                  <b>{t.title}</b><span className="tiny muted">{t.description}</span>
                  {suggested?.task_type === t.name && <span className="chip"><Lightbulb size={12} /> suggested for this data</span>}
                </button>))}</div>
            </div>))}
          {advice && advice.task_type === task && <AdviceNote advice={picked && suggested && suggested.task_type !== task ? { ...advice, reasons: [...advice.reasons, `the advisor would suggest: ${suggested.task.title.toLowerCase()}`] } : advice} />}
          {adviceErr && <div className="small" style={{ color: "var(--amber)" }}>{adviceErr}</div>}
        </div>)}

      {step === 1 && (
        <div className="stack">
          <div className="small muted">Ranked for <b>{ds?.name}</b> ({taskInfo?.title?.toLowerCase()}). Select several to train them as competing candidates and compare them in the experiment.</div>
          {recs.length > 0 && recs.every((r) => !r.available) && others.every((t) => !t.available) && (
            <div className="card card-pad small" style={{ borderColor: "var(--amber)" }}>
              <b>None of the algorithms for this goal can run yet.</b> They need extra libraries on the execution environment — see the
              install command on each card, or pick another environment in the last step if a GPU/LLM machine is registered.
            </div>)}
          {recs.map((r) => <AlgoCard key={r.template} t={tplBy[r.template]} rec={r} on={selected.includes(r.template)} onClick={() => choose(r.template)} />)}
          {others.length > 0 && <div className="tiny muted mt">Other algorithms</div>}
          {others.map((t) => <AlgoCard key={t.name} t={t} on={selected.includes(t.name)} onClick={() => choose(t.name)} />)}
        </div>)}

      {step === 2 && (
        <div className="stack">
          {selected.length > 1 && <div className="tabs">{selected.map((s) => <button key={s} className={`tab ${(focus || selected[0]) === s ? "active" : ""}`} onClick={() => setFocus(s)}>{tplBy[s]?.title || s}</button>)}</div>}
          {(() => {
            const name = selected.includes(focus) ? focus : selected[0];
            const t = tplBy[name];
            if (!t) return null;
            if (name === "custom") return (
              <Field label="train.py" hint="define train(ctx) and return a fitted estimator">
                <input type="file" accept=".py" onChange={(e) => setCode(e.target.files?.[0] || null)} /></Field>);
            const ps: Param[] = t.params || [];
            const shown = ps.filter((p) => showAdvanced || !p.advanced);
            const tu = tuning[name] || { enabled: false };
            return (
              <>
                <div className="row"><b>{t.title}</b><span className="chip">{t.framework}</span><span className="spacer" />
                  <label className="check tiny"><input type="checkbox" checked={showAdvanced} onChange={(e) => setShowAdvanced(e.target.checked)} /> show advanced</label>
                  <Button size="sm" onClick={() => setParams({ ...params, [name]: { ...t.default_params, ...(recs.find((r) => r.template === name)?.params || {}) } })}>Reset to suggested</Button></div>
                <div className="grid g2">{shown.map((p) => (
                  <ParamInput key={p.name} p={p} value={params[name]?.[p.name]} onChange={(v) => setParams({ ...params, [name]: { ...params[name], [p.name]: v } })} />))}</div>
                {t.tunable && learning !== "generative" && (
                  <div className="card card-pad">
                    <label className="check"><input type="checkbox" checked={!!tu.enabled} onChange={(e) => setTuning({ ...tuning, [name]: { ...tu, enabled: e.target.checked } })} />
                      <Wand2 size={14} /> <b>Auto-tune</b> <span className="tiny muted">— {learning === "unsupervised" ? "pick the number of clusters by silhouette score" : "cross-validated search over the parameter ranges above; the best combination is trained on all training data"}</span></label>
                    {tu.enabled && learning === "supervised" && (
                      <div className="grid g3 mt">
                        <Field label="Search"><select value={tu.method || "random"} onChange={(e) => setTuning({ ...tuning, [name]: { ...tu, method: e.target.value } })}><option value="random">random</option><option value="grid">grid</option></select></Field>
                        <Field label="Trials"><input className="input" type="number" min={1} max={500} value={tu.trials ?? 20} onChange={(e) => setTuning({ ...tuning, [name]: { ...tu, trials: Number(e.target.value) } })} /></Field>
                        <Field label="CV folds"><input className="input" type="number" min={2} max={10} value={tu.cv ?? 3} onChange={(e) => setTuning({ ...tuning, [name]: { ...tu, cv: Number(e.target.value) } })} /></Field>
                      </div>)}
                  </div>)}
              </>);
          })()}
          {learning !== "generative" && columns.length > 0 && (
            <Field label="Exclude columns" hint="IDs, leakage, free text">
              <div className="row wrap">{columns.filter((c) => c !== target).map((c) => (
                <label key={c} className={`chip click ${exclude.includes(c) ? "on" : ""}`}>
                  <input type="checkbox" hidden checked={exclude.includes(c)} onChange={() => setExclude((x) => (x.includes(c) ? x.filter((y) => y !== c) : [...x, c]))} />{exclude.includes(c) ? "✕ " : ""}{c}</label>))}</div>
            </Field>)}
        </div>)}

      {step === 3 && (
        <div className="stack">
          <div className="grid g2">
            <Field label="Experiment"><input className="input" value={run.experiment} onChange={(e) => setRun({ ...run, experiment: e.target.value })} /></Field>
            <Field label="Run name" hint="optional"><input className="input" value={run.name} onChange={(e) => setRun({ ...run, name: e.target.value })} /></Field>
            <Field label="Register output as model" hint="optional"><input className="input" value={run.register_as} placeholder="e.g. churn-model" onChange={(e) => setRun({ ...run, register_as: e.target.value })} /></Field>
            <Field label="Execution environment"><select value={run.environment_id} onChange={(e) => setRun({ ...run, environment_id: e.target.value })}>
              <option value="">default (localhost)</option>{(envs || []).map((e) => <option key={e.id} value={e.id}>{e.name} · {e.type} · {e.status}{e.capabilities?.gpus?.length ? " · GPU" : ""}</option>)}</select></Field>
            <Field label="Seed"><input className="input" type="number" value={run.seed} onChange={(e) => setRun({ ...run, seed: e.target.value })} /></Field>
            <Field label={learning === "generative" ? "Held-out share" : "Test split"}><input className="input" type="number" step="0.05" min={0.05} max={0.5} value={run.test_size} onChange={(e) => setRun({ ...run, test_size: e.target.value })} /></Field>
          </div>
          <div className="card card-pad small">
            <b>Summary</b>
            <div className="mt">{ds?.name} v{ds?.version} → <Badge tone={LEARNING_TONE[learning]} pulse={false}>{learning}</Badge> {taskInfo?.title?.toLowerCase()}
              {learning === "supervised" && <> predicting <span className="mono">{target}</span></>}</div>
            {selected.map((s) => <div key={s} className="mono tiny mt">{s} {JSON.stringify(params[s] || {})}{tuning[s]?.enabled ? ` · auto-tune (${tuning[s].method || "random"}, ${tuning[s].trials ?? 20} trials)` : ""}</div>)}
            {exclude.length > 0 && <div className="tiny muted mt">excluding: {exclude.join(", ")}</div>}
          </div>
          {ds?.validation_status === "PASS_WITH_WARNINGS" && <div className="small" style={{ color: "var(--amber)" }}>This dataset passed with warnings — launching records an audited override.</div>}
        </div>)}
    </Modal>
  );
}

function AdviceNote({ advice }: { advice: any }) {
  return (
    <div className="card card-pad small" style={{ borderColor: "var(--brass)" }}>
      <div className="row"><Lightbulb size={16} color="var(--brass)" /><b>Advisor</b><span className="tiny muted">primary metric: {advice.primary_metric}</span></div>
      <ul className="tiny" style={{ margin: "6px 0 0 18px" }}>{advice.reasons.map((r: string) => <li key={r}>{r}</li>)}</ul>
      {advice.warnings?.length > 0 && <ul className="tiny" style={{ margin: "6px 0 0 18px", color: "var(--amber)" }}>{advice.warnings.map((w: string) => <li key={w}>{w}</li>)}</ul>}
    </div>);
}

function AlgoCard({ t, rec, on, onClick }: { t: any; rec?: any; on: boolean; onClick: () => void }) {
  if (!t) return null;
  const available = rec ? rec.available : t.available;
  return (
    <button className={`choice wide ${on ? "on" : ""}`} onClick={onClick} disabled={!available}>
      <div className="row">
        <input type="checkbox" readOnly checked={on} />
        {rec && <span className="rank">#{rec.rank}</span>}
        <b>{t.title}</b><span className="chip">{t.framework}</span>
        {!available && <Badge tone="amber" pulse={false}>{`needs ${t.requires || t.framework}`}</Badge>}
        <span className="spacer" />{rec && <span className="tiny muted">fit {rec.score}/100</span>}
      </div>
      <div className="tiny muted">{t.description}</div>
      {rec?.reasons?.length > 0 && <div className="tiny" style={{ color: "var(--brass)" }}>{rec.reasons.join(" · ")}</div>}
      {!available && <div className="small install-hint">Not installed where training runs. On that machine (the same Python that runs <span className="mono">orrery</span>) install{" "}
        <span className="mono">pip install "orrery[{EXTRA[t.requires || t.framework] || t.framework}]"</span> — it is detected within a minute, no restart needed.</div>}
      {t.when_to_use && <div className="tiny"><b>When:</b> {t.when_to_use}</div>}
      {(t.strengths?.length > 0 || t.caveats?.length > 0) && <div className="tiny muted">{t.strengths?.map((s: string) => `+ ${s}`).join("  ")} {t.caveats?.map((s: string) => `− ${s}`).join("  ")}</div>}
    </button>);
}

function ParamInput({ p, value, onChange }: { p: Param; value: any; onChange: (v: any) => void }) {
  const v = value === undefined ? p.default : value;
  const range = p.min !== undefined || p.max !== undefined ? `${p.min ?? "−∞"} … ${p.max ?? "∞"}${p.log ? " (log)" : ""}` : undefined;
  let input;
  if (p.type === "bool") input = <label className="check"><input type="checkbox" checked={!!v} onChange={(e) => onChange(e.target.checked)} /> {v ? "on" : "off"}</label>;
  else if (p.type === "choice") input = (
    <select value={v === null ? "__null" : String(v)} onChange={(e) => { const raw = e.target.value; onChange(raw === "__null" ? null : (p.choices || []).find((c) => String(c) === raw)); }}>
      {(p.choices || []).map((c) => <option key={String(c)} value={c === null ? "__null" : String(c)}>{c === null ? "none" : String(c)}</option>)}</select>);
  else if (p.type === "int" || p.type === "float") input = (
    <input className="input" type="number" step={p.type === "int" ? 1 : "any"} min={p.min} max={p.max} value={v ?? ""} placeholder={p.nullable ? "empty = none" : ""}
      onChange={(e) => onChange(e.target.value === "" ? (p.nullable ? null : p.default) : p.type === "int" ? parseInt(e.target.value) : parseFloat(e.target.value))} />);
  else input = <input className="input" value={v ?? ""} onChange={(e) => onChange(e.target.value)} />;
  const bad = (p.type === "int" || p.type === "float") && v !== null && v !== undefined && ((p.min !== undefined && v < p.min) || (p.max !== undefined && v > p.max));
  return (
    <Field label={p.name} hint={range}>
      {input}
      {p.description && <span className="tiny muted">{p.description}</span>}
      {bad && <span className="tiny" style={{ color: "var(--red)" }}>outside the allowed range</span>}
    </Field>);
}

export function metricSummary(m: Record<string, any>) {
  const keys = ["test_f1", "test_accuracy", "test_roc_auc", "test_r2", "test_rmse", "test_silhouette", "test_n_clusters",
    "test_anomaly_rate", "test_recall", "test_explained_variance", "test_perplexity", "test_eval_loss"];
  return keys.filter((k) => m?.[k] !== undefined).slice(0, 3).map((k) => `${k.replace("test_", "")} ${fmt.num(m[k], 3)}`).join(" · ") || "—";
}
