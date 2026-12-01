import { ArrowLeft, ArrowRight, X } from "lucide-react";
import { useEffect, useLayoutEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { OrreryMark } from "./charts";

type TourStep = { target?: string; title: string; body: string; route?: string };

export const TOUR: TourStep[] = [
  { title: "Welcome to Orrery ✦", body: "One control plane for the whole machine-learning lifecycle — from raw data to a live, monitored model. This 2-minute tour shows where everything lives. Use ← → or Esc anytime." },
  { target: '[data-tour="project"]', title: "Projects", body: "Everything belongs to a project: one ML use case with its data, experiments, models, deployments, alerts and audit trail. Switch projects here." },
  { target: '[data-tour="nav/start"]', title: "Getting started", body: "A guided, 7-step walkthrough that builds and deploys your first model with example data. Come back here any time." },
  { target: '[data-tour="nav/"]', title: "Overview", body: "Mission control: inference traffic, latency, errors, deployment health, compute utilisation, recent runs, alerts and audited activity." },
  { target: '[data-tour="nav/data"]', title: "Data & Datasets", body: "Upload files, import from Hugging Face or Kaggle, or connect databases and object storage. Every dataset is an immutable, profiled snapshot behind a mandatory validation gate." },
  { target: '[data-tour="nav/pipelines"]', title: "Pipelines", body: "Reusable preprocessing and feature-engineering DAGs, versioned as code and executed on your compute (impute, encode, scale, split, join…)." },
  { target: '[data-tour="nav/training"]', title: "Training Jobs", body: "Build a model from scratch with the Model Builder: pick a goal (supervised, unsupervised or LLM fine-tuning), let the advisor rank algorithms for your data, set typed parameters or auto-tune them — or upload your own train.py." },
  { target: '[data-tour="nav/experiments"]', title: "Experiments", body: "Compare runs side by side with the exact data, code, parameters, seed and library versions that produced each one." },
  { target: '[data-tour="nav/models"]', title: "Model Registry", body: "Immutable, digest-pinned model versions with lineage, signatures, lifecycle stages, quality gates and auto-generated model cards." },
  { target: '[data-tour="nav/llm"]', title: "LLM Studio", body: "One OpenAI-compatible endpoint for every language model: OpenAI, Azure, Claude, self-hosted and your fine-tuned models — with guardrails, PII redaction, fallback, rate limits, cost tracking and a playground." },
  { target: '[data-tour="nav/knowledge"]', title: "Knowledge Bases (RAG)", body: "Turn PDFs, Word files, web pages and FAQs into a validated, versioned search index in the built-in store, Qdrant or pgvector — then connect any LLM to answer from it with citations, and test retrieval and answer quality." },
  { target: '[data-tour="nav/environments"]', title: "Environments", body: "Where work runs: this laptop, remote servers, GPU boxes or Kubernetes. Agents connect outbound only. Run a readiness check to verify a model can be served there before you deploy." },
  { target: '[data-tour="nav/deployments"]', title: "Deployments", body: "Live model APIs with health checks, smoke tests, scaling, canary releases and one-click rollback — plus ready-to-paste client code." },
  { target: '[data-tour="nav/monitoring"]', title: "Monitoring & Reports", body: "Latency, errors and resources; per-feature drift against the training data; online accuracy from real labels; printable reports." },
  { target: '[data-tour="nav/testing"]', title: "Shadow & Testing", body: "Shadow a challenger on real traffic with zero user impact, replay production requests, run scenario suites and synthetic or fuzz traffic." },
  { target: '[data-tour="nav/automation"]', title: "Automation", body: "Schedules and triggers: nightly pipelines, scheduled ingestion, regression suites on alerts, and gated retraining with canary analysis." },
  { target: '[data-tour="nav/approvals"]', title: "Approvals", body: "Four-eyes control: when a project's policy asks for it, production promotions, quality-gate overrides and changes to protected environments wait here for a second person — never the requester." },
  { target: '[data-tour="nav/alerts"]', title: "Alerts & Notifications", body: "Threshold rules on latency, errors, drift and availability — delivered in-app, by email, webhook, Slack or Teams." },
  { target: '[data-tour="nav/audit"]', title: "Audit Logs", body: "Every significant action, hash-chained so tampering is detectable. Verify the chain and export it to your SIEM." },
  { target: '[data-tour="help"]', title: "Help is always here", body: "Reopen this tour, the getting-started guide, or the API reference from this menu." },
  { title: "Ready for launch 🚀", body: "The fastest way to learn Orrery is to use it. The getting-started guide takes you from an example dataset to a deployed, callable model in about five minutes.", route: "/start" },
];

export default function Tour({ onClose }: { onClose: () => void }) {
  const [i, setI] = useState(0);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const nav = useNavigate();
  const step = TOUR[i];
  const last = i === TOUR.length - 1;

  useLayoutEffect(() => {
    const measure = () => {
      const el = step.target ? document.querySelector(step.target) as HTMLElement | null : null;
      if (el) { el.scrollIntoView({ block: "nearest" }); setRect(el.getBoundingClientRect()); } else setRect(null);
    };
    measure();
    window.addEventListener("resize", measure);
    const t = setTimeout(measure, 60);
    return () => { window.removeEventListener("resize", measure); clearTimeout(t); };
  }, [i, step.target]);

  const finish = (go?: string) => { onClose(); if (go) nav(go); };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") finish();
      if (e.key === "ArrowRight") setI((x) => Math.min(x + 1, TOUR.length - 1));
      if (e.key === "ArrowLeft") setI((x) => Math.max(x - 1, 0));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const pad = 6;
  const W = 360;
  let pos: React.CSSProperties = { left: "50%", top: "50%", transform: "translate(-50%, -50%)" };
  if (rect) {
    const roomRight = window.innerWidth - rect.right > W + 24;
    const left = roomRight ? rect.right + 16 : Math.max(16, Math.min(rect.left, window.innerWidth - W - 16));
    const top = roomRight ? Math.max(16, Math.min(rect.top - 8, window.innerHeight - 260)) : rect.bottom + 14;
    pos = { left, top };
  }
  return (
    <div className="tour-root" role="dialog" aria-modal aria-label="System tour">
      {rect ? <div className="tour-spot" style={{ left: rect.left - pad, top: rect.top - pad, width: rect.width + pad * 2, height: rect.height + pad * 2 }} />
        : <div className="tour-dim" />}
      <div className="card tour-card" style={{ ...pos, width: W }}>
        <div className="row" style={{ marginBottom: 8 }}><OrreryMark size={22} /><span className="tiny muted">{i + 1} / {TOUR.length}</span><span className="spacer" />
          <button className="btn ghost icon-btn sm" onClick={() => finish()} aria-label="Close tour"><X size={14} /></button></div>
        <h2 style={{ marginBottom: 6 }}>{step.title}</h2>
        <div className="small" style={{ color: "var(--text-2)", lineHeight: 1.6 }}>{step.body}</div>
        <div className="tour-dots">{TOUR.map((_, k) => <span key={k} className={k === i ? "on" : ""} />)}</div>
        <div className="row">
          <button className="btn ghost sm" onClick={() => finish()}>Skip</button><span className="spacer" />
          {i > 0 && <button className="btn sm" onClick={() => setI(i - 1)}><ArrowLeft size={14} />Back</button>}
          {!last ? <button className="btn primary sm" onClick={() => setI(i + 1)}>Next<ArrowRight size={14} /></button>
            : <button className="btn primary sm" onClick={() => finish(step.route)}>Build my first model<ArrowRight size={14} /></button>}
        </div>
      </div>
    </div>
  );
}
