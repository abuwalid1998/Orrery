import { Check, Copy, Inbox, X } from "lucide-react";
import React, { ReactNode, useEffect, useState } from "react";

export function Card({ title, sub, actions, children, pad = true, className = "" }:
  { title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children?: ReactNode; pad?: boolean; className?: string }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <div className="card-head">
          <div><h2>{title}</h2>{sub && <div className="sub">{sub}</div>}</div>
          <div className="row">{actions}</div>
        </div>
      )}
      <div className={pad ? "card-pad" : ""}>{children}</div>
    </section>
  );
}

export function PageHead({ title, sub, crumbs, actions }: { title: ReactNode; sub?: ReactNode; crumbs?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        {crumbs && <div className="crumbs">{crumbs}</div>}
        <h1>{title}</h1>
        {sub && <p>{sub}</p>}
      </div>
      <div className="row wrap">{actions}</div>
    </div>
  );
}

const STATUS: Record<string, string> = {
  running: "green", succeeded: "green", active: "green", passed: "green", PASS: "green", healthy: "green", connected: "green",
  ready: "green", delivered: "green", resolved: "green", validated: "blue", production: "brass", staging: "violet",
  candidate: "", queued: "", pending: "", deploying: "blue", PASS_WITH_WARNINGS: "amber", degraded: "amber", warning: "amber",
  acknowledged: "blue", paused: "amber", superseded: "", archived: "", deprecated: "amber", failed: "red", FAIL: "red",
  error: "red", critical: "red", open: "red", disconnected: "red", unavailable: "red", cancelled: "", deleted: "", stopped: "",
  promoted: "brass", info: "blue", success: "green", failure: "red",
};

export function Badge({ children, tone, pulse }: { children: ReactNode; tone?: string; pulse?: boolean }) {
  const t = tone ?? STATUS[String(children)] ?? "";
  const live = pulse ?? ["running", "deploying", "connected"].includes(String(children));
  return <span className={`badge ${t} ${live ? "pulse" : ""}`}><span className="dot" />{String(children).replace(/_/g, " ").toLowerCase()}</span>;
}

export function Button({ children, kind = "", size = "", icon, ...rest }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { kind?: string; size?: string; icon?: ReactNode }) {
  return <button className={`btn ${kind} ${size}`} {...rest}>{icon}{children}</button>;
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return <div className="empty">{icon ?? <Inbox />}<h3>{title}</h3><div>{children}</div></div>;
}

export function Modal({ title, onClose, children, footer, wide }:
  { title: ReactNode; onClose: () => void; children: ReactNode; footer?: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`card modal ${wide ? "wide" : ""}`} role="dialog" aria-modal>
        <div className="card-head"><h2>{title}</h2><button className="btn ghost icon-btn" onClick={onClose} aria-label="Close"><X /></button></div>
        <div className="card-pad stack">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>
  );
}

export function CodeBlock({ code, className = "" }: { code: string; className?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className={`code ${className}`}>
      <button className="btn sm ghost copy" onClick={() => { navigator.clipboard?.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
        {copied ? <Check /> : <Copy />}{copied ? "copied" : "copy"}
      </button>
      {code}
    </div>
  );
}

export function Tabs({ tabs, active, onChange }: { tabs: string[]; active: string; onChange: (t: string) => void }) {
  return <div className="tabs">{tabs.map((t) => <button key={t} className={`tab ${t === active ? "active" : ""}`} onClick={() => onChange(t)}>{t}</button>)}</div>;
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <label className="field"><span>{label} {hint && <span className="hint">— {hint}</span>}</span>{children}</label>;
}

export function KV({ items }: { items: [ReactNode, ReactNode][] }) {
  return <dl className="kv">{items.map(([k, v], i) => <React.Fragment key={i}><dt>{k}</dt><dd>{v}</dd></React.Fragment>)}</dl>;
}

export function Kpi({ label, value, delta, icon, spark }: { label: string; value: ReactNode; delta?: ReactNode; icon?: ReactNode; spark?: ReactNode }) {
  return (
    <div className="card kpi">
      <div className="label">{icon}{label}</div>
      <div className="value">{value}</div>
      {delta && <div className="delta">{delta}</div>}
      {spark && <div className="spark">{spark}</div>}
    </div>
  );
}

export function Meter({ value }: { value: number }) {
  return <div className="meter"><div style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div>;
}

export function ErrorNote({ err }: { err: any }) {
  if (!err) return null;
  return <div className="card card-pad" style={{ borderColor: "var(--red)" }}><b style={{ color: "var(--red)" }}>{err.code || "error"}</b> — {err.message}</div>;
}
