import { ArrowRight, KeyRound, Lock } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { OrreryMark } from "../components/charts";
import { Field } from "../components/ui";

function OrbitArt() {
  return (
    <svg className="orbit-art" width="760" height="760" viewBox="0 0 760 760" aria-hidden>
      <defs>
        <radialGradient id="sun" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#fff1c9" /><stop offset="55%" stopColor="var(--brass-2)" /><stop offset="100%" stopColor="var(--brass)" stopOpacity="0.2" />
        </radialGradient>
      </defs>
      {[330, 255, 180, 110].map((r, i) => (
        <circle key={r} cx="380" cy="380" r={r} fill="none" stroke={i % 2 ? "var(--blue)" : "var(--brass)"} strokeOpacity={0.22 + i * 0.06}
          strokeDasharray={i === 0 ? "2 7" : ""} />
      ))}
      <g className="spin-slow"><circle cx="710" cy="380" r="9" fill="var(--blue)" /><circle cx="50" cy="380" r="4" fill="var(--text)" opacity=".6" /></g>
      <g className="spin-mid"><circle cx="380" cy="125" r="13" fill="var(--violet)" opacity=".9" /></g>
      <g className="spin-fast"><circle cx="560" cy="380" r="7" fill="var(--green)" /><circle cx="200" cy="380" r="5" fill="var(--amber)" /></g>
      <g className="spin-fast" style={{ animationDuration: "9s" }}><circle cx="380" cy="270" r="5" fill="var(--text)" /></g>
      <circle cx="380" cy="380" r="48" fill="url(#sun)" />
    </svg>
  );
}

export default function Login({ onLogin }: { onLogin: (u: any) => void }) {
  const [username, setU] = useState("");
  const [password, setP] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [sso, setSso] = useState<{ providers: any[]; local_login: string } | null>(null);
  const [showLocal, setShowLocal] = useState(false);
  useEffect(() => {
    fetch("/api/v1/auth/sso/providers", { credentials: "same-origin" }).then((r) => r.json()).then(setSso).catch(() => setSso({ providers: [], local_login: "enabled" }));
    const q = new URLSearchParams(window.location.search);
    if (q.get("sso_error")) { setErr(q.get("sso_error")!); window.history.replaceState({}, "", "/"); }
  }, []);
  const providers = sso?.providers || [];
  const mode = sso?.local_login || "enabled";
  const passwordVisible = mode === "enabled" || (mode === "admins_only" && showLocal);
  const next = encodeURIComponent(window.location.pathname === "/login" ? "/" : window.location.pathname + window.location.search);
  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      const r = await api.post("auth/login", { username, password });
      onLogin(r.user);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="login">
      <div className="login-art">
        <div className="row"><OrreryMark size={36} /><b style={{ fontFamily: "var(--font-display)", letterSpacing: ".14em" }}>ORRERY</b></div>
        <OrbitArt />
        <div style={{ position: "relative" }}>
          <h1>Every model,<br /><em>in perfect orbit.</em></h1>
          <p>Data, training, registry, deployment, monitoring and shadow testing on one control plane, with execution on
            your laptop, your servers, or your Kubernetes clusters.</p>
        </div>
        <div className="row small muted" style={{ position: "relative" }}><Lock size={14} /> Argon2id credentials · tamper-evident audit trail · outbound-only agents</div>
      </div>
      <div className="login-form">
        <form className="card" onSubmit={submit}>
          <div className="card-pad stack" style={{ padding: 28 }}>
            <div><h2 style={{ fontSize: 22 }}>Sign in</h2><div className="muted small">to your Orrery control plane</div></div>
            {providers.map((p) => (
              <a key={p.name} className="btn primary" style={{ height: 42, justifyContent: "center" }} href={`${p.login_url}?redirect=${next}`}>
                <KeyRound /> Continue with {p.display_name}</a>))}
            {providers.length > 0 && passwordVisible && <div className="divider-text"><span>or with a password</span></div>}
            {!passwordVisible && mode === "admins_only" && <button type="button" className="btn ghost sm" onClick={() => setShowLocal(true)}>Administrator sign-in</button>}
            {!passwordVisible && mode === "disabled" && err && <div className="small" style={{ color: "var(--red)" }}>{err}</div>}
            {passwordVisible && <>
            <Field label="Username"><input className="input" value={username} onChange={(e) => setU(e.target.value)} autoComplete="username" autoFocus /></Field>
            <Field label="Password"><input className="input" type="password" value={password} onChange={(e) => setP(e.target.value)} autoComplete="current-password" /></Field>
            {err && <div className="small" style={{ color: "var(--red)" }}>{err}</div>}
            <button className={`btn ${providers.length ? "" : "primary"}`} style={{ height: 40, justifyContent: "center" }} disabled={busy}>{busy ? "Signing in…" : <>Enter the observatory <ArrowRight /></>}</button>
            {providers.length === 0 && <div className="tiny muted">First run? The admin password is printed by <span className="chip">orrery up</span> and saved to <span className="chip">~/.orrery/admin-password.txt</span>.</div>}
            </>}
            {err && !passwordVisible && mode !== "disabled" && <div className="small" style={{ color: "var(--red)" }}>{err}</div>}
          </div>
        </form>
      </div>
    </div>
  );
}
