import {
  Activity, Bell, BookOpen, Bot, Boxes, ClipboardCheck, Library, CalendarClock, Compass, GraduationCap, HelpCircle, Cpu, Database, FlaskConical, FolderKanban, GitBranch, LayoutDashboard, LogOut, Moon, Rocket,
  ScrollText, Settings, ShieldCheck, Siren, Sun, Telescope, Workflow,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { NavLink, Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { api } from "./api";
import { OrreryMark } from "./components/charts";
import { Badge, Button } from "./components/ui";
import { AppCtx, fmt, useApp, useFetch } from "./hooks";
import Login from "./pages/Login";
import Overview from "./pages/Overview";
import Projects from "./pages/Projects";
import { DatasetDetail, Datasets } from "./pages/Data";
import { PipelineDetail, Pipelines } from "./pages/Pipelines";
import { Experiments, RunDetail, Training } from "./pages/Training";
import { ModelDetail, Models } from "./pages/Models";
import Environments from "./pages/Environments";
import { DeploymentDetail, Deployments } from "./pages/Deployments";
import Monitoring from "./pages/Monitoring";
import Testing from "./pages/Testing";
import Automation from "./pages/Automation";
import LLM from "./pages/LLM";
import { KnowledgeBaseDetail, KnowledgeBases } from "./pages/Knowledge";
import GettingStarted from "./pages/GettingStarted";
import Tour from "./components/Tour";
import Alerts from "./pages/Alerts";
import Audit from "./pages/Audit";
import SettingsPage from "./pages/Settings";
import { ApprovalDetail, Approvals } from "./pages/Approvals";

const NAV: { section: string; items: [string, string, any][] }[] = [
  { section: "Observe", items: [["/start", "Get started", GraduationCap], ["/", "Overview", LayoutDashboard], ["/projects", "Projects", FolderKanban]] },
  { section: "Build", items: [["/data", "Data & Datasets", Database], ["/pipelines", "Pipelines", Workflow],
    ["/training", "Training Jobs", Cpu], ["/experiments", "Experiments", FlaskConical], ["/models", "Model Registry", Boxes], ["/llm", "LLM Studio", Bot], ["/knowledge", "Knowledge Bases", Library]] },
  { section: "Operate", items: [["/environments", "Environments", GitBranch], ["/deployments", "Deployments", Rocket],
    ["/monitoring", "Monitoring", Activity], ["/testing", "Shadow & Testing", Telescope], ["/automation", "Automation", CalendarClock]] },
  { section: "Govern", items: [["/approvals", "Approvals", ClipboardCheck], ["/alerts", "Alerts & Notifications", Siren], ["/audit", "Audit Logs", ScrollText],
    ["/settings", "Settings", Settings]] },
];

type Toast = { id: number; msg: string; kind: "ok" | "err" };

export default function App() {
  const [user, setUser] = useState<any>(undefined);
  const [projects, setProjects] = useState<any[]>([]);
  const [projectId, setProjectIdState] = useState<string>(() => localStorage.getItem("orrery.project") || "");
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [theme, setTheme] = useState<"dark" | "light">(() => (localStorage.getItem("orrery.theme") as any) || "dark");
  const [me, setMe] = useState<any>(null);
  useEffect(() => { if (user) api.get("auth/me").then(setMe).catch(() => setMe(null)); }, [user, projects]);
  useEffect(() => {
    const onApproval = (e: Event) => toast(String((e as CustomEvent).detail || "Sent for approval"));
    window.addEventListener("orrery:approval", onApproval);
    return () => window.removeEventListener("orrery:approval", onApproval);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("orrery.theme", theme);
  }, [theme]);

  const toast = useCallback((msg: string, kind: "ok" | "err" = "ok") => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, msg, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4200);
  }, []);

  const reloadProjects = useCallback(async () => {
    const ps = await api.get<any[]>("projects");
    setProjects(ps);
    if (ps.length && !ps.find((p) => p.id === localStorage.getItem("orrery.project"))) {
      setProjectIdState(ps[0].id);
      localStorage.setItem("orrery.project", ps[0].id);
    }
  }, []);

  useEffect(() => {
    api.get("auth/me").then((m) => { setUser(m.user); reloadProjects(); }).catch(() => setUser(null));
    const onUnauth = () => setUser(null);
    window.addEventListener("orrery:unauthenticated", onUnauth);
    return () => window.removeEventListener("orrery:unauthenticated", onUnauth);
  }, [reloadProjects]);

  const ctx = useMemo(() => ({
    user, me, projects, project: projects.find((p) => p.id === projectId) || null,
    can: (perm: "read" | "write" | "approve" | "manage", pid?: string) => {
      if (!me) return true;  // until loaded, let the API decide
      if (me.role === "admin") return true;
      const r = me.projects?.[pid || projectId];
      return !!r && r.permissions.includes(perm);
    },
    setProjectId: (id: string) => { setProjectIdState(id); localStorage.setItem("orrery.project", id); },
    reloadProjects, toast, theme, toggleTheme: () => setTheme((t) => (t === "dark" ? "light" : "dark")),
  }), [user, me, projects, projectId, reloadProjects, toast, theme]);

  if (user === undefined) return <div className="empty" style={{ marginTop: "20vh" }}><OrreryMark size={56} animated /></div>;

  return (
    <AppCtx.Provider value={ctx}>
      {user === null ? <Login onLogin={(u) => { setUser(u); reloadProjects(); }} /> : <Shell />}
      <div className="toast-wrap">{toasts.map((t) => <div key={t.id} className={`toast ${t.kind === "err" ? "err" : "ok"}`}>{t.msg}</div>)}</div>
    </AppCtx.Provider>
  );
}

function Shell() {
  const [tour, setTour] = useState(false);
  useEffect(() => {
    const open = () => setTour(true);
    window.addEventListener("orrery:tour", open);
    let seen = "1";
    try { seen = localStorage.getItem("orrery.tour.seen") || ""; } catch { /* storage unavailable */ }
    const t = seen ? undefined : setTimeout(open, 900);  // first visit: offer the tour automatically
    return () => { window.removeEventListener("orrery:tour", open); if (t) clearTimeout(t); };
  }, []);
  const closeTour = () => { setTour(false); try { localStorage.setItem("orrery.tour.seen", "1"); } catch { /* ignore */ } };
  return (
    <div className="shell">
      {tour && <Tour onClose={closeTour} />}
      <Sidebar />
      <div className="main">
        <TopBar />
        <main className="content">
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/start" element={<GettingStarted />} />
            <Route path="/projects" element={<Projects />} />
            <Route path="/data" element={<Datasets />} />
            <Route path="/data/:id" element={<DatasetDetail />} />
            <Route path="/pipelines" element={<Pipelines />} />
            <Route path="/pipelines/:id" element={<PipelineDetail />} />
            <Route path="/training" element={<Training />} />
            <Route path="/runs/:id" element={<RunDetail />} />
            <Route path="/experiments" element={<Experiments />} />
            <Route path="/models" element={<Models />} />
            <Route path="/models/:id" element={<ModelDetail />} />
            <Route path="/environments" element={<Environments />} />
            <Route path="/deployments" element={<Deployments />} />
            <Route path="/deployments/:id" element={<DeploymentDetail />} />
            <Route path="/monitoring" element={<Monitoring />} />
            <Route path="/testing" element={<Testing />} />
            <Route path="/automation" element={<Automation />} />
            <Route path="/llm" element={<LLM />} />
            <Route path="/knowledge" element={<KnowledgeBases />} />
            <Route path="/knowledge/:id" element={<KnowledgeBaseDetail />} />
            <Route path="/alerts" element={<Alerts />} />
            <Route path="/audit" element={<Audit />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/approvals" element={<Approvals />} />
            <Route path="/approvals/:id" element={<ApprovalDetail />} />
            <Route path="*" element={<Navigate to="/" />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

function Sidebar() {
  const [ov] = useFetch<any>("overview", 15000);
  const [pending] = useFetch<any[]>("approvals?status=pending", 15000);
  const toDecide = (pending || []).filter((a) => a.can_decide).length;
  return (
    <aside className="sidebar">
      <div className="brand">
        <OrreryMark size={34} animated />
        <div><div className="brand-name">ORRERY</div><div className="brand-tag">every model, in perfect orbit</div></div>
      </div>
      <nav className="nav">
        {NAV.map((s) => (
          <div key={s.section}>
            <div className="nav-section">{s.section}</div>
            {s.items.map(([to, label, Icon]) => (
              <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => (isActive ? "active" : "")} data-tour={`nav${to}`}>
                <Icon />{label}
                {to === "/alerts" && ov?.counts?.open_alerts > 0 && <span className="spacer" />}
                {to === "/alerts" && ov?.counts?.open_alerts > 0 && <Badge tone="red" pulse>{ov.counts.open_alerts}</Badge>}
                {to === "/approvals" && toDecide > 0 && <><span className="spacer" /><Badge tone="amber" pulse>{toDecide}</Badge></>}
              </NavLink>
            ))}
          </div>
        ))}
      </nav>
      <div className="sidebar-foot">
        <span className="dotline"><ShieldCheck size={14} color="var(--green)" />
          {ov ? `${ov.counts.agents_connected}/${ov.counts.agents_total} agents online` : "…"}</span>
        <span className="mono">v{ov?.version ?? ""}</span>
      </div>
    </aside>
  );
}

function TopBar() {
  const { projects, project, setProjectId, user, me, theme, toggleTheme, toast } = useApp();
  const nav = useNavigate();
  const [open, setOpen] = useState(false);
  const [notes, , reloadNotes] = useFetch<any[]>("notifications?limit=20", 10000);
  const unread = (notes || []).filter((n) => n.status !== "read").length;
  return (
    <header className="topbar">
      <select data-tour="project" style={{ width: 240 }} value={project?.id || ""} onChange={(e) => setProjectId(e.target.value)} aria-label="Project">
        {projects.length === 0 && <option value="">No projects yet</option>}
        {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
      </select>
      <span className="spacer" />
      <HelpMenu />
      <button className="btn ghost icon-btn" onClick={toggleTheme} aria-label="Toggle theme">{theme === "dark" ? <Sun /> : <Moon />}</button>
      <div style={{ position: "relative" }}>
        <button className="btn ghost icon-btn" onClick={() => setOpen(!open)} aria-label="Notifications" data-tour="notifications">
          <Bell />{unread > 0 && <span style={{ position: "absolute", top: 6, right: 6, width: 8, height: 8, borderRadius: 8, background: "var(--red)" }} />}
        </button>
        {open && (
          <div className="card" style={{ position: "absolute", right: 0, top: 42, width: 380, maxHeight: 460, overflow: "auto", zIndex: 20 }}>
            <div className="card-head"><h3>Notifications</h3>
              <Button size="sm" kind="ghost" onClick={async () => { await api.post("notifications/read-all"); reloadNotes(); }}>Mark all read</Button></div>
            {(notes || []).length === 0 && <div className="empty small">All quiet in orbit.</div>}
            {(notes || []).map((n) => (
              <div key={n.id} className="card-pad" style={{ borderBottom: "1px solid var(--border)", padding: "10px 16px", cursor: n.link ? "pointer" : "default", opacity: n.status === "read" ? 0.6 : 1 }}
                onClick={() => { if (n.link) { nav(n.link); setOpen(false); } }}>
                <div className="row"><Badge tone={n.severity === "critical" ? "red" : n.severity === "warning" ? "amber" : "blue"}>{n.severity}</Badge>
                  <span className="spacer" /><span className="tiny muted">{fmt.ago(n.created_at)}</span></div>
                <div style={{ fontWeight: 600, marginTop: 6 }}>{n.subject}</div>
                <div className="small muted" style={{ whiteSpace: "pre-wrap" }}>{n.body.slice(0, 220)}</div>
              </div>
            ))}
          </div>
        )}
      </div>
      <span className="chip" title={me?.user?.auth_provider ? `signed in with ${me.user.auth_provider}` : "password sign-in"}>{user?.username}</span>
      {me && <Badge tone={me.role === "admin" ? "brass" : "blue"} pulse={false}>{me.role === "admin" ? "admin" : (me.projects?.[project?.id]?.role || "no access")}</Badge>}
      <button className="btn ghost icon-btn" aria-label="Sign out"
        onClick={async () => { await api.post("auth/logout"); toast("Signed out"); window.location.href = "/"; }}><LogOut /></button>
    </header>
  );
}


function HelpMenu() {
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  return (
    <div style={{ position: "relative" }} data-tour="help">
      <button className="btn ghost sm" onClick={() => setOpen(!open)} aria-label="Help"><HelpCircle />Help</button>
      {open && (
        <div className="card help-menu" onMouseLeave={() => setOpen(false)}>
          <button onClick={() => { setOpen(false); nav("/start"); }}><GraduationCap />Getting started guide</button>
          <button onClick={() => { setOpen(false); window.dispatchEvent(new Event("orrery:tour")); }}><Compass />Take the system tour</button>
          <a href="/api/docs" target="_blank" rel="noreferrer"><BookOpen />API reference</a>
          <a href="https://github.com/abuwalid1998/Orrery/blob/main/docs/GETTING_STARTED.md" target="_blank" rel="noreferrer"><BookOpen />Documentation</a>
        </div>)}
    </div>
  );
}
