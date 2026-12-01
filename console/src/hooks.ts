import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api } from "./api";

export type Ctx = {
  user: any;
  me: any;
  can: (perm: "read" | "write" | "approve" | "manage", projectId?: string) => boolean;
  projects: any[];
  project: any | null;
  setProjectId: (id: string) => void;
  reloadProjects: () => Promise<void>;
  toast: (msg: string, kind?: "ok" | "err") => void;
  theme: "dark" | "light";
  toggleTheme: () => void;
};
export const AppCtx = createContext<Ctx>(null as any);
export const useApp = () => useContext(AppCtx);

/** Fetch + optional polling. Returns [data, error, reload, loading]. */
export function useFetch<T = any>(path: string | null, intervalMs?: number): [T | undefined, any, () => void, boolean] {
  const [data, setData] = useState<T>();
  const [err, setErr] = useState<any>();
  const [loading, setLoading] = useState(false);
  const alive = useRef(true);
  const load = useCallback(() => {
    if (!path) return;
    setLoading(true);
    api.get<T>(path)
      .then((d) => { if (alive.current) { setData(d); setErr(undefined); } })
      .catch((e) => alive.current && setErr(e))
      .finally(() => alive.current && setLoading(false));
  }, [path]);
  useEffect(() => {
    alive.current = true;
    load();
    if (!intervalMs) return () => { alive.current = false; };
    const t = setInterval(load, intervalMs);
    return () => { alive.current = false; clearInterval(t); };
  }, [load, intervalMs]);
  return [data, err, load, loading];
}

export const fmt = {
  num: (v: any, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d })),
  pct: (v: any, d = 1) => (v === null || v === undefined ? "—" : `${(Number(v) * 100).toFixed(d)}%`),
  ms: (v: any) => (v === null || v === undefined ? "—" : `${Number(v) < 10 ? Number(v).toFixed(1) : Math.round(Number(v))} ms`),
  bytes: (v: number) => (v > 1e9 ? `${(v / 1e9).toFixed(1)} GB` : v > 1e6 ? `${(v / 1e6).toFixed(1)} MB` : v > 1e3 ? `${(v / 1e3).toFixed(1)} kB` : `${v} B`),
  ago: (iso?: string | null) => {
    if (!iso) return "—";
    const t = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z").getTime();
    const s = Math.max(0, (Date.now() - t) / 1000);
    if (s < 60) return `${Math.round(s)}s ago`;
    if (s < 3600) return `${Math.round(s / 60)}m ago`;
    if (s < 86400) return `${Math.round(s / 3600)}h ago`;
    return `${Math.round(s / 86400)}d ago`;
  },
  date: (iso?: string | null) => (iso ? new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z").toLocaleString() : "—"),
  short: (s?: string | null, n = 12) => (s ? (s.length > n ? s.slice(0, n) + "…" : s) : "—"),
  digest: (s?: string | null) => (s ? s.replace("sha256:", "").slice(0, 12) : "—"),
};
