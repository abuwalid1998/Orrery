import { useMemo, useState } from "react";

/** Dependency-free SVG charts tuned for dashboards (works offline / air-gapped). */
type Series = { name: string; color: string; values: (number | null | undefined)[]; area?: boolean; dashed?: boolean };

export function LineChart({ series, labels, height = 200, yFormat = (v: number) => v.toFixed(0), yMin }:
  { series: Series[]; labels?: string[]; height?: number; yFormat?: (v: number) => string; yMin?: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640, H = height, P = { l: 44, r: 10, t: 10, b: 22 };
  const n = Math.max(...series.map((s) => s.values.length), 2);
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null && v !== undefined && !Number.isNaN(v)));
  const max = all.length ? Math.max(...all) : 1;
  const min = yMin ?? (all.length ? Math.min(0, ...all) : 0);
  const span = max - min || 1;
  const x = (i: number) => P.l + (i / (n - 1)) * (W - P.l - P.r);
  const y = (v: number) => P.t + (1 - (v - min) / span) * (H - P.t - P.b);
  const ticks = [0, 0.5, 1].map((f) => min + f * span);
  const paths = useMemo(() => series.map((s) => {
    let d = "", started = false, area = "";
    s.values.forEach((v, i) => {
      if (v === null || v === undefined || Number.isNaN(v)) { started = false; return; }
      d += `${started ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)} `;
      started = true;
    });
    if (s.area) {
      const pts = s.values.map((v, i) => [i, v]).filter(([, v]) => v !== null && v !== undefined) as [number, number][];
      if (pts.length) area = `M${x(pts[0][0])},${y(min)} ` + pts.map(([i, v]) => `L${x(i)},${y(v)}`).join(" ") + ` L${x(pts[pts.length - 1][0])},${y(min)} Z`;
    }
    return { d, area };
  }), [series, n, min, span]);

  return (
    <div style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} preserveAspectRatio="none"
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const px = ((e.clientX - r.left) / r.width) * W;
          setHover(Math.max(0, Math.min(n - 1, Math.round(((px - P.l) / (W - P.l - P.r)) * (n - 1)))));
        }}>
        <defs>
          {series.map((s, i) => (
            <linearGradient key={i} id={`g-${s.name.replace(/\W/g, "")}`} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor={s.color} stopOpacity="0.28" />
              <stop offset="100%" stopColor={s.color} stopOpacity="0" />
            </linearGradient>
          ))}
        </defs>
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} stroke="var(--border)" strokeDasharray={i === 0 ? "" : "3 4"} />
            <text x={P.l - 8} y={y(t) + 4} textAnchor="end" fontSize="10" fill="var(--muted)" fontFamily="var(--font-mono)">{yFormat(t)}</text>
          </g>
        ))}
        {series.map((s, i) => (
          <g key={s.name}>
            {s.area && <path d={paths[i].area} fill={`url(#g-${s.name.replace(/\W/g, "")})`} />}
            <path d={paths[i].d} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round"
              strokeDasharray={s.dashed ? "5 4" : ""} vectorEffect="non-scaling-stroke" />
            {s.values.map((v, j) => {
              const ok = (k: number) => s.values[k] !== null && s.values[k] !== undefined && !Number.isNaN(s.values[k] as number);
              return ok(j) && !ok(j - 1) && !ok(j + 1) ? <circle key={j} cx={x(j)} cy={y(v as number)} r="3" fill={s.color} /> : null;
            })}
          </g>
        ))}
        {labels && [0, Math.floor((n - 1) / 2), n - 1].map((i) => (
          <text key={i} x={x(i)} y={H - 6} textAnchor={i === 0 ? "start" : i === n - 1 ? "end" : "middle"} fontSize="10" fill="var(--muted)">{labels[i]}</text>
        ))}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={P.t} y2={H - P.b} stroke="var(--border-strong)" />}
        {hover !== null && series.map((s) => {
          const v = s.values[hover];
          return v === null || v === undefined ? null : <circle key={s.name} cx={x(hover)} cy={y(v)} r="3.5" fill={s.color} stroke="var(--surface)" strokeWidth="2" />;
        })}
      </svg>
      {hover !== null && (
        <div className="card" style={{ position: "absolute", top: 6, left: `${Math.min(70, (x(hover) / W) * 100)}%`, padding: "7px 10px", fontSize: 12, pointerEvents: "none", boxShadow: "var(--shadow)" }}>
          {labels && <div className="muted tiny">{labels[hover]}</div>}
          {series.map((s) => <div key={s.name} className="dotline"><span className="status-dot" style={{ background: s.color }} />{s.name}: <b>{s.values[hover] === null || s.values[hover] === undefined ? "—" : yFormat(s.values[hover] as number)}</b></div>)}
        </div>
      )}
    </div>
  );
}

export function Legend({ items }: { items: { name: string; color: string }[] }) {
  return <div className="chart-legend">{items.map((i) => <span key={i.name} style={{ ["--c" as any]: i.color }}>{i.name}</span>)}</div>;
}

export function Spark({ values, color = "var(--brass)", w = 110, h = 34 }: { values: (number | null)[]; color?: string; w?: number; h?: number }) {
  const v = values.map((x) => x ?? 0);
  const max = Math.max(...v, 1e-9), min = Math.min(...v, 0);
  const pts = v.map((p, i) => `${(i / Math.max(1, v.length - 1)) * w},${h - 2 - ((p - min) / (max - min || 1)) * (h - 4)}`).join(" ");
  return <svg width={w} height={h}><polyline points={pts} fill="none" stroke={color} strokeWidth="1.8" strokeLinejoin="round" opacity="0.9" /></svg>;
}

export function Bars({ data, color = "var(--blue)", height = 120, format = (v: number) => String(v) }:
  { data: { label: string; value: number }[]; color?: string; height?: number; format?: (v: number) => string }) {
  const max = Math.max(...data.map((d) => d.value), 1e-9);
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 4, height }}>
      {data.map((d, i) => (
        <div key={i} title={`${d.label}: ${format(d.value)}`} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 4, height: "100%", justifyContent: "flex-end" }}>
          <div style={{ width: "100%", height: `${(d.value / max) * 100}%`, minHeight: 2, background: color, borderRadius: "4px 4px 1px 1px", opacity: 0.85 }} />
          <div className="tiny muted trunc" style={{ maxWidth: "100%" }}>{d.label}</div>
        </div>
      ))}
    </div>
  );
}

export function Donut({ value, size = 64, color = "var(--green)", label }: { value: number; size?: number; color?: string; label?: string }) {
  const r = size / 2 - 6, c = 2 * Math.PI * r;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--surface-3)" strokeWidth="6" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
        strokeDasharray={`${c * Math.max(0, Math.min(1, value))} ${c}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      <text x="50%" y="54%" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--text)" fontFamily="var(--font-display)">{label ?? `${Math.round(value * 100)}%`}</text>
    </svg>
  );
}

export function OrreryMark({ size = 30, animated = false }: { size?: number; animated?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-label="Orrery">
      <g className={animated ? "spin-slow" : ""}>
        <ellipse cx="32" cy="32" rx="26" ry="10" fill="none" stroke="var(--brass)" strokeWidth="2.4" transform="rotate(-24 32 32)" />
        <circle cx="55" cy="22" r="3.6" fill="var(--blue)" />
      </g>
      <g className={animated ? "spin-mid" : ""}>
        <ellipse cx="32" cy="32" rx="16" ry="6" fill="none" stroke="var(--blue)" strokeWidth="2" opacity="0.8" transform="rotate(32 32 32)" />
        <circle cx="19" cy="41" r="2.6" fill="var(--text)" />
      </g>
      <circle cx="32" cy="32" r="6.5" fill="var(--brass-2)" />
    </svg>
  );
}
