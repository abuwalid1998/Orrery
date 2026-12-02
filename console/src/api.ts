// Thin typed client for the Orrery management API (session cookie auth).
export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public details?: any) {
    super(message);
  }
}

async function request<T = any>(method: string, path: string, body?: any, isForm = false): Promise<T> {
  const init: RequestInit = { method, credentials: "same-origin", headers: {} };
  if (body !== undefined) {
    if (isForm) init.body = body;
    else {
      init.body = JSON.stringify(body);
      (init.headers as any)["Content-Type"] = "application/json";
    }
  }
  const res = await fetch(path.startsWith("/") ? path : `/api/v1/${path}`, init);
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    const e = (data && data.error) || { code: "http_error", message: String(data).slice(0, 200) };
    if (res.status === 401 && !path.includes("auth/login")) window.dispatchEvent(new Event("orrery:unauthenticated"));
    throw new ApiError(res.status, e.code, e.message, e.details);
  }
  if (data && typeof data === "object" && (data as any).approval_required) {
    // a sensitive action became an approval request (four-eyes policy)
    window.dispatchEvent(new CustomEvent("orrery:approval", { detail: (data as any).message }));
  }
  return data as T;
}

export const api = {
  get: <T = any>(p: string) => request<T>("GET", p),
  post: <T = any>(p: string, b?: any) => request<T>("POST", p, b ?? {}),
  put: <T = any>(p: string, b?: any) => request<T>("PUT", p, b ?? {}),
  patch: <T = any>(p: string, b?: any) => request<T>("PATCH", p, b ?? {}),
  del: <T = any>(p: string) => request<T>("DELETE", p),
  form: <T = any>(p: string, f: FormData) => request<T>("POST", p, f, true),
};

export const qs = (o: Record<string, any>) =>
  "?" + Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

// Token streaming from the OpenAI-compatible gateway (Server-Sent Events). Calls onDelta for each text piece and
// returns the final summary chunk ({usage, orrery: {...}}) plus any streamed tool calls.
export async function streamChat(body: any, onDelta: (text: string) => void, signal?: AbortSignal) {
  const res = await fetch("/llm/v1/chat/completions", {
    method: "POST", credentials: "same-origin", signal,
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, stream: true }),
  });
  if (!res.ok || !res.body) {
    let e: any = {};
    try { e = (await res.json()).error || {}; } catch { /* not JSON */ }
    throw new ApiError(res.status, e.code || "http_error", e.message || `HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "", final: any = null, finish: string | null = null;
  const toolCalls: any[] = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const line of block.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let ev: any;
        try { ev = JSON.parse(data); } catch { continue; }
        if (ev.error) throw new ApiError(502, ev.error.code || "stream_error", ev.error.message || "stream failed");
        for (const c of ev.choices || []) {
          if (c.delta?.content) onDelta(c.delta.content);
          for (const tc of c.delta?.tool_calls || []) {
            const t = (toolCalls[tc.index ?? 0] ||= { id: tc.id, function: { name: "", arguments: "" } });
            if (tc.function?.name) t.function.name = tc.function.name;
            if (tc.function?.arguments) t.function.arguments += tc.function.arguments;
          }
          if (c.finish_reason) finish = c.finish_reason;
        }
        if (ev.orrery) final = ev;
      }
    }
  }
  return { final, finish, toolCalls };
}
