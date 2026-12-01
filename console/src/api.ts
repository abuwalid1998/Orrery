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
