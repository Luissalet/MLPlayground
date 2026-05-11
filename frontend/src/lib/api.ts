/**
 * API client for the Python sidecar. All HTTP calls are proxied through the
 * Tauri `api_call` command so the frontend never needs to know the ephemeral
 * port the sidecar bound to.
 */
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type HttpMethod = "GET" | "POST" | "PUT" | "DELETE" | "PATCH";

export interface ProxyRequest {
  method: HttpMethod;
  path: string;
  query?: string;
  body?: unknown;
}

export interface ProxyResponse<T = unknown> {
  status: number;
  body: T;
}

export interface SidecarStatus {
  ready: boolean;
  port: number | null;
}

export async function sidecarStatus(): Promise<SidecarStatus> {
  return await invoke<SidecarStatus>("sidecar_status");
}

export function onSidecarReady(cb: (port: number) => void) {
  return listen<number>("sidecar-ready", (evt) => cb(evt.payload));
}

export async function apiCall<T = any>(req: ProxyRequest): Promise<T> {
  const resp = await invoke<ProxyResponse<T>>("api_call", { req });
  if (resp.status >= 400) {
    const err = (resp.body as any)?.detail ?? JSON.stringify(resp.body);
    throw new Error(`HTTP ${resp.status}: ${err}`);
  }
  return resp.body;
}

// ─── Typed wrappers ────────────────────────────────────────────────────────

export interface DatasetSummary {
  id: string;
  name: string;
  rows: number;
  cols: number;
  columns: string[];
  is_processed: boolean;
  parse_report: Record<string, any>;
}

export type ColumnType = "numeric" | "categorical" | "boolean" | "datetime";

export interface ColumnStats {
  name: string;
  type: ColumnType;
  count: number;
  null_count: number;
  null_percentage: number;
  unique_values: number;
  mean?: number | null;
  median?: number | null;
  mode?: any;
  std?: number | null;
  variance?: number | null;
  min?: number | null;
  max?: number | null;
  range?: number | null;
  q1?: number | null;
  q3?: number | null;
  iqr?: number | null;
  skewness?: number | null;
  kurtosis?: number | null;
  outlier_count?: number | null;
  outlier_lower_bound?: number | null;
  outlier_upper_bound?: number | null;
}

export interface NullReport {
  column: string;
  null_count: number;
  null_percentage: number;
  mechanism: "MCAR" | "MAR" | "MNAR" | "NMAR" | "none";
  suggested_imputation: string[];
}

export interface NormalizationSuggestion {
  column: string;
  current_range: [number, number];
  current_mean: number;
  current_std: number;
  suggested_method: "min-max" | "z-score" | "none";
  reason: string;
  needs_encoding: boolean;
  encoding_type: "one-hot" | "label" | "ordinal" | null;
}

export interface QualityReport {
  overall_score: number;
  completeness: number;
  uniqueness: number;
  consistency: number;
  balancedness: number;
  dimensionality: Record<string, number>;
  issues: string[];
  recommendations: string[];
}

export interface DatasetProfile {
  stats: ColumnStats[];
  nulls: NullReport[];
  normalization: NormalizationSuggestion[];
  quality: QualityReport;
}

export const datasetApi = {
  list: () => apiCall<DatasetSummary[]>({ method: "GET", path: "/datasets" }),

  preview: (id: string, offset = 0, limit = 100) =>
    apiCall({
      method: "GET",
      path: `/datasets/${id}/preview`,
      query: `offset=${offset}&limit=${limit}`,
    }),

  profile: (id: string) =>
    apiCall<DatasetProfile>({ method: "GET", path: `/datasets/${id}/profile` }),

  frequency: (id: string, column: string, maxBins = 20) =>
    apiCall({
      method: "GET",
      path: `/datasets/${id}/frequency`,
      query: `column=${encodeURIComponent(column)}&max_bins=${maxBins}`,
    }),

  correlation: (id: string, columns: string[] | null = null, method: "pearson" | "spearman" = "pearson") =>
    apiCall({
      method: "POST",
      path: `/datasets/${id}/correlation`,
      body: { columns, method },
    }),

  delete: (id: string) =>
    apiCall({ method: "DELETE", path: `/datasets/${id}` }),
};

export const modelApi = {
  backends: () => apiCall({ method: "GET", path: "/models/backends" }),
  train: (body: any) => apiCall({ method: "POST", path: "/models/train", body }),
  list: () => apiCall({ method: "GET", path: "/models" }),
  detail: (id: string) => apiCall({ method: "GET", path: `/models/${id}` }),
  predict: (body: any) => apiCall({ method: "POST", path: "/models/predict", body }),
  delete: (id: string) => apiCall({ method: "DELETE", path: `/models/${id}` }),
  crossValidate: (body: any) =>
    apiCall({ method: "POST", path: "/models/cross-validate", body }),
};

export const pipelineApi = {
  run: (body: any) => apiCall({ method: "POST", path: "/pipeline/run", body }),
};

export const projectApi = {
  clear: () => apiCall({ method: "POST", path: "/projects/clear" }),
};

/**
 * Upload a file to /datasets/upload. This path cannot go through the JSON
 * proxy — Tauri's fs + fetch is used to POST multipart to the sidecar directly
 * (via the port announced by the Rust shell).
 */
export async function uploadDataset(
  port: number,
  file: File,
): Promise<DatasetSummary> {
  const form = new FormData();
  form.append("file", file, file.name);
  const resp = await fetch(`http://127.0.0.1:${port}/datasets/upload`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) {
    const err = await resp.text();
    throw new Error(`Upload failed: ${err}`);
  }
  return await resp.json();
}
