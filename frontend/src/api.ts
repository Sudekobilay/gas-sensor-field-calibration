/**
 * Read-only access to the FastAPI results service (Kaynak_Kodlar/results_api.py).
 *
 * Every number shown in the dashboard comes from these endpoints, which only
 * read stored experiment files. Nothing is trained or recomputed here.
 */
import { useCallback, useEffect, useState } from 'react';

/** One row of a CSV-backed table returned by the API. */
export type Row = Record<string, string | number | null>;

export type ExperimentSummary = {
  group: string;
  run_id: string;
  summary?: string;
  metrics?: Row[];
  monthly_performance?: Row[];
};

export type Predictions = {
  run_id: string;
  seed: number;
  models: string[];
  unit: string;
  rows: Row[];
};

export type PaperReference = {
  source: string;
  mae: number;
  mse: number;
  mre: number;
  std_re: number;
  scc: number;
  unit: string;
};

export type Supplementary = {
  run_id: string;
  paper_reference: PaperReference;
  e1?: Row[];
  d1?: Row[];
  summary?: string;
};

export type Frappe = { decision: Record<string, any>; compatibility: Row[]; report: string };

export type RunList = Record<'D2' | 'D3' | 'D4', string[]>;

const API = import.meta.env.VITE_API_URL ?? '';

const SERVICE_DOWN =
  'Sonuç servisine ulaşılamadı. Proje kök klasöründe şu komutu çalıştırıp yeniden deneyin: ' +
  'python -m uvicorn --factory Kaynak_Kodlar.results_api:create_app --port 8000';

async function get<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API}/api/${path}`);
  } catch {
    throw new Error(SERVICE_DOWN);
  }
  // The Vite proxy answers 502/503/504 when the FastAPI service is not running.
  if ([502, 503, 504].includes(response.status)) throw new Error(SERVICE_DOWN);
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(`Kayıtlı sonuç bulunamadı (${response.status})${body?.detail ? `: ${body.detail}` : ''}`);
  }
  return response.json() as Promise<T>;
}

export type Resource<T> = { data: T | null; error: string; loading: boolean; reload: () => void };

/**
 * Fetch one endpoint and expose loading/error state.
 * Passing `null` as the path skips the request (used while a choice is pending).
 */
export function useResource<T>(path: string | null): Resource<T> {
  const [state, setState] = useState<{ data: T | null; error: string; loading: boolean }>({
    data: null,
    error: '',
    loading: path !== null,
  });
  const load = useCallback(() => {
    if (path === null) return () => undefined;
    let active = true;
    setState((s) => ({ ...s, loading: true, error: '' }));
    get<T>(path)
      .then((data) => active && setState({ data, error: '', loading: false }))
      .catch((e) =>
        active &&
        setState({ data: null, error: e instanceof Error ? e.message : 'İstek başarısız', loading: false }),
      );
    return () => {
      active = false;
    };
  }, [path]);
  const [tick, setTick] = useState(0);
  useEffect(() => load(), [load, tick]);
  return { ...state, reload: () => setTick((t) => t + 1) };
}

/** Build an experiment path, adding the selected run when there is one. */
export function runPath(base: string, runId?: string, extra = ''): string {
  const params = new URLSearchParams();
  if (runId) params.set('run_id', runId);
  if (extra) new URLSearchParams(extra).forEach((v, k) => params.set(k, v));
  const query = params.toString();
  return query ? `${base}?${query}` : base;
}
