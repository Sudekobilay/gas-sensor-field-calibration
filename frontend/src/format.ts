/** Shared formatting helpers, model colours and labels for the dashboard. */
import type { Row } from './api';

/** Stable colour per model so every chart uses the same legend. */
export const MODEL_COLORS: Record<string, string> = {
  LinearRegression: '#4f6fb8',
  RBFRegressor: '#d16e65',
  RBF: '#d16e65',
  MLP: '#d99447',
  'MLP-LM': '#8b72bf',
  LSTM: '#91ad44',
  GRU: '#168c78',
  'MLP 5-tanh RPROP': '#168c78',
};
export const ACTUAL_COLOR = '#14201f';
const FALLBACK = ['#168c78', '#91ad44', '#7795d1', '#d99447', '#8b72bf', '#d16e65'];

export function colorFor(model: string, index = 0): string {
  return MODEL_COLORS[model] ?? FALLBACK[index % FALLBACK.length]!;
}

/** Short labels for chart axes. */
export function shortModel(model: string): string {
  return model === 'LinearRegression' ? 'LR' : model === 'RBFRegressor' ? 'RBF' : model;
}

/** Neural-network models (everything except the linear baseline). */
export function isNeuralNetwork(model: string): boolean {
  return model !== 'LinearRegression';
}

/** Read a finite number from a row, or null. */
export function num(row: Row | undefined, key: string): number | null {
  const value = row?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** Turkish number formatting; dashes for missing values. */
export function fmt(value: unknown, digits = 3): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toLocaleString('tr-TR', { maximumFractionDigits: digits })
    : '—';
}

/** Metric catalogue used by selectors, tables and tooltips. */
export const METRICS = {
  mae: { label: 'MAE', unit: 'µg/m³', better: 'düşük', digits: 3 },
  rmse: { label: 'RMSE', unit: 'µg/m³', better: 'düşük', digits: 3 },
  r2: { label: 'R²', unit: '', better: 'yüksek', digits: 4 },
  bias: { label: 'Bias', unit: 'µg/m³', better: 'sıfıra yakın', digits: 3 },
  spearman: { label: 'Spearman', unit: '', better: 'yüksek', digits: 4 },
  mape: { label: 'MAPE', unit: '%', better: 'düşük', digits: 2 },
  training_time: { label: 'Eğitim süresi', unit: 'sn', better: 'düşük', digits: 2 },
} as const;
export type MetricKey = keyof typeof METRICS;

/** Format an ISO timestamp as "05 Oca 2005". */
export function shortDate(value: unknown): string {
  if (typeof value !== 'string') return '';
  const date = new Date(value.replace(' ', 'T'));
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleDateString('tr-TR', { day: '2-digit', month: 'short', year: 'numeric' });
}
