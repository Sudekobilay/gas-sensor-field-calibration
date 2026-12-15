/** Small presentational building blocks shared by all pages. */
import type { ReactNode } from 'react';
import { AlertTriangle } from 'lucide-react';
import type { Row } from '../api';
import { fmt } from '../format';

/** Page introduction: eyebrow label, title and one-line explanation. */
export function Intro({ eyebrow, title, text }: { eyebrow: string; title: string; text: ReactNode }) {
  return (
    <div className="intro">
      <span className="eyebrow">{eyebrow}</span>
      <h3>{title}</h3>
      <p>{text}</p>
    </div>
  );
}

/** White card with a title, optional subtitle and optional header actions. */
export function Panel({
  title,
  sub,
  actions,
  children,
  className = '',
}: {
  title: string;
  sub?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <header className="panelhead">
        <div>
          <h3>{title}</h3>
          {sub && <p>{sub}</p>}
        </div>
        {actions && <div className="panelactions">{actions}</div>}
      </header>
      {children}
    </section>
  );
}

/** KPI tile: label, large value and a hint line; `tone` colours the accent bar. */
export function Kpi({
  label,
  value,
  hint,
  tone = 'green',
}: {
  label: string;
  value: ReactNode;
  hint: ReactNode;
  tone?: 'green' | 'amber' | 'blue' | 'red';
}) {
  return (
    <article className={`metric tone-${tone}`}>
      <small>{label}</small>
      <strong>{value}</strong>
      <span>{hint}</span>
    </article>
  );
}

/** Highlighted finding with a number, used on the overview page. */
export function Finding({ index, title, children }: { index: number; title: string; children: ReactNode }) {
  return (
    <article className="finding">
      <span className="findingindex">{String(index).padStart(2, '0')}</span>
      <div>
        <b>{title}</b>
        <p>{children}</p>
      </div>
    </article>
  );
}

/** Segmented control (pill buttons) for switching a single option. */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          className={option.value === value ? 'active' : ''}
          onClick={() => onChange(option.value)}
          aria-pressed={option.value === value}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** Toggle chips for choosing several models at once. */
export function ModelChips({
  models,
  selected,
  onToggle,
  colorOf,
}: {
  models: string[];
  selected: string[];
  onToggle: (model: string) => void;
  colorOf: (model: string) => string;
}) {
  return (
    <div className="chips">
      {models.map((model) => {
        const on = selected.includes(model);
        return (
          <button key={model} className={on ? 'chip on' : 'chip'} onClick={() => onToggle(model)} aria-pressed={on}>
            <i style={{ background: on ? colorOf(model) : 'transparent', borderColor: colorOf(model) }} />
            {model}
          </button>
        );
      })}
    </div>
  );
}

/** Run selector; `value` is always the run whose data is on screen. */
export function RunSelect({
  value,
  options,
  onChange,
}: {
  value: string;
  options: string[];
  onChange: (value: string) => void;
}) {
  if (!options.length) return null;
  return (
    <label className="runselect">
      Deney koşusu
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options
          .slice()
          .reverse()
          .map((run, i) => (
            <option key={run} value={run}>
              {run}
              {i === 0 ? ' (en güncel)' : ''}
            </option>
          ))}
      </select>
    </label>
  );
}

/** Loading or error placeholder with an optional retry button. */
export function State({ error, retry }: { error?: string; retry?: () => void }) {
  if (!error)
    return (
      <div className="state">
        <span className="spinner" /> API verisi yükleniyor…
      </div>
    );
  return (
    <div className="state error">
      <AlertTriangle size={18} />
      <span>{error}</span>
      {retry && <button onClick={retry}>Yeniden dene</button>}
    </div>
  );
}

export function Empty({ text = 'Bu görünüm için kayıtlı veri bulunamadı.' }: { text?: string }) {
  return <div className="empty">{text}</div>;
}

/** Generic table; numbers are formatted, `highlight` marks the best row. */
export function DataTable({
  rows,
  columns,
  labels = {},
  highlight,
}: {
  rows: Row[];
  columns: string[];
  labels?: Record<string, string>;
  highlight?: (row: Row) => boolean;
}) {
  if (!rows.length) return <Empty />;
  return (
    <div className="tablewrap">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{labels[column] ?? column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={highlight?.(row) ? 'best' : ''}>
              {columns.map((column) => (
                <td key={column}>
                  {typeof row[column] === 'number'
                    ? fmt(row[column], column.startsWith('r2') || column.startsWith('spearman') ? 4 : 3)
                    : String(row[column] ?? '—')}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
