/**
 * Chart components built on Recharts. Each component receives rows exactly as
 * the API returned them and only reshapes them for plotting.
 */
import {
  Bar,
  BarChart,
  Brush,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { Row } from '../api';
import { ACTUAL_COLOR, colorFor, fmt, num, shortDate, shortModel } from '../format';
import { Empty } from './ui';


type WhiskerProps = {
  x: number;
  y: number;
  width: number;
  height: number;
  value: number;
  payload: { model: string; std: number };
  index: number;
  best?: string;
};

/**
 * Bar with a ±1 std whisker. Pixel length of the whisker is derived from the
 * bar's own height/value ratio, so it shares the bar's axis scale.
 */
function BarWithWhisker({ x, y, width, height, value, payload, index, best }: WhiskerProps) {
  const fill = colorFor(payload.model, index);
  const top = Math.min(y, y + height);
  const h = Math.abs(height);
  const pxPerUnit = value !== 0 ? height / value : 0;
  const whisker = Math.abs(payload.std * pxPerUnit);
  const valueEdge = value >= 0 ? top : top + h;
  const cx = x + width / 2;
  return (
    <g>
      <rect x={x} y={top} width={width} height={h} rx={5} fill={fill} fillOpacity={best && payload.model !== best ? 0.72 : 1} />
      {whisker > 0.5 && (
        <g stroke="#2b3a33" strokeWidth={1.5}>
          <line x1={cx} x2={cx} y1={valueEdge - whisker} y2={valueEdge + whisker} />
          <line x1={cx - 6} x2={cx + 6} y1={valueEdge - whisker} y2={valueEdge - whisker} />
          <line x1={cx - 6} x2={cx + 6} y1={valueEdge + whisker} y2={valueEdge + whisker} />
        </g>
      )}
    </g>
  );
}

/** Round an axis bound outward to 1, 2 or 5 × 10^k steps for readable ticks. */
function niceBound(value: number): number {
  if (value === 0) return 0;
  const step = 10 ** Math.floor(Math.log10(Math.abs(value))) / 2;
  return (value > 0 ? Math.ceil(value / step) : Math.floor(value / step)) * step;
}

const GRID = '#e6ece7';
const AXIS = { fontSize: 11, fill: '#6f7d76' };

/**
 * One bar per model for a `<metric>_mean` column, with ±1 std error bars when
 * a `<metric>_std` column exists (spread across seeds).
 */
export function ModelBars({
  rows,
  metric,
  unit,
  height = 300,
  best,
}: {
  rows: Row[];
  metric: string;
  unit: string;
  height?: number;
  best?: string;
}) {
  const data = rows
    .filter((r) => num(r, `${metric}_mean`) !== null)
    .map((r) => ({
      model: String(r.model),
      name: shortModel(String(r.model)),
      value: num(r, `${metric}_mean`)!,
      std: num(r, `${metric}_std`) ?? 0,
    }));
  if (!data.length) return <Empty />;
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 12, right: 8, left: 4, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="name" tick={AXIS} tickLine={false} axisLine={false} />
          <YAxis
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            width={48}
            tickFormatter={(v) => fmt(v, 2)}
            domain={[
              niceBound(Math.min(0, ...data.map((d) => d.value - d.std)) * 1.08),
              niceBound(Math.max(0, ...data.map((d) => d.value + d.std)) * 1.08),
            ]}
          />
          <ReferenceLine y={0} stroke="#a9b6ae" />
          <Tooltip
            cursor={{ fill: '#f1f5f0' }}
            formatter={(v, _n, item) => [
              `${fmt(v, 3)} ${unit}  (std ${fmt((item?.payload as { std: number })?.std, 3)})`,
              'Ortalama',
            ]}
          />
          <Bar dataKey="value" maxBarSize={64} shape={(props: unknown) => <BarWithWhisker {...(props as WhiskerProps)} best={best} />} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Multi-series line chart: `x` on the axis, one line per `group` value. */
export function GroupLines({
  rows,
  x,
  y,
  group,
  unit,
  log = false,
  xLabel = (v: string) => v,
  height = 290,
}: {
  rows: Row[];
  x: string;
  y: string;
  group: string;
  unit: string;
  log?: boolean;
  xLabel?: (value: string) => string;
  height?: number;
}) {
  if (!rows.length) return <Empty />;
  const xs = [...new Set(rows.map((r) => String(r[x])))].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true }),
  );
  const groups = [...new Set(rows.map((r) => String(r[group])))];
  const data = xs.map((value) => {
    const point: Record<string, string | number | null> = { x: xLabel(value) };
    groups.forEach((g) => {
      const v = num(rows.find((r) => String(r[x]) === value && String(r[group]) === g), y);
      point[g] = log && v !== null && v <= 0 ? null : v;
    });
    return point;
  });
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="x" tick={AXIS} tickLine={false} axisLine={false} />
          <YAxis
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            width={64}
            scale={log ? 'log' : 'auto'}
            domain={log ? ['auto', 'auto'] : [0, 'auto']}
            allowDataOverflow={log}
            tickFormatter={(v) => fmt(v, log ? 4 : 2)}
          />
          <Tooltip formatter={(v, name) => [`${fmt(v, 3)} ${unit}`, shortModel(String(name))]} />
          <Legend iconType="circle" wrapperStyle={{ fontSize: 11 }} formatter={(v) => shortModel(String(v))} />
          {groups.map((g, i) => (
            <Line
              key={g}
              dataKey={g}
              name={g}
              type="monotone"
              stroke={colorFor(g, i)}
              strokeWidth={2.4}
              dot={{ r: 3 }}
              connectNulls={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/**
 * Hourly test-period time series of measured benzene and selected model
 * predictions. The brush underneath selects a time window.
 */
export function PredictionSeries({ rows, models, unit }: { rows: Row[]; models: string[]; unit: string }) {
  if (!rows.length) return <Empty />;
  return (
    <div className="chart" style={{ height: 380 }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 12, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="timestamp" tick={AXIS} tickFormatter={shortDate} minTickGap={60} tickLine={false} />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={44} />
          <ReferenceLine y={0} stroke="#c65b50" strokeDasharray="4 4" />
          <Tooltip
            labelFormatter={(v) => String(v)}
            formatter={(v, name) => [`${fmt(v, 2)} ${unit}`, name === 'actual' ? 'Ölçülen (referans)' : shortModel(String(name))]}
          />
          <Legend
            iconType="plainline"
            wrapperStyle={{ fontSize: 11 }}
            formatter={(v) => (v === 'actual' ? 'Ölçülen (referans)' : shortModel(String(v)))}
          />
          <Line dataKey="actual" stroke={ACTUAL_COLOR} strokeWidth={1.6} dot={false} isAnimationActive={false} />
          {models.map((m, i) => (
            <Line
              key={m}
              dataKey={m}
              stroke={colorFor(m, i)}
              strokeWidth={1.4}
              strokeOpacity={0.9}
              dot={false}
              isAnimationActive={false}
            />
          ))}
          <Brush
            dataKey="timestamp"
            height={26}
            travellerWidth={8}
            stroke="#168c78"
            tickFormatter={shortDate}
            startIndex={0}
            endIndex={Math.min(rows.length - 1, 24 * 14)}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Measured vs predicted scatter with the y = x line of a perfect calibration. */
export function ParityScatter({ rows, model, unit }: { rows: Row[]; model: string; unit: string }) {
  const data = rows
    .map((r) => ({ actual: num(r, 'actual'), predicted: num(r, model) }))
    .filter((p): p is { actual: number; predicted: number } => p.actual !== null && p.predicted !== null);
  if (!data.length) return <Empty />;
  const values = data.flatMap((p) => [p.actual, p.predicted]);
  const lo = Math.floor(Math.min(0, ...values));
  const hi = Math.ceil(Math.max(...values));
  return (
    <div className="chart" style={{ height: 340 }}>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 12, right: 16, left: 4, bottom: 18 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            type="number"
            dataKey="actual"
            name="Ölçülen"
            domain={[lo, hi]}
            tick={AXIS}
            label={{ value: `Ölçülen (${unit})`, position: 'insideBottom', offset: -10, fontSize: 11 }}
          />
          <YAxis type="number" dataKey="predicted" name="Tahmin" domain={[lo, hi]} tick={AXIS} width={48} />
          <ReferenceLine
            segment={[
              { x: lo, y: lo },
              { x: hi, y: hi },
            ]}
            stroke="#14201f"
            strokeDasharray="5 4"
            ifOverflow="extendDomain"
          />
          <Tooltip formatter={(v) => `${fmt(v, 2)} ${unit}`} />
          <Scatter data={data} fill={colorFor(model)} fillOpacity={0.35} isAnimationActive={false} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Grouped bars: one group per `category`, one bar per `series` value. */
export function GroupedBars({
  rows,
  category,
  series,
  value,
  unit,
  log = false,
  reference,
  height = 320,
}: {
  rows: Row[];
  category: (row: Row) => string;
  series: string;
  value: string;
  unit: string;
  log?: boolean;
  reference?: { value: number; label: string };
  height?: number;
}) {
  if (!rows.length) return <Empty />;
  const categories = [...new Set(rows.map(category))];
  const names = [...new Set(rows.map((r) => String(r[series])))];
  const data = categories.map((c) => {
    const point: Record<string, string | number | null> = { category: c };
    names.forEach((n) => {
      point[n] = num(rows.find((r) => category(r) === c && String(r[series]) === n), value);
    });
    return point;
  });
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 18, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="category" tick={AXIS} tickLine={false} interval={0} />
          <YAxis
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            width={64}
            scale={log ? 'log' : 'auto'}
            domain={log ? [0.01, 'auto'] : [0, 'auto']}
            allowDataOverflow={log}
            tickFormatter={(v) => fmt(v, 3)}
          />
          <Tooltip formatter={(v, name) => [`${fmt(v, 4)} ${unit}`, shortModel(String(name))]} />
          <Legend iconType="circle" wrapperStyle={{ fontSize: 11 }} formatter={(v) => shortModel(String(v))} />
          {reference && (
            <ReferenceLine
              y={reference.value}
              stroke="#c65b50"
              strokeDasharray="6 4"
              label={{ value: reference.label, position: 'insideTopRight', fill: '#c65b50', fontSize: 11 }}
            />
          )}
          {names.map((n, i) => (
            <Bar key={n} dataKey={n} fill={colorFor(n, i)} radius={[5, 5, 0, 0]} maxBarSize={46} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Colour-coded month × model table; darker cells mean larger values. */
export function Heatmap({
  rows,
  rowKey,
  colKey,
  value,
  unit,
  diverging = false,
}: {
  rows: Row[];
  rowKey: string;
  colKey: string;
  value: string;
  unit: string;
  diverging?: boolean;
}) {
  if (!rows.length) return <Empty />;
  const rowNames = [...new Set(rows.map((r) => String(r[rowKey])))];
  const cols = [...new Set(rows.map((r) => String(r[colKey])))].sort();
  const values = rows.map((r) => num(r, value)).filter((v): v is number => v !== null);
  const maxAbs = Math.max(...values.map(Math.abs));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const shade = (v: number) => {
    if (diverging) {
      const t = Math.min(1, Math.abs(v) / maxAbs);
      return v >= 0 ? `rgba(217,148,71,${0.12 + 0.75 * t})` : `rgba(79,111,184,${0.12 + 0.75 * t})`;
    }
    const t = max === min ? 0 : (v - min) / (max - min);
    return `rgba(22,140,120,${0.1 + 0.8 * t})`;
  };
  return (
    <div className="tablewrap">
      <table className="heatmap">
        <thead>
          <tr>
            <th>Model</th>
            {cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rowNames.map((name) => (
            <tr key={name}>
              <td>
                <b>{shortModel(name)}</b>
              </td>
              {cols.map((c) => {
                const v = num(rows.find((r) => String(r[rowKey]) === name && String(r[colKey]) === c), value);
                return (
                  <td key={c} style={{ background: v === null ? undefined : shade(v) }} title={`${fmt(v, 3)} ${unit}`}>
                    {fmt(v, 2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
