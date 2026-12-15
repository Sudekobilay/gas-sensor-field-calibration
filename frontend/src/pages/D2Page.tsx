/** D2: six models on the common chronological test set. */
import { useMemo, useState } from 'react';
import type { ExperimentSummary, Predictions } from '../api';
import { runPath, useResource } from '../api';
import { ModelBars, ParityScatter, PredictionSeries } from '../components/charts';
import { DataTable, Intro, ModelChips, Panel, RunSelect, Segmented, State } from '../components/ui';
import { METRICS, type MetricKey, colorFor, fmt, num } from '../format';

const METRIC_OPTIONS: MetricKey[] = ['mae', 'rmse', 'r2', 'bias', 'spearman', 'training_time'];
// Seeds used by the multi-seed run (see run_experiments.py / README).
const MULTI_SEEDS = ['42', '1', '2', '3', '4'];

export function D2Page({ runs }: { runs: string[] }) {
  const [runId, setRunId] = useState<string>();
  const [metric, setMetric] = useState<MetricKey>('mae');
  const [seed, setSeed] = useState('42');
  const [shown, setShown] = useState<string[]>(['LinearRegression', 'GRU']);
  const [parityModel, setParityModel] = useState('LinearRegression');

  const summary = useResource<ExperimentSummary>(runPath('experiments/D2', runId));
  const activeRun = summary.data?.run_id ?? runId ?? '';
  const predictions = useResource<Predictions>(
    activeRun ? runPath('experiments/D2/predictions', activeRun, `seed=${seed}`) : null,
  );

  const rows = summary.data?.metrics ?? [];
  const ranked = useMemo(
    () => [...rows].sort((a, b) => (num(a, 'mae_mean') ?? 1e9) - (num(b, 'mae_mean') ?? 1e9)),
    [rows],
  );
  const seedCount = Math.max(1, ...rows.map((r) => num(r, 'seed_count') ?? 1));
  const seeds = seedCount > 1 ? MULTI_SEEDS : ['42'];
  const info = METRICS[metric];
  const models = predictions.data?.models ?? [];

  const toggle = (m: string) => setShown((s) => (s.includes(m) ? s.filter((x) => x !== m) : [...s, m]));
  const changeRun = (value: string) => {
    setRunId(value);
    setSeed('42');
  };

  return (
    <>
      <Intro
        eyebrow="DENEY 02"
        title={`Ortak test kümesinde ${rows.length || ''} model`}
        text={
          <>
            Modeller aynı {fmt(predictions.data?.rows.length, 0)} saatlik test gözleminde (Ocak–Nisan 2005)
            değerlendirildi. Bu koşuda {seedCount} seed var
            {seedCount > 1 ? '; çubuklar ortalamayı, çizgiler seedler arası standart sapmayı gösterir.' : '; seedler arası değişkenlik bu koşuda ölçülmemiştir.'}
          </>
        }
      />
      <div className="toolbar">
        <RunSelect value={activeRun} options={runs} onChange={changeRun} />
      </div>
      {summary.loading ? (
        <State />
      ) : summary.error ? (
        <State error={summary.error} retry={summary.reload} />
      ) : (
        <>
          <Panel
            title={`Test ${info.label}`}
            sub={`${info.unit || 'birimsiz'} · ${info.better} değer daha iyi${metric === 'training_time' && seedCount > 1 ? ' · bu koşunun süreleri eşzamanlı işlerden etkilendi, D3’e bakın' : ''}`}
            actions={
              <Segmented
                label="Metrik"
                value={metric}
                onChange={setMetric}
                options={METRIC_OPTIONS.map((m) => ({ value: m, label: METRICS[m].label }))}
              />
            }
          >
            <ModelBars rows={rows} metric={metric} unit={info.unit} best={String(ranked[0]?.model)} />
          </Panel>

          <Panel title="Sıralama" sub="MAE'ye göre · en iyi satır vurgulu · std = seedler arası standart sapma">
            <DataTable
              rows={ranked}
              columns={['model', 'mae_mean', 'mae_std', 'rmse_mean', 'r2_mean', 'bias_mean', 'spearman_mean', 'mape_mean', 'seed_count']}
              labels={{
                model: 'Model',
                mae_mean: 'MAE',
                mae_std: 'MAE std',
                rmse_mean: 'RMSE',
                r2_mean: 'R²',
                bias_mean: 'Bias',
                spearman_mean: 'Spearman',
                mape_mean: 'MAPE %',
                seed_count: 'Seed',
              }}
              highlight={(r) => r.model === ranked[0]?.model}
            />
            <p className="note">
              MAE, RMSE ve Bias µg/m³ cinsindendir. Bias = ortalama(tahmin − ölçülen); pozitif değer fazla tahmin demektir.
              Test hedeflerinin bir kısmı 1 µg/m³'ün altında olduğu için MAPE şişer; ana metrik olarak kullanılmamalıdır.
            </p>
          </Panel>

          <Panel
            title="Zaman içinde ölçülen ve tahmin edilen benzen"
            sub="Saatlik test dönemi · alttaki kaydırıcıyla zaman aralığını seçin · kesikli kırmızı çizgi 0 µg/m³"
            actions={
              seeds.length > 1 && (
                <Segmented label="Seed" value={seed} onChange={setSeed} options={seeds.map((s) => ({ value: s, label: `seed ${s}` }))} />
              )
            }
          >
            <ModelChips models={models} selected={shown} onToggle={toggle} colorOf={colorFor} />
            {predictions.loading ? (
              <State />
            ) : predictions.error ? (
              <State error={predictions.error} retry={predictions.reload} />
            ) : (
              <PredictionSeries rows={predictions.data?.rows ?? []} models={shown.filter((m) => models.includes(m))} unit="µg/m³" />
            )}
          </Panel>

          <Panel
            title="Ölçülen – tahmin saçılımı"
            sub="Kesikli çizgi y = x (kusursuz kalibrasyon) · çizginin üstü fazla tahmin"
            actions={
              <Segmented label="Model" value={parityModel} onChange={setParityModel} options={models.map((m) => ({ value: m, label: m }))} />
            }
          >
            <ParityScatter rows={predictions.data?.rows ?? []} model={parityModel} unit="µg/m³" />
          </Panel>
        </>
      )}
    </>
  );
}
