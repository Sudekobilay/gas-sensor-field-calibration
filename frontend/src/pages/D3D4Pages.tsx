/** D3 (training-duration effect) and D4 (monthly test error) pages. */
import { useState } from 'react';
import type { ExperimentSummary } from '../api';
import { runPath, useResource } from '../api';
import { GroupLines, Heatmap } from '../components/charts';
import { DataTable, Intro, Panel, RunSelect, Segmented, State } from '../components/ui';

export function D3Page({ runs }: { runs: string[] }) {
  const [runId, setRunId] = useState<string>();
  const data = useResource<ExperimentSummary>(runPath('experiments/D3', runId));
  const rows = data.data?.metrics ?? [];
  const weeks = (v: string) => `${v} hafta`;
  return (
    <>
      <Intro
        eyebrow="DENEY 03"
        title="Eğitim süresinin etkisi"
        text="Validation, test ve embargo sabitken eğitim penceresi, eğitim döneminin son 1, 2, 4 ve 8 takvim haftası olarak değiştirildi (seed 42)."
      />
      <div className="toolbar">
        <RunSelect value={data.data?.run_id ?? runId ?? ''} options={runs} onChange={setRunId} />
      </div>
      {data.loading ? (
        <State />
      ) : data.error ? (
        <State error={data.error} retry={data.reload} />
      ) : (
        <>
          <div className="grid2">
            <Panel title="Test MAE" sub="µg/m³ · eğitim penceresine göre">
              <GroupLines rows={rows} x="calendar_weeks" y="mae_mean" group="model" unit="µg/m³" xLabel={weeks} />
            </Panel>
            <Panel title="Eğitim süresi" sub="saniye · logaritmik eksen · yalnız model fit süresi">
              <GroupLines rows={rows} x="calendar_weeks" y="training_time_mean" group="model" unit="sn" log xLabel={weeks} />
            </Panel>
          </div>
          <Panel title="Kayıtlı sonuçlar" sub={`${rows.length} kayıt`}>
            <DataTable
              rows={rows}
              columns={['model', 'calendar_weeks', 'train_target_count', 'mae_mean', 'rmse_mean', 'r2_mean', 'bias_mean', 'training_time_mean']}
              labels={{
                model: 'Model',
                calendar_weeks: 'Hafta',
                train_target_count: 'Eğitim hedefi',
                mae_mean: 'MAE',
                rmse_mean: 'RMSE',
                r2_mean: 'R²',
                bias_mean: 'Bias',
                training_time_mean: 'Süre (sn)',
              }}
            />
            <p className="note">
              Kısa ve test dönemine yakın pencerelerde LR'nin hatası düşük kalıyor; bu, mevsimsel kaymanın etkisiyle tutarlıdır.
              Makale 24 saat – 100 gün aralığını incelemiştir; süreler birebir aynı değildir.
            </p>
          </Panel>
        </>
      )}
    </>
  );
}

type MonthMetric = 'mae' | 'rmse' | 'bias' | 'r2';
const MONTH_LABELS: Record<MonthMetric, string> = { mae: 'MAE', rmse: 'RMSE', bias: 'Bias', r2: 'R²' };

export function D4Page({ runs }: { runs: string[] }) {
  const [runId, setRunId] = useState<string>();
  const [metric, setMetric] = useState<MonthMetric>('mae');
  const data = useResource<ExperimentSummary>(runPath('experiments/D4', runId));
  const rows = data.data?.monthly_performance ?? [];
  const unit = metric === 'r2' ? '' : 'µg/m³';
  return (
    <>
      <Intro
        eyebrow="DENEY 04"
        title="Aylık test performansı"
        text="D2 (seed 42) tahminlerinin aylara göre dökümü. Aylık değişim tek başına sensör yaşlanmasını kanıtlamaz; mevsim ve çevre koşulları da etkilidir."
      />
      <div className="toolbar">
        <RunSelect value={data.data?.run_id ?? runId ?? ''} options={runs} onChange={setRunId} />
        <Segmented
          label="Metrik"
          value={metric}
          onChange={setMetric}
          options={(Object.keys(MONTH_LABELS) as MonthMetric[]).map((m) => ({ value: m, label: MONTH_LABELS[m] }))}
        />
      </div>
      {data.loading ? (
        <State />
      ) : data.error ? (
        <State error={data.error} retry={data.reload} />
      ) : (
        <>
          <div className="grid2">
            <Panel
              title={`Isı haritası · ${MONTH_LABELS[metric]}`}
              sub={metric === 'bias' ? 'turuncu = fazla tahmin, mavi = eksik tahmin' : 'koyu renk = daha büyük değer'}
            >
              <Heatmap rows={rows} rowKey="model" colKey="month" value={metric} unit={unit} diverging={metric === 'bias'} />
            </Panel>
            <Panel title={`Aylık ${MONTH_LABELS[metric]}`} sub={unit || 'birimsiz'}>
              <GroupLines rows={rows} x="month" y={metric} group="model" unit={unit} />
            </Panel>
          </div>
          <Panel title="Kayıtlı sonuçlar" sub={`${rows.length} kayıt`}>
            <DataTable
              rows={rows}
              columns={['model', 'month', 'sample_count', 'mae', 'rmse', 'r2', 'bias']}
              labels={{ model: 'Model', month: 'Ay', sample_count: 'Örnek', mae: 'MAE', rmse: 'RMSE', r2: 'R²', bias: 'Bias' }}
            />
            <p className="note">Nisan 2005 yalnızca birkaç günlük veri içerir; bu ayın değerlerini düşük örnek sayısıyla birlikte yorumlayın.</p>
          </Panel>
        </>
      )}
    </>
  );
}
