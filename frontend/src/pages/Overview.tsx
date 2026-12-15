/** Overview: key numbers and findings, all computed from stored results. */
import type { ExperimentSummary, Row, Supplementary } from '../api';
import { useResource } from '../api';
import { ModelBars } from '../components/charts';
import { Finding, Kpi, Panel, State } from '../components/ui';
import { fmt, isNeuralNetwork, num, shortModel } from '../format';

export function Overview({ go }: { go: (page: string) => void }) {
  const d2 = useResource<ExperimentSummary>('experiments/D2');
  const d4 = useResource<ExperimentSummary>('experiments/D4');
  const extra = useResource<Supplementary>('supplementary');
  if (d2.loading) return <State />;
  if (d2.error) return <State error={d2.error} retry={d2.reload} />;

  const rows = d2.data?.metrics ?? [];
  const ranked = [...rows].sort((a, b) => (num(a, 'mae_mean') ?? 1e9) - (num(b, 'mae_mean') ?? 1e9));
  const best = ranked[0];
  const bestNN = ranked.find((r) => isNeuralNetwork(String(r.model)));
  const lr = rows.find((r) => r.model === 'LinearRegression');
  const gap =
    bestNN && lr ? ((num(bestNN, 'mae_mean')! - num(lr, 'mae_mean')!) / num(lr, 'mae_mean')!) * 100 : null;
  const seeds = Math.max(0, ...rows.map((r) => num(r, 'seed_count') ?? 0));
  const nnBias = rows.filter((r) => isNeuralNetwork(String(r.model))).map((r) => num(r, 'bias_mean') ?? 0);

  // Test size = sample counts of one model summed over months (D4 table).
  const monthly = d4.data?.monthly_performance ?? [];
  const firstModel = monthly[0]?.model;
  const testCount = monthly.filter((r) => r.model === firstModel).reduce((s, r) => s + (num(r, 'sample_count') ?? 0), 0);

  // Paper-protocol control: closest condition to the paper (S2 + random CV).
  const d1 = extra.data?.d1 ?? [];
  const paperLike = d1.find(
    (r: Row) => String(r.inputs).startsWith('S2 dahil') && String(r.evaluation).startsWith('rastgele') && String(r.model).startsWith('MLP'),
  );
  const safe = d1.find(
    (r: Row) => String(r.inputs).startsWith('S2 hariç') && String(r.evaluation).startsWith('kronolojik') && String(r.model).startsWith('MLP'),
  );

  return (
    <>
      <section className="hero">
        <div>
          <span className="eyebrow">YZM517 · YAPAY SİNİR AĞLARI</span>
          <h1>
            Düşük maliyetli gaz sensörleri,
            <br />
            <em>referansa göre kalibre.</em>
          </h1>
          <p>
            UCI Air Quality cihazının sensör yanıtlarından referans analizörün ölçtüğü benzen (C6H6) derişimini
            tahmin ediyoruz. Kronolojik bölme, 48 saat embargo ve sızıntıya karşı güvenli girdiler.
          </p>
          <div className="herobuttons">
            <button onClick={() => go('d2')}>Model sonuçları →</button>
            <button className="ghost" onClick={() => go('paper')}>
              Makale karşılaştırması
            </button>
          </div>
        </div>
        <div className="herostat">
          <small>Referans makale MAE</small>
          <strong>{fmt(extra.data?.paper_reference.mae, 4)}</strong>
          <small>Bizim güvenli protokol MAE</small>
          <strong className="lime">{fmt(num(best, 'mae_mean'), 2)}</strong>
          <span>µg/m³ · aradaki farkın nedeni “Makale” sayfasında</span>
        </div>
      </section>

      <div className="metrics">
        <Kpi
          label="En düşük test MAE"
          value={`${fmt(num(best, 'mae_mean'), 2)}`}
          hint={`${shortModel(String(best?.model ?? '—'))} · µg/m³ · std ${fmt(num(best, 'mae_std'), 2)}`}
        />
        <Kpi
          label="En iyi yapay sinir ağı"
          value={fmt(num(bestNN, 'mae_mean'), 2)}
          hint={`${shortModel(String(bestNN?.model ?? '—'))} · LR'den %${fmt(gap, 0)} yüksek hata`}
          tone="amber"
        />
        <Kpi label="Ortak test gözlemi" value={testCount ? fmt(testCount, 0) : '—'} hint="Ocak–Nisan 2005 · saatlik" tone="blue" />
        <Kpi label="Seed sayısı" value={seeds || '—'} hint={d2.data?.run_id ?? ''} tone="red" />
      </div>

      <div className="split">
        <Panel title="Model karşılaştırması · test MAE" sub="Ortalama ± seedler arası standart sapma · düşük değer daha iyi">
          <ModelBars rows={rows} metric="mae" unit="µg/m³" best={String(best?.model)} />
        </Panel>
        <div className="findings">
          <Finding index={1} title="Basit model öne çıkıyor">
            Doğrusal regresyon (MAE {fmt(num(lr, 'mae_mean'), 2)}) bütün yapay sinir ağlarından daha düşük hata verdi.
          </Finding>
          <Finding index={2} title="Mevsimsel kayma → sistematik fazla tahmin">
            YSA'ların ortalama bias'ı +{fmt(Math.min(...nnBias), 1)} ile +{fmt(Math.max(...nnBias), 1)} µg/m³ arasında; kış
            test döneminde sıcaklık ve S4 eğitim aralığının dışına çıkıyor.
          </Finding>
          <Finding index={3} title="Makalenin çok düşük hatası protokolden">
            Makale benzeri koşulda (S2 + rastgele CV) MAE {fmt(num(paperLike, 'mae_mean'), 3)}; güvenli protokolde aynı ağ{' '}
            {fmt(num(safe, 'mae_mean'), 2)}.
          </Finding>
        </div>
      </div>
    </>
  );
}
