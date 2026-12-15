/** Comparison with De Vito et al. (2008): D1 control design and E1 fix. */
import type { Row, Supplementary } from '../api';
import { useResource } from '../api';
import { GroupedBars } from '../components/charts';
import { DataTable, Intro, Kpi, Panel, State } from '../components/ui';
import { fmt, num } from '../format';

/** Short axis label for one D1 condition, e.g. "S2 + CV". */
function condition(row: Row): string {
  const inputs = String(row.inputs).startsWith('S2 dahil') ? 'S2 var' : 'S2 yok';
  const evaluation = String(row.evaluation).startsWith('rastgele') ? 'rastgele CV' : 'kronolojik';
  return `${inputs} · ${evaluation}`;
}

function find(rows: Row[], s2: boolean, cv: boolean, model: string) {
  return rows.find(
    (r) =>
      String(r.inputs).startsWith(s2 ? 'S2 dahil' : 'S2 hariç') &&
      String(r.evaluation).startsWith(cv ? 'rastgele' : 'kronolojik') &&
      String(r.model).startsWith(model),
  );
}

export function PaperPage() {
  const data = useResource<Supplementary>('supplementary');
  if (data.loading) return <State />;
  if (data.error) return <State error={data.error} retry={data.reload} />;
  const paper = data.data!.paper_reference;
  const d1 = data.data?.d1 ?? [];
  const e1 = data.data?.e1 ?? [];
  const paperLike = find(d1, true, true, 'MLP');
  const noS2 = find(d1, false, true, 'MLP');
  const safe = find(d1, false, false, 'MLP');

  return (
    <>
      <Intro
        eyebrow="REFERANS MAKALE · KONTROL DENEYİ"
        title="Makalenin MAE'si neden bu kadar düşük?"
        text={
          <>
            {paper.source} benzen için MAE {fmt(paper.mae, 4)} µg/m³ bildiriyor. Makaledeki ağı (5 tanh nöron, RPROP)
            yeniden uygulayıp iki etkeni ayırdık: PT08.S2 girdisi ve değerlendirme biçimi. Her koşul 5 seed ile koşuldu.
          </>
        }
      />
      <div className="metrics">
        <Kpi label="Makalenin bildirdiği MAE" value={fmt(paper.mae, 4)} hint={`SCC ${fmt(paper.scc, 4)} · µg/m³`} tone="red" />
        <Kpi label="Makale benzeri koşul" value={fmt(num(paperLike, 'mae_mean'), 3)} hint="S2 var · rastgele 3-katlı CV" tone="amber" />
        <Kpi label="S2 çıkarılınca" value={fmt(num(noS2, 'mae_mean'), 3)} hint={`rastgele CV · hata ${fmt((num(noS2, 'mae_mean') ?? 0) / (num(paperLike, 'mae_mean') ?? 1), 0)} kat artıyor`} tone="blue" />
        <Kpi label="Güvenli protokol" value={fmt(num(safe, 'mae_mean'), 3)} hint="S2 yok · kronolojik test (projenin ana kurgusu)" />
      </div>

      <Panel
        title="D1 · 2 × 2 kontrol deneyi"
        sub="Test MAE · logaritmik eksen · kesikli çizgi makalenin değeri"
      >
        <GroupedBars
          rows={d1}
          category={condition}
          series="model"
          value="mae_mean"
          unit="µg/m³"
          log
          reference={{ value: paper.mae, label: `Makale ${fmt(paper.mae, 4)}` }}
        />
        <div className="notice critical">
          <b>Bu sonuçlar kontrol deneyidir.</b>
          <p>
            PT08.S2 bu veri setinde hedefle deterministik ilişkilidir; rastgele CV ise ardışık saatleri eğitim ve teste
            dağıtır. Bu iki koşulu içeren satırlar sızıntının etkisini gösterir, geçerli saha kalibrasyonu başarımı değildir.
          </p>
        </div>
        <DataTable
          rows={d1}
          columns={['inputs', 'evaluation', 'model', 'mae_mean', 'mae_std', 'r2_mean', 'spearman_mean', 'n_runs']}
          labels={{
            inputs: 'Girdi',
            evaluation: 'Değerlendirme',
            model: 'Model',
            mae_mean: 'MAE',
            mae_std: 'MAE std',
            r2_mean: 'R²',
            spearman_mean: 'Spearman',
            n_runs: 'Koşu',
          }}
        />
      </Panel>

      <Panel title="E1 · Hedef ölçekleme ve sıfırda kırpma" sub="D2 bölmesi ve girdileri · test MAE · düşük değer daha iyi">
        <GroupedBars rows={e1} category={(r) => String(r.model)} series="variant" value="mae_mean" unit="µg/m³" height={280} />
        <DataTable
          rows={e1}
          columns={['model', 'variant', 'mae_mean', 'mae_std', 'r2_mean', 'bias_mean', 'negative_prediction_share_mean', 'n_runs']}
          labels={{
            model: 'Model',
            variant: 'Varyant',
            mae_mean: 'MAE',
            mae_std: 'MAE std',
            r2_mean: 'R²',
            bias_mean: 'Bias',
            negative_prediction_share_mean: 'Negatif tahmin oranı',
            n_runs: 'Koşu',
          }}
        />
        <p className="note">
          LR'nin negatif (fiziksel olarak imkânsız) tahminleri sıfırda kırpıldığında hata belirgin düşer. MLP'de hedef
          ölçekleme hatayı azaltır ama seedler arası yayılım büyüktür; RBF'nin çıkış katmanı doğrusal ridge olduğu için
          sonuç değişmez.
        </p>
      </Panel>
    </>
  );
}
