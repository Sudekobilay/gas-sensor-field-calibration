/** FRAPPE audit, methodology and the research report library. */
import { useEffect, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Frappe } from '../api';
import { useResource } from '../api';
import { DataTable, Intro, Kpi, Panel, State } from '../components/ui';
import { fmt } from '../format';

export function FrappePage() {
  const fr = useResource<Frappe>('frappe');
  if (fr.loading) return <State />;
  if (fr.error) return <State error={fr.error} retry={fr.reload} />;
  const decision = fr.data!.decision;
  const compatibility = fr.data!.compatibility;
  return (
    <>
      <Intro
        eyebrow="BAĞIMSIZ DOĞRULAMA DENETİMİ"
        title="Referans ölçümü var; UCI girdileriyle uyum yok"
        text="FRAPPE verisi bağımsız UCI model başarısı olarak sunulmamaktadır."
      />
      <div className="notice critical">
        <b>Karar: UCI D2 modelleri için doğrudan dış doğrulama uygun değil</b>
        <p>{String(decision?.decision ?? 'Denetim kararı yüklenemedi.')}</p>
      </div>
      <div className="metrics compact">
        <Kpi label="NASA PTR-QMS R0 kayıtları" value={fmt(decision?.nasa_ptrms_r0?.records, 0)} hint="Figaro ile eşleşmiş örnek sayısı değildir" />
        <Kpi label="Referans birimi" value="ppbv" hint="UCI hedefi µg/m³ · dönüşüm yapılmadı" tone="amber" />
        <Kpi
          label="Revizyon"
          value={String(decision?.nasa_ptrms_r0?.format ?? 'R0 preliminary').split(';')[0]}
          hint="Ön veri; final QA onayı değildir"
          tone="blue"
        />
      </div>
      <Panel title="Ölçüm uyumluluğu" sub="Denetim dosyasındaki karşılaştırmalar">
        <DataTable rows={compatibility} columns={Object.keys(compatibility[0] ?? {})} />
      </Panel>
      <Panel title="Denetim raporu" sub="Kaynak, QA/QC, zaman ve uyumluluk">
        <div className="markdown-document">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{fr.data!.report}</ReactMarkdown>
        </div>
      </Panel>
    </>
  );
}

const METHOD_CARDS: [string, string][] = [
  ['Veri kaynağı', 'UCI Air Quality · Veri_Seti/raw/AirQualityUCI.xlsx · 9.357 saatlik kayıt · −200 = eksik ölçüm'],
  ['Hedef', 'C6H6(GT) · referans analizörün ölçtüğü benzen · µg/m³'],
  ['Güvenli girdiler', 'PT08.S1(CO), PT08.S3(NOx), PT08.S4(NO2), PT08.S5(O3), T, RH'],
  ['Dışlanan girdiler', 'PT08.S2(NMHC) (hedefle deterministik ilişki), tüm GT gazları, AH, hedef gecikmeleri'],
  ['Zaman bölmesi', 'Eğitim 10.03–30.10.2004 · doğrulama –01.01.2005 · test –05.04.2005 · bölümler arası 48 saat embargo'],
  ['Ön işleme', 'Ortalama ile doldurma + StandardScaler; yalnızca eğitim verisinde fit edilir'],
  ['Modeller', 'LR, MLP (Adam), MLP-LM (Levenberg–Marquardt), RBF (K-Means + ridge), LSTM, GRU (6 saatlik pencere)'],
  ['Doğrulama kümesinin rolü', 'Yalnızca erken durdurma ve RBF hiperparametre seçimi; test hiçbir seçimde kullanılmaz'],
  ['Metrikler', 'MAE, MSE, RMSE, R², Bias, Spearman, MRE, Std.RE, MAPE'],
  ['Deneyler', 'D2: 6 model, 5 seed · D3: 1/2/4/8 hafta · D4: aylık · E1: hedef ölçekleme · D1: makale protokolü kontrolü'],
  ['Tekrarlanabilirlik', 'python run_experiments.py ve python -m Kaynak_Kodlar.ek_deneyler · kaynak dosya SHA-256 kayıtlı'],
  ['Bilimsel sınır', 'S2–C6H6 ilişkisinin türetim yönü belgelenmemiştir; S2 ihtiyat gereği ana deneylerden çıkarılmıştır'],
];

export function MethodPage() {
  return (
    <>
      <Intro eyebrow="YÖNTEM" title="Veri ve değerlendirme protokolü" text="Sonuçları yorumlarken değiştirilmeyen temel deney kararları." />
      <div className="flow" aria-label="Akış diyagramı">
        {['Excel verisi', 'Doğrulama', 'Hedef ve güvenli girdiler', 'Kronolojik bölme + embargo', 'Eğitimde fit edilen ön işleme', 'Model eğitimi', 'Tek seferlik test'].map(
          (step, i) => (
            <div className="flowstep" key={step}>
              <span>{i + 1}</span>
              {step}
            </div>
          ),
        )}
      </div>
      <div className="methodgrid">
        {METHOD_CARDS.map(([title, text]) => (
          <article className="methodcard" key={title}>
            <span>{title}</span>
            <p>{text}</p>
          </article>
        ))}
      </div>
    </>
  );
}

const REPORTS = [
  { title: 'AirQualityUCI Veri Seti Analizi', file: '01_Veri_Seti_Analizi.md', group: 'Araştırma' },
  { title: 'De Vito vd. (2008) Makale İncelemesi', file: '02_Makale_2008_Incelemesi.md', group: 'Araştırma' },
  { title: '2009 Makale İncelemesi', file: '03_Makale_2009_Incelemesi.md', group: 'Araştırma' },
  { title: 'Makale Karşılaştırması', file: '04_Makale_Karsilastirmasi.md', group: 'Araştırma' },
  { title: 'D0 Veri Denetimi', file: '05_D0_Denetim_Raporu.md', group: 'Araştırma' },
  { title: 'D2 Ortak Model Deneyi', file: 'D2_Ortak_Ozet.md', group: 'Deney' },
  { title: 'D3 Eğitim Süresi Deneyi', file: 'D3_Egitim_Suresi_Ozet.md', group: 'Deney' },
  { title: 'D4 Aylık Performans Raporu', file: 'D4_Aylik_Performans_Raporu.md', group: 'Deney' },
  { title: 'FRAPPE Bağımsız Doğrulama Denetimi', file: 'FRAPPE_BAGIMSIZ_DOGRULAMA_RAPORU.md', group: 'Deney' },
];

export function ReportsPage() {
  const [index, setIndex] = useState(0);
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const report = REPORTS[index]!;
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    fetch(`/reports/${encodeURIComponent(report.file)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Rapor yüklenemedi (${r.status})`);
        return r.text();
      })
      .then((t) => active && setText(t))
      .catch((e) => active && setError(e instanceof Error ? e.message : 'Rapor okunamadı'))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [report.file, tick]);
  return (
    <>
      <Intro
        eyebrow="ARAŞTIRMA KÜTÜPHANESİ"
        title="Raporlar ve kaynaklar"
        text="Araştırma ve deney raporlarının tam metni, kaynak dosya içeriği korunarak görüntülenir."
      />
      <div className="report-layout">
        <aside className="report-list">
          {REPORTS.map((r, i) => (
            <button className={i === index ? 'selected' : ''} onClick={() => setIndex(i)} key={r.file}>
              {r.title}
              <small>{r.group}</small>
            </button>
          ))}
        </aside>
        <article className="markdown-document">
          {loading ? (
            <State />
          ) : error ? (
            <State error={error} retry={() => setTick((t) => t + 1)} />
          ) : (
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
          )}
        </article>
      </div>
    </>
  );
}
