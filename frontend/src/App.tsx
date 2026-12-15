/**
 * YZM517 results dashboard: application shell (navigation + page routing).
 *
 * Pages live in ./pages and read stored experiment results through the
 * read-only FastAPI service; see api.ts. No result is generated in the UI.
 */
import { useEffect, useState } from 'react';
import {
  Activity,
  BookOpen,
  CalendarDays,
  Clock3,
  FileText,
  Gauge,
  Menu,
  Scale,
  ShieldAlert,
  X,
} from 'lucide-react';
import type { RunList } from './api';
import { useResource } from './api';
import { D2Page } from './pages/D2Page';
import { D3Page, D4Page } from './pages/D3D4Pages';
import { FrappePage, MethodPage, ReportsPage } from './pages/InfoPages';
import { Overview } from './pages/Overview';
import { PaperPage } from './pages/PaperPage';

const NAV = [
  { id: 'overview', label: 'Genel Bakış', icon: Gauge, section: 'Özet' },
  { id: 'd2', label: 'D2 · Model karşılaştırması', icon: Activity, section: 'Deneyler' },
  { id: 'd3', label: 'D3 · Eğitim süresi', icon: Clock3, section: 'Deneyler' },
  { id: 'd4', label: 'D4 · Aylık performans', icon: CalendarDays, section: 'Deneyler' },
  { id: 'paper', label: 'Makale karşılaştırması', icon: Scale, section: 'Deneyler' },
  { id: 'frappe', label: 'FRAPPE denetimi', icon: ShieldAlert, section: 'Doğrulama' },
  { id: 'method', label: 'Metodoloji', icon: BookOpen, section: 'Doğrulama' },
  { id: 'reports', label: 'Kaynaklar ve raporlar', icon: FileText, section: 'Doğrulama' },
] as const;
type PageId = (typeof NAV)[number]['id'];

function App() {
  const [page, setPage] = useState<PageId>('overview');
  const [menuOpen, setMenuOpen] = useState(false);
  const runs = useResource<RunList>('experiments');
  const current = NAV.find((n) => n.id === page)!;

  // If the run list failed (e.g. the API started late), try again on navigation.
  useEffect(() => {
    if (runs.error) runs.reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page]);

  const go = (id: string) => {
    setPage(id as PageId);
    setMenuOpen(false);
    window.scrollTo({ top: 0 });
  };

  let body;
  switch (page) {
    case 'd2':
      body = <D2Page runs={runs.data?.D2 ?? []} />;
      break;
    case 'd3':
      body = <D3Page runs={runs.data?.D3 ?? []} />;
      break;
    case 'd4':
      body = <D4Page runs={runs.data?.D4 ?? []} />;
      break;
    case 'paper':
      body = <PaperPage />;
      break;
    case 'frappe':
      body = <FrappePage />;
      break;
    case 'method':
      body = <MethodPage />;
      break;
    case 'reports':
      body = <ReportsPage />;
      break;
    default:
      body = <Overview go={go} />;
  }

  const sections = [...new Set(NAV.map((n) => n.section))];
  return (
    <div className="app">
      {menuOpen && <div className="scrim" onClick={() => setMenuOpen(false)} />}
      <aside className={menuOpen ? 'sidebar open' : 'sidebar'}>
        <div className="brand">
          <div className="brandicon">
            <Activity />
          </div>
          <div>
            <b>CALIBRATION</b>
            <small>RESEARCH CONSOLE</small>
          </div>
          <button className="iconbutton closemenu" onClick={() => setMenuOpen(false)} aria-label="Menüyü kapat">
            <X size={18} />
          </button>
        </div>
        {sections.map((section) => (
          <div key={section}>
            <div className="navlabel">{section.toLocaleUpperCase('tr-TR')}</div>
            <nav>
              {NAV.filter((n) => n.section === section).map(({ id, label, icon: Icon }) => (
                <button key={id} className={page === id ? 'navitem active' : 'navitem'} onClick={() => go(id)}>
                  <Icon size={17} />
                  <span>{label}</span>
                </button>
              ))}
            </nav>
          </div>
        ))}
        <div className="sidebarbottom">
          <b>UCI Air Quality</b>
          <span>Mart 2004 – Nisan 2005 · saatlik</span>
          <span>Hedef: C6H6(GT), µg/m³</span>
        </div>
      </aside>
      <main>
        <header className="topbar">
          <button className="iconbutton mobilemenu" onClick={() => setMenuOpen(true)} aria-label="Menüyü aç">
            <Menu size={20} />
          </button>
          <div className="crumb">
            Araştırma <span>/</span> {current.label}
          </div>
          <span className="badge">Salt okunur · kayıtlı deney sonuçları</span>
        </header>
        <div className="content">
          <div className="pagehead">
            <div>
              <div className="eyebrow">FIELD SENSOR CALIBRATION · YZM517</div>
              <h2>{current.label}</h2>
            </div>
          </div>
          {body}
          <footer>
            Sonuçlar kayıtlı deney dosyalarından FastAPI üzerinden okunur · Arayüzde yeni sonuç üretilmez.
            <span>Kocaeli Üniversitesi · YZM517 Yapay Sinir Ağları</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
