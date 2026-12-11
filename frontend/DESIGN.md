# Design system — YZM517 Sensor Calibration Lab

DesignMD was reviewed; the free technical/developer-tools direction is the closest fit. This project uses its own implementation and no proprietary assets.

- **Visual language:** quiet scientific instrument panel; dark evergreen shell, warm-white data canvas, restrained lime signal accent, teal secondary series.
- **Color tokens:** ink `#14201F`, shell `#101A19`, canvas `#F5F7F4`, surface `#FFFFFF`, line `#E1E8E2`, muted `#73817A`, signal `#B9E769`, teal `#168C78`, amber `#D99A3B`, danger `#C65B50`.
- **Typography:** system sans for interface, tabular numerals for metrics; strong compact headings and legible body text.
- **Layout:** 244px desktop navigation rail, 12-column content grid, 20px cards, 8px spacing scale; collapses to top navigation on small screens.
- **Components:** bordered panels, compact metric cards, accessible tables, chips for protocol status, restrained line/bar charts with units and tooltips.
- **Motion:** 160ms color/opacity transitions only; honor `prefers-reduced-motion`.
- **Data integrity:** values and chart points must originate from the FastAPI endpoints. Empty/error/loading states are explicit; never substitute demo data.
