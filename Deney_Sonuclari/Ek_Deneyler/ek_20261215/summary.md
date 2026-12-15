# Ek deneyler — E1 ve D1 (15 Aralık 2026)

Seed'ler: 42, 1, 2, 3, 4. Hedef `C6H6(GT)`, birim µg/m³. Kod: `Kaynak_Kodlar/ek_deneyler.py`.
Tüm satır değerleri `e1_runs.csv` / `d1_runs.csv`, özetler `e1_summary.csv` / `d1_summary.csv` dosyalarındadır.
LR deterministik olduğu için tek koşu (D1 CV'de 3 kat) içerir; std boş bırakılmıştır.

## E1 — Hedef ölçekleme ve sıfırda kırpma (D2 bölmesi, 6 güvenli girdi)

| Model | Varyant | MAE ort. (std) | R² | Bias | Negatif tahmin oranı |
|---|---|---:|---:|---:|---:|
| LR | D2 (ham) | 2,161 | 0,832 | −1,638 | %17,5 |
| LR | sıfırda kırpma | **1,750** | 0,891 | −1,227 | %0 |
| MLP (Adam) | D2 (ham) | 3,596 (0,314) | 0,647 | +3,544 | %0,1 |
| MLP (Adam) | hedef ölçekleme + kırpma | 2,742 (0,994) | 0,754 | +2,606 | %0 |
| RBF | D2 (ham) | 2,301 (0,021) | 0,819 | +1,613 | %0 |
| RBF | hedef ölçekleme + kırpma | 2,301 (0,021) | 0,819 | +1,613 | %0 |

Gözlemler:
- LR test tahminlerinin %17,5'i fiziksel olarak imkânsız negatif değerlerdir; kırpma MAE'yi 2,16'dan 1,75'e indirir.
- Hedef ölçekleme MLP'nin hatasını azaltır ama seed'ler arası yayılım büyüktür (std 0,99) ve sistematik pozitif bias sürer.
- RBF'de değişiklik yoktur: çıkış katmanı kesişimi cezalandırılmayan doğrusal ridge çözümü olduğundan hedef ölçeklemeye eşdeğer kalır ve negatif tahmin üretmemiştir.
- Bias'ın kaynağı çıkış ölçeği değil; test dönemindeki kovaryat kayması (T ve PT08.S4 test değerlerinin yaklaşık yarısı eğitim aralığının dışında) olarak kalır.

## D1 — Makale protokolü kontrol deneyi (2 × 2)

Ağ: De Vito vd. (2008) benzeri tek gizli katman, 5 tanh nöron, tam yığın RPROP, erken durdurma.
"Rastgele 3-katlı CV" eğitim dönemi (Mart–Ekim 2004, ~8 ay) içinde yapılır; ön işleme her katın eğitim kısmında fit edilir; erken durdurma için katın eğitim kısmından rastgele %20 ayrılır.

| Girdi | Değerlendirme | Model | MAE ort. (std) | R² | Spearman |
|---|---|---|---:|---:|---:|
| S2 dahil (7) | rastgele 3-katlı CV | MLP 5-tanh RPROP | **0,048** (0,014) | 0,9997 | 1,000 |
| S2 dahil (7) | rastgele 3-katlı CV | LR | 0,714 | 0,982 | 0,995 |
| S2 dahil (7) | kronolojik test | MLP 5-tanh RPROP | 0,267 (0,126) | 0,996 | 0,999 |
| S2 dahil (7) | kronolojik test | LR | 2,637 | 0,806 | 0,994 |
| S2 hariç (6) | rastgele 3-katlı CV | MLP 5-tanh RPROP | 0,892 (0,022) | 0,967 | 0,986 |
| S2 hariç (6) | rastgele 3-katlı CV | LR | 1,649 | 0,908 | 0,965 |
| S2 hariç (6) | kronolojik test | MLP 5-tanh RPROP | 2,398 (0,428) | 0,814 | 0,979 |
| S2 hariç (6) | kronolojik test | LR | 2,161 | 0,832 | 0,968 |

Karşılaştırma: makalenin 8 aylık 3-katlı CV deneyi için bildirdiği MAE 0,0337 µg/m³, SCC 0,9998'dir.

Gözlemler:
- Makaleye en yakın koşul (S2 dahil + rastgele CV) MAE 0,048 ile makale değerine aynı büyüklük mertebesinde yaklaşır.
- PT08.S2 girdiden çıkarıldığında rastgele CV'de MAE ~19 kat (0,048 → 0,892), kronolojik testte ~9 kat (0,267 → 2,398) artar. Hatanın en büyük kısmı S2'nin varlığına bağlıdır.
- Rastgele CV, aynı girdilerle kronolojik teste göre MAE'yi 2,7–5,6 kat iyimser gösterir (saatlik ardışık gözlemler katlar arasında bölünür).
- Güvenli protokolde (S2 hariç + kronolojik) makale ağı, LR'yi geçemez; D2 bulgusuyla tutarlıdır.
- **S2 dahil ve rastgele CV satırları kontrol sonucudur; geçerli saha kalibrasyonu başarımı olarak sunulmamalıdır.** S2–C6H6(GT) ilişkisinin türetim yönü veri setinde belgelenmemiştir; bu deney yalnızca etkiyi ölçer, nedeni kanıtlamaz.
