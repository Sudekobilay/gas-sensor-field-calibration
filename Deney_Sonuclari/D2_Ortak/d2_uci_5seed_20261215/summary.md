# D2 UCI model karşılaştırması

Seed(ler): 42, 1, 2, 3, 4. Ortalama ve örnek standart sapma seed koşuları üzerinden hesaplanmıştır.

Karşılaştırma tablosu `comparison.csv` dosyasındadır. MAE/MSE/RMSE ve Bias hedef birimi µg/m³ (MSE: (µg/m³)²); MRE işaretli göreli hatadır, MAPE yüzde cinsindedir. Test seti ortak observation ID/timestamp/y_true sırasıyla doğrulanmıştır.

## Notlar (15 Aralık 2026)

- Seed 42 koşularının altı modelde de metrikleri `d2_uci_seed42_20261211` kayıtlarıyla birebir aynıdır (deterministik yeniden üretim doğrulandı).
- MAE sıralaması (5 seed ortalaması): LR 2,161 < RBF 2,301 < LSTM 2,736 < GRU 2,993 < MLP-LM 3,135 < MLP 3,596. Seed 42'deki GRU sonucu (2,487) ortalamanın altında kalan şanslı bir koşudur.
- **Eğitim süreleri bu koşuda güvenilir değildir:** koşu, aynı makinede eşzamanlı çalışan ek deneylerle CPU paylaşmıştır (bkz. büyük `training_time_std`). Eğitim süresi karşılaştırması için D3 veya tek başına çalışan seed-42 koşusu kullanılmalıdır.
