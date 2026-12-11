# LR-RBF-MLP ortak test kümesi karşılaştırması

## Doğrulama

Yalnızca kayıtlı deney dosyaları kullanıldı; yeni eğitim yapılmadı. `compare_evaluations()` kontrolü başarılı oldu. Üç deney aynı hedefi (`C6H6(GT)`), altı özelliği, kaynak dosya/hash’ini, split ve preprocessing ayarlarını; aynı sıradaki 2.064 test timestamp’ini, observation ID’sini ve gerçek hedef değerlerini kullanıyor.

Hedef birimi: `µg/m³`. Kaynak: `Veri_Seti/raw/AirQualityUCI.xlsx`; SHA-256: `c92d102bb35cd4c0b42c0b6a1336c4065ccdca7069f80a6890ee1b7e3124bd5d`.

## Metrik karşılaştırması

| Model | MAE (µg/m³) | MSE ((µg/m³)^2) | RMSE (µg/m³) | R² | Bias (µg/m³) | Spearman | MRE | Std. RE | MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 2.1608 | 7.4046 | 2.7211 | 0.8319 | -1.6383 | 0.9682 | -0.9341 | 3.5228 | 99.9043 |
| RBF | 2.3233 | 8.1248 | 2.8504 | 0.8156 | 1.6586 | 0.9159 | 1.0413 | 3.8301 | 107.6672 |
| MLP | 3.6198 | 15.7031 | 3.9627 | 0.6435 | 3.5796 | 0.9827 | 0.7487 | 0.5845 | 74.9853 |

MAE sıralaması (düşük daha iyi): **LR, RBF, MLP**. RMSE: **LR, RBF, MLP**. R²: **LR, RBF, MLP**. Spearman: **MLP, LR, RBF** (yüksek daha iyi). MAPE: **MLP, LR, RBF** (düşük daha iyi).

## Artık ve sistematik hata

Artık `tahmin - gerçek` olarak tanımlandı. LR’nin negatif Bias’ı ortalama düşük tahmine; RBF ve MLP’nin pozitif Bias’ları ortalama yüksek tahmine işaret ediyor. MLP Spearman’da en yüksek değeri verirken MAE/RMSE’si de en yüksek; sıralama uyumu mutlak hatanın yerine geçmez.

| Model | Ortalama artık (µg/m³) | Medyan artık (µg/m³) | Artık std (µg/m³) | Mutlak artık p90 (µg/m³) |
|---|---:|---:|---:|---:|
| LR | -1.6383 | -1.6478 | 2.1727 | 4.3233 |
| RBF | 1.6586 | 1.8251 | 2.3182 | 4.3661 |
| MLP | 3.5796 | 3.4591 | 1.6999 | 5.8234 |

## Metrik tanımları ve sınırlılıklar

- Bias = ortalama(`tahmin - gerçek`); işareti ortalama hata yönünü belirtir.
- MRE = ortalama((`tahmin - gerçek`) / `gerçek`): **işaretli ortalama göreli hata**, birimsiz orandır; MAPE değildir.
- Std. RE, işaretli göreli hataların popülasyon standart sapmasıdır (`ddof=0`).
- MAPE = ortalama(abs((`tahmin - gerçek`) / `gerçek`)) x 100: **mutlak göreli hata yüzdesi**.
- Test hedefi minimumu 0.1490 µg/m³; 1 µg/m³ altında 82, 5 µg/m³ altında 827 gözlem ve sıfır hedef sayısı 0. Küçük hedef paydaları göreli hata metriklerini büyütebilir; bu nedenle MRE/Std. RE/MAPE mutlak hata metrikleriyle birlikte değerlendirilmelidir.
- Sonuçlar tek kronolojik holdout kümesine dayanıyor; belirsizlik aralıkları ve tekrarlı seed değişkenliği hesaplanmadı.

## Grafikler

- [Gerçek-tahmin grafiği](./actual_vs_predicted.png)
- [Artık dağılımları](./residual_distribution.png)
- [Gerçek değere göre artıklar](./residuals_vs_actual.png)
- [MAE, RMSE ve Bias](./metric_absolute_errors.png)
- [MSE](./metric_mse.png)
- [R² ve Spearman](./metric_correlations.png)
- [MRE, Std. RE ve MAPE](./metric_relative_errors.png)
