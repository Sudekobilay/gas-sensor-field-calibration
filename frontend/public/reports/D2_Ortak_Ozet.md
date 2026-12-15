# D2 UCI model karşılaştırması

Seed: 42 (tek seed). Her modelin ortalaması bu tek koşu değeridir; seedler arası standart sapma hesaplanamaz ve comparison.csv içindeki std alanları NaN bırakılmıştır. Bunlar seed varyasyonu tahmini değildir.

Altı modelin tamamı 2.064 ortak test gözleminde değerlendirilmiştir. Hedef C6H6(GT), kaynak Veri_Seti/raw/AirQualityUCI.xlsx. Hedef birimi µg/m³. MRE işaretli göreli hata, MAPE mutlak göreli hata yüzdesidir. Eğitim süreleri sadece model fit süresidir.

Metriklerin koşu değerleri `artifacts/metrics/*_metrics.csv`; tahmin ve observation metadata kayıtları `artifacts/metrics/*_predictions.csv`; yapılandırmalar ve kaynak SHA-256 `artifacts/metrics/*_config.json` dosyalarındadır. Ortak timestamp, observation ID, y_true, split, preprocessing ve kaynak hash doğrulamaları başarılıdır.
