# D4 — Aylık test dönemi performansı

Aylık metrikler mevcut D2 tahmin CSV'lerinden yeniden hesaplandı; tahminler aylara göre hizalanmadan önce timestamp, observation ID ve gerçek hedef sıraları model bazında birebir doğrulandı.

MAE/RMSE hedef birimi µg/m³, Bias = ortalama(tahmin − gerçek) µg/m³, R² boyutsuzdur. Aylar arası değişim mevsimsellik, ortam koşulları, veri dağılımı ve ölçüm sistemi etkileşimleriyle ilişkili olabilir; tek başına sensör yaşlanmasının kanıtı değildir.

Grafik üretimine uygun uzun format `monthly_metrics.csv` dosyasındadır. Kaynak D2 kayıtları değiştirilmemiştir.

Kaynak yapılandırma okuma notu: Read-only parse normalized trailing literal \n in d2_uci_seed42_20261211_mlplm_seed42_C6H6-GT_MLP_config.json; source record was not changed.
