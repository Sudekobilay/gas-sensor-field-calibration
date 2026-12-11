# FRAPPE–DISCOVER-AQ bağımsız doğrulama denetimi

**Karar: UCI-D2 modelleri için doğrudan bağımsız dış doğrulama uygun değil.** FRAPPE arşivinde Figaro TGS2600/TGS2602 sensör kayıtlarıyla zaman bakımından eşleştirilmiş, bağımsız PTR-QMS `Benz` referansı bulunuyor. Ancak UCI’de eğitilmiş D2 modellerinin dört PT08 sensör girdisi FRAPPE’de doğrulanmış eşdeğerlere sahip değil. Ölçüm eşdeğerliği kanıtlanmadan Figaro sinyallerini PT08 kanalları yerine kullanmak geçerli dış doğrulama olmaz. Bu nedenle UCI modelleri FRAPPE üzerinde çalıştırılmadı.

## Önceki bulgular ve kullanılan kaynaklar

Önceki Mendeley incelemesinde `CompleteData.mat` içindeki Primary/Secondary U-Pod tablolarında Figaro TGS2600/TGS2602 girdileri ile PTR-QMS `Benz` hedefinin eşleştiği doğrulanmıştı. Bu görevde o inceleme tekrarlanmadı; yalnızca NASA R0 QA/QC ve UCI ölçüm uyumluluğu tamamlandı.

Resmî [Mendeley Version 1 veri sayfası](https://data.mendeley.com/datasets/hkn2tbcp67/1) DOI `10.17632/hkn2tbcp67.1`, lisans CC BY 4.0; arşivde 7 dosya var. Envanter: [mendeley_v1_file_inventory.csv](./mendeley_v1_file_inventory.csv). `CompleteData.mat` 730,236 bayt; SHA-256 `75cf306b4653a3caf14325266a9cbf45c3eec616f2085ada123205a99528b706`. README bunu işlenmiş veri olarak tanımlar: ısınma verisi çıkarılmış, Figaro dirençleri normalize edilmiş, alt-dakika kayıtları dakika medyanlarına ve eşleşmiş ölçümler 5 dakikalık ortalamalara dönüştürülmüştür. SciPy MATLAB MCOS tablo nesnelerini opaque handle olarak açtığından bu görevde satır/missing sayıları yeniden hesaplanmadı; sayı tahmin edilmedi.

[Makale](https://amt.copernicus.org/articles/12/1441/2019/amt-12-1441-2019.html), U-Pod’ların Platteville Atmospheric Observatory’de NATIVE Mobile Research Facility ile birlikte yaklaşık bir ay konuşlandırıldığını bildirir. PTR-QMS yüksek zaman çözünürlüklü türleşmiş VOC referansı sağlamış; Figaro sinyalleri dakika bazında özetlenmiş, referansla eşleştirilmiş ve 5 dakikalık bloklara alınmıştır. Makale, referans serilerinde dakika–saat ölçeğinde boşluklar ile P1/P2 sensör güç kayıpları bulunduğunu bildirir; bu kampanya açıklamaları her bir NASA R0 boşluğunun nedenini tek başına belirlemez.

## NASA PTR-QMS R0 dosyası ve QA/QC

[NASA Platteville arşivinde](https://www-air.larc.nasa.gov/cgi-bin/ArcView/discover-aq.co-2014?GROUND-PLATTEVILLE=1) listelenen dosya: `discoveraq-PTRMS-benzene-merge_ground-platteville_20140717_R0_thru20140808.ict`. Yerel geçici kopyanın SHA-256’sı `86a1be905a84ab606bef9b7db24c7944d509bbeded162fb8be2157a4a9f926d6`; boyutu 1,411,256 bayt. Dosya başlığı PI Armin Wisthaler’i, PTR-MS cihazını, Platteville konumunu (40.1815°N, −104.7268°), benzene ölçümünü ve **R0: Preliminary data** revizyonunu kaydediyor.

Başlıkta doğruluk **±5%**, hassasiyet ise veri dosyasında bildirildiği biçimde açıklanmış; her satır için `Benzene_uncertainty_ppbv` mevcut. LLOD/ULOD işaretleri −8888/−7777, missing işareti −9999; bunların hiçbiri benzene veya belirsizlik sütununda görülmedi. Ayrı örnek-başı QA bayrak sütunu yok. Bu kontroller dosya içi tutarlılık ve bildirilen belirsizlik kanıtıdır; **R0’ın final QA onayı, düzenleyici referans yöntem eşdeğerliği veya tüm kampanya QA/QC prosedürlerinin geçtiği anlamına gelmez.**

| NASA R0 dosya denetimi | Hesaplanan sonuç |
|---|---:|
| Kayıt / sonlu Benz gözlemi | 28,009 / 28,009 |
| UTC zaman aralığı (`JDay` + `Mid_UTC`) | 2014-07-17 23:40:03 – 2014-08-08 21:42:37.9 |
| Benz min / mean / median / max | 0.008 / 0.53005 / 0.328 / 29.273 ppbv |
| Belirsizlik mean / min–max | 0.02666 / 0.005–0.223 ppbv |
| Benz missing/sentinel; yinelenen timestamp | 0; 0 |
| Kaynak satır sırasındaki geriye gidiş | 1 komşu adım |
| Sıralı medyan örnekleme aralığı | 60.5 s |
| >120 s / >300 s boşluk | 32 / 31; en uzun 47,447.7 s (yaklaşık 13.18 saat) |

Kaynak sırasındaki tek geriye gidiş yaklaşık 2014-07-28 23:05:43.8’den 23:04:43.3’e doğrudur. Zaman eşleştirmesi yapılacaksa sıralı UTC timestamp ve özgün satır kimliği korunmalıdır. Uzun boşlukların hangi özel operasyon olayından kaynaklandığı yalnızca bu dosyadan çıkarılamaz. NASA dosyasından hesaplanan ortalama ve maksimum, Halliday et al.’ın kampanya özeti olan 0.53 ve 29.3 ppbv ile yuvarlama düzeyinde tutarlıdır; bu toplu çapraz kontrol, Mendeley’deki her satırın R0’dan bire bir yeniden üretildiğini kanıtlamaz ([Halliday et al., 2016](https://doi.org/10.1002/2016JD025327)).

Ayrıntılar [nasa_ptrms_benzene_quality.json](./nasa_ptrms_benzene_quality.json) ve [nasa_ptrms_benzene_quality.csv](./nasa_ptrms_benzene_quality.csv) dosyalarında.

## Ölçüm ve zaman uyumluluğu

| D2 değişkeni | FRAPPE’deki ölçüm | Değerlendirme |
|---|---|---|
| PT08.S1(CO), PT08.S3(NOx), PT08.S4(NO2), PT08.S5(O3) | Figaro TGS2600/TGS2602 direnç/voltaj kanalları ve U-Pod’un diğer sensörleri | Dört PT08 kanalına doğrulanmış bire bir eşdeğer yok; girdi şeması uyumsuz. |
| T, RH | U-Pod `Temp`, `RH` (ayrıca AH) | Kavramsal örtüşme var; platform, kalibrasyon ve özetleme eşitliği kanıtlanmış değil. |
| C6H6(GT), µg/m³ | PTR-QMS `Benz` / `Benzene_ppbv`, ppbv | Analit aynı, birimler farklı. Kütle/hacim dönüşümü için uygun basınç ve sıcaklık bilgisiyle açık, kayıt bazlı dönüşüm gerekir; burada dönüştürülmedi. |
| Zaman | NASA `JDay` + `Mid_UTC`; Mendeley `Time` UTC/GMT | Makaledeki eşleştirme FRAPPE sensör–referans çifti için destekleyici; UTC ile yerel `TimeL` karıştırılmamalı. |

Uyumluluk matrisi [measurement_compatibility.csv](./measurement_compatibility.csv) dosyasındadır. PTR-QMS referansı bağımsız ve doğrudan ölçülmüş benzene referansıdır; ancak mevcut UCI modellerinin dört PT08 girdisi olmadan `predict` çağrısı yapılamaz. Figaro ile FRAPPE verisine yeniden model uydurmak ayrı bir **FRAPPE-native** deney olur, UCI modeli için dış doğrulama olmaz. Bu nedenle bu görevde model fit’i, tahmini veya FRAPPE doğrulama skoru üretilmedi. UCI ve D2–D4 kayıtları değiştirilmedi.

## Sonuç

- **Bağımsız eşleşmiş benzene referansı:** var; PTR-QMS `Benz`, ppbv.
- **Kaynak izlenebilirliği:** NASA arşivindeki belirli R0 `.ict` dosyası ve SHA-256 kaydedildi.
- **QA/QC:** kısmen belgeli; R0 preliminary, ±5% accuracy ve kayıt bazlı uncertainty mevcut, fakat final QA/FRM/FEM sertifikası veya örnek QA flag’i yok.
- **UCI D2 doğrudan dış doğrulama:** uygun değil; sensör girdi şeması eşdeğer değil ve hedef birimi farklı.
- **Model çalıştırma:** yapılmadı; geçersiz kanal ikamesi veya farklı veriyle yeniden eğitim dış doğrulama olarak sunulmadı.
- **Korunan sonuçlar:** UCI ve D2–D4 kayıtlarına dokunulmadı.

### Makinece okunabilir çıktılar

- [independent_validation_decision.json](./independent_validation_decision.json)
- [nasa_ptrms_benzene_quality.json](./nasa_ptrms_benzene_quality.json)
- [nasa_ptrms_benzene_quality.csv](./nasa_ptrms_benzene_quality.csv)
- [measurement_compatibility.csv](./measurement_compatibility.csv)
- [mendeley_v1_file_inventory.csv](./mendeley_v1_file_inventory.csv)
