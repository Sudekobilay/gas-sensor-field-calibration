# On-Field Calibration of an Electronic Nose for Benzene Estimation in an Urban Pollution Monitoring Scenario (2008)

> **Yayın:** Sensors and Actuators B: Chemical, Volume 129, 2008, pp. 750–757  
> **Yazarlar:** De Vito ve arkadaşları  
> **Araştırma alanı:** Elektronik burun sistemleri, gaz sensörü kalibrasyonu ve yapay sinir ağları  
> **İnceleme türü:** Bilimsel makale ve deneysel yöntem analizi

---

## İçindekiler

1. [Makalenin Künyesi ve Araştırma Amacı](#1-makalenin-künyesi-ve-araştırma-amacı)
2. [Problem Tanımı ve Bilimsel Gerekçe](#2-problem-tanımı-ve-bilimsel-gerekçe)
3. [Deneysel Sistem ve Veri Toplama](#3-deneysel-sistem-ve-veri-toplama)
4. [Yapay Sinir Ağı Modeli](#4-yapay-sinir-ağı-modeli)
5. [Deneysel Tasarım](#5-deneysel-tasarım)
6. [Deneysel Bulgular](#6-deneysel-bulgular)
7. [Zamansal Değişim ve Yeniden Kalibrasyon](#7-zamansal-değişim-ve-yeniden-kalibrasyon)
8. [Makalenin Güçlü Yönleri](#8-makalenin-güçlü-yönleri)
9. [Sınırlılıklar ve Metodolojik Değerlendirme](#9-sınırlılıklar-ve-metodolojik-değerlendirme)
10. [Mevcut Proje Açısından Önemi](#10-mevcut-proje-açısından-önemi)
11. [Kaynakça](#11-kaynakça)

---

## 1. Makalenin Künyesi ve Araştırma Amacı

**Makale başlığı:** On-field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario

**Yazarlar:** De Vito ve arkadaşları

**Yayın:** Sensors and Actuators B: Chemical, 129 (2008), 750–757.

**DOI:** https://doi.org/10.1016/j.snb.2007.09.060

Makale, düşük maliyetli elektronik burun sistemlerinin gerçek şehir ortamında benzen konsantrasyonunu tahmin edebilmesi için saha kalibrasyonu yaklaşımını incelemektedir.

Çalışmanın temel amacı, metal oksit tabanlı gaz sensörlerinin ölçüm yanıtlarından yararlanarak referans ölçüm cihazı tarafından belirlenen benzen konsantrasyonlarını yapay sinir ağı ile tahmin etmektir.

Araştırma, laboratuvar ortamında yapılan kalibrasyonun gerçek atmosfer koşullarındaki karmaşık gaz karışımlarını temsil etmekte yetersiz kalabileceği probleminden hareket etmektedir.

## 2. Problem Tanımı ve Bilimsel Gerekçe

Geleneksel hava kalitesi izleme istasyonları yüksek maliyetli ve büyük boyutlu ölçüm sistemleridir. Bu durum, şehir içerisinde çok sayıda noktadan ölçüm alınmasını zorlaştırmaktadır.

Düşük maliyetli gaz sensörleri daha yoğun ölçüm ağı kurulmasına olanak sağlayabilir. Ancak metal oksit tabanlı sensörlerde aşağıdaki sorunlar bulunmaktadır:

- Gaz seçiciliğinin sınırlı olması
- Birden fazla gazdan etkilenebilme
- Çevresel koşullara duyarlılık
- Uzun süreli kullanımda sensör yanıtının değişebilmesi
- Laboratuvar kalibrasyonunun gerçek ortam koşullarına doğrudan aktarılamaması

Bu nedenle çalışma, sensörlerin gerçek ortamda referans cihazla birlikte ölçüm yapması ve elde edilen veriler kullanılarak kalibre edilmesi yaklaşımını ele almaktadır.

Makalenin temel modelleme yaklaşımı aşağıdaki fonksiyonla ifade edilebilir:

\[
C_{\mathrm{benzene}} =
f(R_1,R_2,\ldots,R_n)
\]

Burada:

- \(C_{\mathrm{benzene}}\): Tahmin edilmek istenen benzen konsantrasyonu
- \(R_i\): Gaz sensörlerinden elde edilen yanıtlar
- \(f\): Sensör yanıtları ile referans konsantrasyon arasındaki ilişkiyi öğrenen regresyon modeli

## 3. Deneysel Sistem ve Veri Toplama

### 3.1. Elektronik Burun Sistemi

Çalışmada Pirelli Labs tarafından geliştirilen taşınabilir bir elektronik burun sistemi kullanılmıştır.

Sistemin bildirilen özellikleri:

| Özellik | Açıklama |
|:--|:--|
| Sistem boyutları | 31 × 26 × 12 cm |
| Ağırlık | Yaklaşık 2,5 kg |
| Sensör teknolojisi | Metal oksit tabanlı kemorezistif sensörler |
| Örnekleme | 8 saniyelik ölçümler |
| Veri saklama | 72 saate kadar |
| İletişim | GSM |
| Deneysel kayıt | Saatlik ortalamalar |

Sistem, gerçek ortamda gaz sensörlerinden düzenli ölçüm alarak referans ölçüm cihazıyla karşılaştırılabilecek veri üretmektedir.

### 3.2. Sensör Yapısı

Makale, beş metal oksit tabanlı gaz sensöründen ve sıcaklık/nem ölçümü için kullanılan ek sensörlerden oluşan bir sistem tanımlamaktadır.

Gaz sensörleri CO, NOx, O3, NMHC ve NO2 ile ilişkili ölçümler sağlamaktadır.

Sıcaklık ve bağıl nem de sistemin çevresel ölçüm bileşenleri arasında yer almaktadır.

**Metodolojik not:** Makalede sensör sistemi yedi katı hâl sensörü olarak tanımlanırken farklı bölümlerde beş gaz sensörü ve sıcaklık/nem ölçümleri açıklanmaktadır. Bununla birlikte modelin kullandığı yedi giriş değişkeninin tamamı açık ve kesin biçimde listelenmemiştir. Bu nedenle giriş sayısı ve sensör türleri hakkında makalenin açıkça doğrulamadığı bir eşleştirme yapılmamalıdır.

### 3.3. Referans Ölçümler ve Deney Ortamı

Elektronik burun sistemi, İtalya'da yoğun trafik bulunan kentsel bir bölgede geleneksel hava kalitesi ölçüm istasyonuyla aynı noktada çalıştırılmıştır.

Referans ölçüm cihazı aşağıdaki kirleticiler için ölçüm sağlamıştır:

- CO
- NMHC
- C6H6
- NOx
- NO2

Bu çalışmada tahmin hedefi benzen (C6H6) konsantrasyonudur.

Ölçüm kampanyası Mart 2004 ile Nisan 2005 arasında yürütülmüştür. Çalışmanın farklı bölümlerinde yaklaşık bir yıllık ve 55 haftalık dönemlerden söz edilmektedir.

## 4. Yapay Sinir Ağı Modeli

### 4.1. Ağ Mimarisi

Çalışmada ileri beslemeli, tek gizli katmanlı bir yapay sinir ağı kullanılmıştır.

Genel mimari:

\[
7-X-1
\]

Burada:

- 7: Makalede belirtilen giriş sayısı
- X: Gizli katmandaki nöron sayısı
- 1: Benzen tahmini için çıkış nöronu

Gizli katman için farklı nöron sayıları denenmiştir:

| Gizli nöron sayısı | Değerlendirme |
|--:|:--|
| 3 | Aday mimari |
| 5 | En iyi bildirilen mimari |
| 15 | Aday mimari |
| 20 | Aday mimari |

Gizli katmanda MATLAB `tansig` aktivasyon fonksiyonu kullanılmıştır.

Çıkış katmanının aktivasyon fonksiyonu makalede açık biçimde belirtilmemiştir.

### 4.2. Eğitim Algoritmaları

Makalenin farklı deneylerinde iki eğitim yaklaşımı kullanılmıştır.

**Resilient Backpropagation (RPROP)**

İlk mimari değerlendirmesi ve sekiz aylık eğitim verisiyle yürütülen deneylerde RPROP ve erken durdurma yaklaşımı kullanılmıştır.

**Levenberg–Marquardt (LM)**

Eğitim süresinin etkisini değerlendiren deneylerde Levenberg–Marquardt algoritması kullanılmıştır.

Bu deneyde bildirilen ayarlar:

| Parametre | Değer |
|:--|:--|
| Eğitim algoritması | Levenberg–Marquardt |
| Hedef MSE | \(5 \times 10^{-7}\) |
| Maksimum epoch | 1000 |
| Tekrarlanan eğitim | 20 |

Bu iki algoritma farklı deney bölümlerinde kullanılmıştır. Makalenin sonuçları, bütün deneylerde tek bir algoritmanın kullanıldığı şeklinde yorumlanmamalıdır.

## 5. Deneysel Tasarım

### 5.1. Mimari Değerlendirmesi

Farklı gizli katman büyüklükleri değerlendirilmiş ve beş nöronlu mimari en uygun seçenek olarak raporlanmıştır.

Sekiz aylık eğitim verisiyle yapılan deneyde üç katlı çapraz doğrulama yaklaşımı kullanılmıştır.

### 5.2. Eğitim Süresinin Etkisi

Makale, eğitim için kullanılan veri süresinin model performansını nasıl etkilediğini incelemiştir.

Değerlendirilen eğitim süreleri:

- 24 saat
- 96 saat
- 10 gün
- 25 gün
- 50 gün
- 100 gün

Amaç, modelin farklı miktarlardaki saha verisiyle ne ölçüde başarılı kalibrasyon yapabildiğini değerlendirmektir.

### 5.3. Zamansal Performans

Çalışmada model performansının yalnızca başlangıçtaki başarısı değil, uzun süreli saha kullanımındaki değişimi de incelenmiştir.

Bu yaklaşım, sensör kalibrasyonunun zaman içerisinde bozulup bozulmadığını ve yeniden kalibrasyon gereksinimini değerlendirmek açısından önemlidir.

## 6. Deneysel Bulgular

### 6.1. Sekiz Aylık Eğitim Deneyi

Üç katlı çapraz doğrulama sonucunda bildirilen temel değerler:

| Metrik | Sonuç |
|:--|--:|
| MRE | 0,0069 |
| STD_RE | 0,0891 |
| MAE | 0,0337 µg/m³ |
| MSE | 0,000910 |
| SCC | 0,9998 |

Bu sonuçlar, makalenin kendi deney koşullarında benzen tahmininde yüksek bir uyum elde edildiğini göstermektedir.

### 6.2. Eğitim Süresine Göre Sonuçlar

| Eğitim süresi | MRE | STD_RE | MAE (µg/m³) | STD_AE | SCC |
|:--|--:|--:|--:|--:|--:|
| 24 saat | 0,50 | 1,07 | 5,09 | 5,63 | 0,4383 |
| 96 saat | 0,16 | 0,24 | 1,31 | 1,65 | 0,8849 |
| 10 gün | 0,020 | 0,11 | 0,13 | 0,25 | 0,9938 |
| 25 gün | 0,017 | 0,071 | 0,081 | 0,19 | 0,9986 |
| 50 gün | 0,012 | 0,057 | 0,050 | 0,19 | 0,9984 |
| 100 gün | 0,009 | 0,076 | 0,050 | 0,16 | 0,9995 |

Sonuçlar, kısa eğitim sürelerinin yetersiz kalabildiğini ve eğitim verisi süresi arttıkça model başarımının genel olarak iyileştiğini göstermektedir.

Bununla birlikte 25, 50 ve 100 günlük eğitim süreleri arasında bütün metrikler açısından sürekli ve aynı yönde bir iyileşme bulunmamaktadır.

Bu durum, yalnızca eğitim süresinin değil, veri dağılımının ve ölçüm döneminin de performans üzerinde etkili olabileceğini göstermektedir.

## 7. Zamansal Değişim ve Yeniden Kalibrasyon

Makale, uzun süreli kullanımda tahmin hatalarının değişebildiğini göstermektedir.

Yaklaşık 30–31 haftadan sonra ortalama mutlak hatada kötüleşme gözlenmiştir. Yazarlar bu durumu mevsimsel gaz karışımı değişimleri ve sensörlerin zaman içerisindeki değişimiyle ilişkilendirmektedir.

Çalışmada yaklaşık 34. haftada ikinci bir kalibrasyon gerçekleştirilmiştir. Bu işlemden sonraki dönemde hata ölçütlerinde genel iyileşme raporlanmış olsa da düşük benzen konsantrasyonlarında bazı sorunlar devam etmiştir.

Bu bulgular iki önemli noktaya işaret etmektedir:

1. Sensör kalibrasyon performansı zaman içerisinde değişebilir.
2. Başlangıçta başarılı olan bir model, farklı mevsimsel koşullarda aynı başarıyı koruyamayabilir.

Dolayısıyla model başarısının yalnızca rastgele ayrılmış test örnekleriyle değerlendirilmesi yeterli olmayabilir. Zamansal genellenebilirlik de incelenmelidir.

## 8. Makalenin Güçlü Yönleri

- Gerçek şehir ortamında toplanan ölçümlerin kullanılması
- Referans cihazla eş zamanlı ölçüm yapılması
- Yapay sinir ağlarının gaz sensörü kalibrasyonunda uygulanması
- Farklı eğitim sürelerinin karşılaştırılması
- Uzun dönemli performans değişiminin incelenmesi
- Yeniden kalibrasyon ihtiyacının değerlendirilmesi
- Birden fazla hata metriğinin kullanılması

Çalışmanın önemli katkısı, düşük maliyetli sensör kalibrasyonunu yalnızca kısa süreli bir tahmin problemi olarak değil, zaman içerisinde değişebilen bir saha problemi olarak ele almasıdır.

## 9. Sınırlılıklar ve Metodolojik Değerlendirme

Makalenin sonuçları değerlendirilirken aşağıdaki sınırlılıklar dikkate alınmalıdır:

### 9.1. Giriş Değişkenlerinin Açıklığı

Modelde kullanılan yedi giriş değişkeninin tamamı makalede ayrıntılı biçimde listelenmemiştir. Bu nedenle aynı giriş yapısını birebir yeniden oluşturmak mümkün olmayabilir.

### 9.2. Veri Ön İşleme Ayrıntıları

Eksik değer yönetimi, normalizasyon ve aykırı değer işlemleri yeterince ayrıntılı açıklanmamıştır.

### 9.3. Veri Bölme Yaklaşımı

Bazı deneylerde kalan örneklerin rastgele biçimde doğrulama ve test kümelerine ayrılması kullanılmıştır. Bu yaklaşım, zaman bağımlılığı bulunan ölçümlerde geleceğe yönelik performansı tek başına temsil etmeyebilir.

### 9.4. Model Karşılaştırması

Çalışma ağırlıklı olarak yapay sinir ağı mimarisi ve eğitim süresini incelemektedir. Yapay sinir ağının doğrusal regresyon veya farklı makine öğrenmesi yöntemlerine karşı üstünlüğünü kapsamlı biçimde kanıtlayan bir karşılaştırma sunmamaktadır.

### 9.5. Genellenebilirlik

Deneyler belirli bir cihaz ve ölçüm ortamında gerçekleştirilmiştir. Sonuçların farklı cihazlara, şehirlere veya çevresel koşullara doğrudan aktarılabileceği gösterilmemiştir.

## 10. Mevcut Proje Açısından Önemi

Bu makale, düşük maliyetli gaz sensörlerinin referans ölçümlere göre yapay sinir ağlarıyla kalibre edilmesi konusunda doğrudan ilgili bir bilimsel çalışma niteliğindedir.

Mevcut proje açısından öne çıkan araştırma çıkarımları şunlardır:

1. Sensör yanıtları ile referans gaz konsantrasyonları arasındaki ilişki doğrusal olmayan modellerle incelenebilir.
2. Gizli katman büyüklüğü model başarımını etkileyen önemli bir mimari parametredir.
3. Eğitim verisinin süresi ve çeşitliliği kalibrasyon performansını etkileyebilir.
4. Sensör yanıtları ve gaz karışımları zaman içerisinde değişebileceğinden zamansal değerlendirme önemlidir.
5. Yeniden kalibrasyon ihtiyacı deneysel olarak araştırılabilir.
6. Model başarısı birden fazla hata metriğiyle değerlendirilmelidir.

Bu çıkarımlar, proje kapsamında geliştirilecek deney tasarımının oluşturulmasına katkı sağlayacaktır. Ancak makaledeki en iyi mimari veya eğitim süresi doğrudan mevcut veri seti için en iyi seçenek olarak kabul edilmemelidir.

Mevcut veri setinde kullanılacak hedef değişken, giriş özellikleri ve deney düzeni ayrıca değerlendirilmelidir.

## 11. Kaynakça

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). On-field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical, 129*, 750–757.

https://doi.org/10.1016/j.snb.2007.09.060

---

**İnceleme sonucu:** Makale, gerçek ortamda gaz sensörü kalibrasyonu, yapay sinir ağı kullanımı ve uzun dönemli performans değerlendirmesi açısından önemli bir bilimsel temel sunmaktadır. Özellikle zamansal değişim ve yeniden kalibrasyon konusu, sensör tabanlı regresyon problemlerinde deney tasarımının yalnızca başlangıç performansına odaklanmaması gerektiğini göstermektedir.
