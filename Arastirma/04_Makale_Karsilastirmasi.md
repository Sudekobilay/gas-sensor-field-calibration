# Gaz Sensörü Kalibrasyonu Alanındaki 2008 ve 2009 Çalışmalarının Karşılaştırılması

> **Kapsam:** De Vito ve arkadaşlarının 2008 ve 2009 tarihli saha kalibrasyonu çalışmaları  
> **Amaç:** İki çalışmanın araştırma yaklaşımlarını, YSA yöntemlerini, deneysel sonuçlarını ve metodolojik sınırlılıklarını karşılaştırmak  
> **Karar durumu:** Ana referans makale ve hedef gaz henüz kesinleştirilmemiştir.

---

## İçindekiler

1. [Karşılaştırılan Çalışmalar](#1-karşılaştırılan-çalışmalar)
2. [Araştırma Amaçlarının Karşılaştırılması](#2-araştırma-amaçlarının-karşılaştırılması)
3. [Deneysel Sistem ve Veri Yapısı](#3-deneysel-sistem-ve-veri-yapısı)
4. [Yapay Sinir Ağı Yöntemlerinin Karşılaştırılması](#4-yapay-sinir-ağı-yöntemlerinin-karşılaştırılması)
5. [Deney Tasarımlarının Karşılaştırılması](#5-deney-tasarımlarının-karşılaştırılması)
6. [Bulguların Karşılaştırılması](#6-bulguların-karşılaştırılması)
7. [Bilimsel Güçlü Yönler ve Sınırlılıklar](#7-bilimsel-güçlü-yönler-ve-sınırlılıklar)
8. [AirQualityUCI Veri Setiyle İlişki](#8-airqualityuci-veri-setiyle-ilişki)
9. [Proje Tasarımına Yönelik Çıkarımlar](#9-proje-tasarımına-yönelik-çıkarımlar)
10. [Ön Değerlendirme](#10-ön-değerlendirme)
11. [Kaynakça](#11-kaynakça)

---

## 1. Karşılaştırılan Çalışmalar

Bu incelemede aynı araştırma grubu tarafından yayımlanan iki bilimsel çalışma ele alınmaktadır.

| Özellik | 2008 çalışması | 2009 çalışması |
|:--|:--|:--|
| Başlık | On-field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario | CO, NO2 and NOx urban pollution monitoring with on-field calibrated electronic nose by automatic Bayesian regularization |
| Yayın | Sensors and Actuators B: Chemical, 129, 750–757 | Sensors and Actuators B: Chemical, 143, 182–191 |
| Yayın yılı | 2008 | 2009 |
| Temel problem | Benzen konsantrasyonunun tahmini | CO, NO2 ve NOx konsantrasyonlarının tahmini |
| Temel yöntem | İleri beslemeli YSA regresyonu | İleri beslemeli YSA regresyonu ve otomatik Bayesçi düzenlileştirme |
| Öne çıkan araştırma konusu | Eğitim süresi ve uzun dönemli kalibrasyon performansı | Eğitim süresi, özellik seçimi ve düzenlileştirme |

**2008 makalesinin DOI bilgisi:** https://doi.org/10.1016/j.snb.2007.09.060

**2009 makalesinin DOI bilgisi:** https://doi.org/10.1016/j.snb.2009.08.041

İki çalışma aynı araştırma çizgisinin parçalarıdır. 2009 makalesi, 2008 yılında benzen tahmini üzerine yapılan çalışmada elde edilen deneyimlerden yararlanarak farklı hedef gazları ve modelleme yaklaşımlarını incelemektedir.

## 2. Araştırma Amaçlarının Karşılaştırılması

### 2.1. 2008 Çalışması

2008 çalışmasının temel amacı, düşük maliyetli metal oksit gaz sensörlerinden elde edilen ölçümlerle atmosferdeki benzen konsantrasyonunu tahmin etmektir.

Çalışmada, elektronik burun sisteminin referans ölçüm cihazıyla birlikte kullanılması ve yapay sinir ağı aracılığıyla sensör yanıtları ile benzen konsantrasyonu arasında regresyon ilişkisi kurulması incelenmiştir.

Öne çıkan araştırma sorusu, belirli bir eğitim süresinin ardından modelin uzun dönemli tahmin performansını ne ölçüde koruyabildiğidir.

### 2.2. 2009 Çalışması

2009 çalışması, saha kalibrasyonu yaklaşımını CO, NO2 ve NOx hedeflerine genişletmektedir.

Bunun yanında aşağıdaki konulara odaklanmaktadır:

- Eğitim süresinin tahmin performansına etkisi
- Otomatik Bayesçi düzenlileştirmenin kullanımı
- Hedef gaza göre uygun sensör kombinasyonlarının belirlenmesi
- Gazlar arasındaki korelasyonların tahmin performansına katkısı
- Uzun dönemli performans değişimleri

### 2.3. Temel Fark

2008 çalışması benzen tahmininde saha kalibrasyonu ve uzun dönemli performans üzerinde yoğunlaşırken, 2009 çalışması farklı gazlar için modelleme ve sensör özelliklerinin seçimi konularını daha kapsamlı biçimde ele almaktadır.

## 3. Deneysel Sistem ve Veri Yapısı

Her iki makalede de düşük maliyetli metal oksit sensörlerinden oluşan elektronik burun sistemi kullanılmıştır.

Çalışmalarda referans ölçüm cihazı ile elektronik burun aynı ölçüm ortamında çalıştırılmıştır. Referans cihazın gaz konsantrasyonları, YSA modellerinin hedef değerleri olarak kullanılmıştır.

| Karşılaştırma | 2008 | 2009 |
|:--|:--|:--|
| Ölçüm ortamı | Yoğun trafik bulunan şehir içi ortam | Yoğun trafik bulunan şehir içi ortam |
| Sensör sistemi | Metal oksit tabanlı elektronik burun | Metal oksit tabanlı elektronik burun |
| Veri toplama dönemi | Mart 2004 – Nisan 2005 | Mart 2004 – Nisan 2005 |
| Ölçüm çözünürlüğü | Saatlik ortalamalar | Saatlik ortalamalar |
| Referans ölçümü | Geleneksel hava kalitesi analizörü | Geleneksel hava kalitesi analizörü |
| Ana hedef | C6H6 | CO, NO2 ve NOx |

Makalelerde aynı araştırma grubunun aynı saha kalibrasyonu altyapısını kullandığı görülmektedir. Bununla birlikte her makalenin deney düzeni ve hedef gazları farklı olduğundan sonuçlar doğrudan aynı deneyin tekrarı gibi değerlendirilmemelidir.

## 4. Yapay Sinir Ağı Yöntemlerinin Karşılaştırılması

### 4.1. Ortak Yöntemsel Özellikler

Her iki çalışmada da regresyon problemi için ileri beslemeli, geri yayılımlı yapay sinir ağı kullanılmıştır.

Ortak özellikler:

- Sensör yanıtlarının giriş değişkeni olarak kullanılması
- Referans gaz konsantrasyonlarının hedef değişken olması
- Gizli katmanda hiperbolik tanjant aktivasyon fonksiyonu
- Sensör ölçümlerinden gaz konsantrasyonu tahmini
- Eğitim süresi ve model genellenebilirliğinin incelenmesi

### 4.2. Mimari ve Eğitim Yöntemleri

| Özellik | 2008 | 2009 |
|:--|:--|:--|
| Model | İleri beslemeli YSA | İleri beslemeli YSA |
| Gizli katman | 1 | 1 |
| Gizli nöron denemeleri | 3, 5, 15, 20 | Deneylere göre 5 ve 25 |
| Aktivasyon | Hiperbolik tanjant | Hiperbolik tanjant |
| Eğitim algoritması | RPROP ve LM | LM |
| Düzenlileştirme | Erken durdurma deneyleri | Erken durdurma ve otomatik Bayesçi düzenlileştirme |

2008 çalışmasında RPROP ve Levenberg–Marquardt algoritmaları farklı deney aşamalarında kullanılmıştır. Bu iki algoritmanın aynı deneyde doğrudan karşılaştırıldığı varsayılmamalıdır.

2009 çalışmasında ise Levenberg–Marquardt algoritması, özellikle otomatik Bayesçi düzenlileştirme ile birlikte değerlendirilmiştir.

### 4.3. Bayesçi Düzenlileştirmenin Önemi

2009 çalışmasının yöntemsel açıdan öne çıkan farkı, ağ ağırlıklarının karmaşıklığını da dikkate alan otomatik Bayesçi düzenlileştirme yaklaşımıdır.

Bu yaklaşım, eğitim hatasını azaltırken gereksiz büyük ağırlıkların oluşmasını da sınırlandırmayı amaçlar.

Böylece modelin eğitim verisine aşırı uyum göstermesinin önüne geçilmesi ve daha dengeli bir genelleme performansı elde edilmesi hedeflenir.

2008 çalışmasında ise mimari seçimi ve erken durdurma gibi yaklaşımlar ön plandadır.

## 5. Deney Tasarımlarının Karşılaştırılması

| Deneysel konu | 2008 çalışması | 2009 çalışması |
|:--|:--|:--|
| Eğitim süresi | 24 saatten 100 güne kadar farklı süreler | 12 saatten 1200 saate kadar farklı süreler |
| Mimari değerlendirmesi | Farklı gizli nöron sayıları | Ön deney ve ABR deneylerinde farklı nöron sayıları |
| Uzun dönemli test | Eğitim sonrasındaki dönemler | Eğitim sonrasındaki dönemler ve sabit test dönemi |
| Özellik seçimi | Sınırlı kapsamda | Ayrıntılı sensör kombinasyonu karşılaştırmaları |
| Zamansal değerlendirme | Uzun dönemli performans ve yeniden kalibrasyon | Zaman serisi çapraz doğrulaması ve uzun dönemli performans |
| Tekrarlı eğitim | Deney düzenine göre | Bazı deneylerde 20 tekrar |

### 5.1. Eğitim Süresi

2008 çalışmasında farklı eğitim sürelerinin benzen tahminine etkisi araştırılmıştır.

2009 çalışmasında ise farklı sürelerin CO ve NO2 tahminine etkisi birden fazla deney düzeninde incelenmiştir.

2009 makalesi, belirli bir veri toplama ortamında eğitim süresinin artmasının her zaman aynı ölçüde performans artışı sağlamadığını göstermektedir.

### 5.2. Zamansal Veri Bölme

2008 çalışmasında ilk sekiz aylık dönem eğitim için kullanılmış, sonraki örneklerin bir bölümü doğrulama ve test amacıyla değerlendirilmiştir. Bu deneyde kalan verilerin rastgele ayrıldığı belirtilmektedir.

2009 çalışmasında ise eğitim döneminden sonra gelen ölçümlerin test edildiği ve zaman sıralamasını koruyan çapraz doğrulama düzenlerinin kullanıldığı deneyler bulunmaktadır.

Bu ayrım önemlidir. Zamansal verilerde rastgele veri bölme, gelecekteki örneklerin geçmişteki örneklerle karışmasına yol açabilir. Bu nedenle zaman sıralamasını koruyan değerlendirme, gerçek kullanım koşullarını daha iyi temsil edebilir.

## 6. Bulguların Karşılaştırılması

### 6.1. 2008: Benzen Tahmini

2008 çalışmasında sekiz aylık eğitim verisiyle oluşturulan model için üç katlı çapraz doğrulama sonuçları aşağıdaki gibidir:

| Ölçüt | Bildirilen değer |
|:--|--:|
| MRE | 0,0069 |
| STD_RE | 0,0891 |
| MAE | 0,0337 µg/m³ |
| MSE | 0,000910 |
| SCC | 0,9998 |

Makale, benzen tahmininde yüksek korelasyon ve düşük hata değerleri bildirmektedir.

Bununla birlikte sonuçların belirli cihaz, ölçüm ortamı ve deney düzenine ait olduğu dikkate alınmalıdır.

### 6.2. 2009: CO, NO2 ve NOx Tahmini

2009 çalışmasının iki haftalık ön deneyinde bildirilen ortalama göreli hata değerleri:

| Hedef gaz | MRE |
|:--|--:|
| NO2 | 0,26 |
| NOx | 0,42 |
| CO | 0,32 |

Bu değerler, 2008 çalışmasındaki benzen tahmin sonuçlarından belirgin biçimde farklıdır.

Ancak hedef gazların ölçülebilirliği, sensör özellikleri ve deney tasarımları aynı olmadığından bu sonuçlar yalnızca YSA algoritmasının başarısı üzerinden yorumlanmamalıdır.

### 6.3. Sonuçların Birlikte Yorumlanması

İki çalışma, düşük maliyetli sensörlerden gaz konsantrasyonu tahmin edilebildiğini göstermektedir. Bununla birlikte tahmin başarımı hedef gazın özelliklerine ve sensör dizisinin ölçüm kapasitesine bağlıdır.

2008 çalışmasındaki yüksek benzen tahmin performansı, 2009 çalışmasında CO, NO2 ve NOx için aynı düzeyde elde edilmemiştir.

Bu durum, farklı hedef gazlar için aynı model yapısının ve sensör kombinasyonunun kullanılmasının uygun olmayabileceğini göstermektedir.

## 7. Bilimsel Güçlü Yönler ve Sınırlılıklar

### 7.1. 2008 Çalışmasının Güçlü Yönleri

- Benzen tahminine doğrudan odaklanması
- Uzun dönemli saha verisi kullanması
- Farklı eğitim sürelerini incelemesi
- Kalibrasyon performansındaki mevsimsel değişimleri değerlendirmesi
- Yeniden kalibrasyonun etkisini araştırması

### 7.2. 2008 Çalışmasının Sınırlılıkları

- Ön işleme adımlarının ayrıntılı biçimde açıklanmaması
- Giriş değişkenlerinin tam listesinin net olmaması
- Örnek sayısının açıkça bildirilmemesi
- Farklı cihaz ve konumlarda bağımsız doğrulamanın gösterilmemesi
- Diğer regresyon yöntemleriyle kapsamlı karşılaştırma yapılmaması

### 7.3. 2009 Çalışmasının Güçlü Yönleri

- Birden fazla hedef gazı incelemesi
- Otomatik Bayesçi düzenlileştirmeyi değerlendirmesi
- Hedefe özgü sensör kombinasyonlarını karşılaştırması
- Eğitim süresini farklı deney düzenleriyle incelemesi
- Zamansal performans değişimlerini ele alması
- Otokorelasyonun belirsizlik değerlendirmesine etkisini dikkate alması

### 7.4. 2009 Çalışmasının Sınırlılıkları

- Deneylerin belirli bir cihaz ve saha koşuluna bağlı olması
- Farklı hedef gazlarda performansın önemli ölçüde değişmesi
- Özellik seçimi deneylerinde aynı test döneminin seçim ve değerlendirme amacıyla kullanıldığı bölümlerin bulunması
- Bağımsız saha veya cihaz doğrulamasının gösterilmemesi
- Her deney için aynı ağ mimarisinin kullanılmaması

## 8. AirQualityUCI Veri Setiyle İlişki

Bu iki çalışma, AirQualityUCI veri setinin bilimsel bağlamını anlamak açısından önemlidir.

Veri seti, Mart 2004 ile Nisan 2005 arasında İtalya'da bir şehir ortamında toplanan saatlik hava kalitesi ölçümlerini içermektedir.

Veri setindeki referans gaz ölçümleri ve metal oksit sensör yanıtları, makalelerde incelenen saha kalibrasyonu probleminin veri yapısıyla ilişkilidir.

| Veri seti değişken grubu | Açıklama |
|:--|:--|
| Referans gaz ölçümleri | CO(GT), NMHC(GT), C6H6(GT), NOx(GT), NO2(GT) |
| Sensör yanıtları | PT08.S1(CO), PT08.S2(NMHC), PT08.S3(NOx), PT08.S4(NO2), PT08.S5(O3) |
| Çevresel değişkenler | T, RH, AH |
| Zaman bilgisi | Date ve Time |

Bu veri yapısı, sensör yanıtlarından referans gaz konsantrasyonu tahmin etmeye yönelik regresyon deneyleri gerçekleştirilmesine uygundur.

Bununla birlikte veri setindeki değişkenlerin eksiklik durumu ve ölçümler arasındaki ilişkiler hedef gaz seçilmeden önce incelenmelidir.

Özellikle hedef değişkenin güvenilir ölçüm sayısı, sensör yanıtlarıyla ilişkisi ve zamansal dağılımı değerlendirilmeden nihai model tasarımı belirlenmemelidir.

## 9. Proje Tasarımına Yönelik Çıkarımlar

İki makalenin birlikte değerlendirilmesi sonucunda aşağıdaki metodolojik ilkeler öne çıkmaktadır.

### 9.1. Hedef Değişkenin Veri Kalitesiyle Birlikte Değerlendirilmesi

Hedef gaz yalnızca makalelerdeki sonuçlara göre seçilmemelidir. Veri setindeki geçerli referans ölçüm sayısı, eksiklik oranı, dağılım ve sensör ilişkileri birlikte değerlendirilmelidir.

### 9.2. Sensör Özelliklerinin İncelenmesi

Her hedef gaz için sensör yanıtlarının katkısı ayrı değerlendirilmelidir. Tüm sensörleri kullanmak, en iyi performansı garanti etmez.

### 9.3. Model Karmaşıklığının Kontrol Edilmesi

2009 çalışmasındaki Bayesçi düzenlileştirme yaklaşımı, modelin aşırı öğrenmesini sınırlandırmak açısından incelenmeye değerdir.

Ancak kullanılacak düzenlileştirme yöntemi, deneysel karşılaştırmalar sonucunda belirlenmelidir.

### 9.4. Zamansal Veri Bölme

Saatlik ölçümler zamansal bağımlılık taşıyabileceğinden eğitim, doğrulama ve test kümelerinin oluşturulmasında zaman sıralaması dikkate alınmalıdır.

### 9.5. Bağımsız Test Kümesi

Model ve özellik seçimi sırasında nihai test verisi kullanılmamalıdır. Böylece test sonuçlarının model seçim sürecinden etkilenmesi önlenebilir.

### 9.6. Birden Fazla Başarı Ölçütü

Yalnızca korelasyon katsayısı veya tek bir hata ölçütü üzerinden karar verilmemelidir. MAE, RMSE, R² ve uygun olduğunda MRE gibi ölçütler birlikte değerlendirilmelidir.

## 10. Ön Değerlendirme

İki çalışma farklı açılardan güçlü bilimsel dayanaklar sunmaktadır.

- **2008 çalışması**, benzen tahmini, eğitim süresi ve yeniden kalibrasyon konularında doğrudan ilgili bir kaynaktır.
- **2009 çalışması**, farklı hedef gazlar, sensör özelliklerinin seçimi ve otomatik Bayesçi düzenlileştirme konularında daha kapsamlı yöntemsel tartışma sunmaktadır.

Bu nedenle yalnızca makale kapsamı açısından 2009 çalışması daha geniş bir yöntemsel çerçeve sunarken, 2008 çalışması benzen tahmini için daha doğrudan bir referanstır.

Ancak ana referans makalenin seçimi, proje hedef gazı ve öğretim elemanının değerlendirmesiyle birlikte yapılmalıdır.

**Bu aşamada hedef gaz, ana referans makale, ağ mimarisi veya nihai eğitim algoritması kesinleştirilmemiştir.**

## 11. Kaynakça

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). On-field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical, 129*, 750–757. https://doi.org/10.1016/j.snb.2007.09.060

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2009). CO, NO2 and NOx urban pollution monitoring with on-field calibrated electronic nose by automatic Bayesian regularization. *Sensors and Actuators B: Chemical, 143*, 182–191. https://doi.org/10.1016/j.snb.2009.08.041

---

**Karşılaştırma sonucu:** 2008 ve 2009 çalışmaları birlikte ele alındığında, gaz sensörü kalibrasyonunda hedef değişkenin, sensör kombinasyonlarının, model karmaşıklığının ve zamansal değerlendirme yönteminin birbirinden bağımsız düşünülemeyeceği görülmektedir. Bu nedenle sonraki aşamada veri setinin hedef değişkene bağlı özellikleri incelenmeli ve deney tasarımı bu bulgular doğrultusunda oluşturulmalıdır.
