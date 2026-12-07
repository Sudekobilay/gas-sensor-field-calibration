# CO, NO2 and NOx Urban Pollution Monitoring with On-Field Calibrated Electronic Nose by Automatic Bayesian Regularization (2009)

> **Yayın:** Sensors and Actuators B: Chemical, Volume 143, 2009, pp. 182–191  
> **Yazarlar:** De Vito ve arkadaşları  
> **DOI:** https://doi.org/10.1016/j.snb.2009.08.041  
> **Araştırma alanı:** Gaz sensörü kalibrasyonu, yapay sinir ağları, Bayesçi düzenlileştirme ve özellik seçimi  
> **İnceleme türü:** Bilimsel makale ve deneysel yöntem analizi

---

## İçindekiler

1. [Makalenin Künyesi ve Araştırma Amacı](#1-makalenin-künyesi-ve-araştırma-amacı)
2. [Problem Tanımı ve Bilimsel Gerekçe](#2-problem-tanımı-ve-bilimsel-gerekçe)
3. [Deneysel Sistem ve Veri Toplama](#3-deneysel-sistem-ve-veri-toplama)
4. [Yapay Sinir Ağı ve Düzenlileştirme Yöntemi](#4-yapay-sinir-ağı-ve-düzenlileştirme-yöntemi)
5. [Deneysel Tasarım](#5-deneysel-tasarım)
6. [Deneysel Bulgular](#6-deneysel-bulgular)
7. [Özellik Seçimi ve Sensör İlişkileri](#7-özellik-seçimi-ve-sensör-ilişkileri)
8. [Zamansal Performans ve Kalibrasyonun Sürdürülebilirliği](#8-zamansal-performans-ve-kalibrasyonun-sürdürülebilirliği)
9. [Makalenin Güçlü Yönleri](#9-makalenin-güçlü-yönleri)
10. [Sınırlılıklar ve Metodolojik Değerlendirme](#10-sınırlılıklar-ve-metodolojik-değerlendirme)
11. [Mevcut Proje Açısından Önemi](#11-mevcut-proje-açısından-önemi)
12. [Kaynakça](#12-kaynakça)

---

## 1. Makalenin Künyesi ve Araştırma Amacı

**Makale başlığı:** CO, NO2 and NOx urban pollution monitoring with on-field calibrated electronic nose by automatic Bayesian regularization

**Yazarlar:** De Vito ve arkadaşları

**Yayın:** Sensors and Actuators B: Chemical, 143 (2009), 182–191.

**DOI:** https://doi.org/10.1016/j.snb.2009.08.041

Makale, düşük maliyetli elektronik burun sistemlerinin gerçek şehir ortamında karbon monoksit (CO), azot dioksit (NO2) ve azot oksitler (NOx) konsantrasyonlarını tahmin etme performansını incelemektedir.

Çalışmanın temel amacı, metal oksit gaz sensörlerinin yanıtlarından yararlanarak referans ölçüm cihazlarının sağladığı gaz konsantrasyonlarını yapay sinir ağı ile tahmin etmek ve modelin saha koşullarındaki genellenebilirliğini değerlendirmektir.

2008 yılında aynı araştırma grubu tarafından yayımlanan benzen kalibrasyonu çalışmasının devamı niteliğindedir. Bu makalede farklı hedef gazlar, sensör özelliklerinin seçimi ve otomatik Bayesçi düzenlileştirme yaklaşımı daha ayrıntılı ele alınmaktadır.

## 2. Problem Tanımı ve Bilimsel Gerekçe

Geleneksel hava kalitesi izleme istasyonları yüksek maliyetli ve büyük boyutlu sistemlerdir. Bu nedenle şehir içindeki hava kirliliğinin mekânsal değişimini yeterli yoğunlukta izlemek zorlaşmaktadır.

Düşük maliyetli sensörler daha yoğun ölçüm ağı kurulmasına imkân verebilir. Ancak bu sensörler gerçek atmosfer koşullarında çeşitli sorunlarla karşılaşmaktadır:

- Gazlara karşı sınırlı seçicilik
- Birden fazla gazdan etkilenebilme
- Sıcaklık ve nem gibi çevresel koşullara duyarlılık
- Zaman içerisinde sensör yanıtının değişmesi
- Farklı gazların konsantrasyonları arasındaki ilişkilerin mevsimsel olarak değişebilmesi

Çalışmada saha kalibrasyonu yaklaşımı kullanılarak sensör yanıtları ile referans gaz konsantrasyonları arasında bir regresyon modeli oluşturulmaktadır.

Genel problem aşağıdaki şekilde ifade edilebilir:

\[
C_j=f(R_1,R_2,\ldots,R_n)
\]

Burada:

- \(C_j\): Tahmin edilmek istenen gazın referans konsantrasyonu
- \(R_i\): Sensörlerden elde edilen ölçüm yanıtları
- \(f\): Sensör yanıtlarından gaz konsantrasyonunu tahmin eden regresyon fonksiyonu

Makalenin önemli noktalarından biri, hedef gazı doğrudan ölçen sensörün tek başına yeterli olmayabileceği ve diğer sensörlerin yanıtlarının da tahmine katkı sağlayabileceğidir.

Bununla birlikte gazlar arasındaki korelasyonların mevsimsel veya çevresel koşullarla değişmesi, yalnızca korelasyonlara dayanan modellerin uzun dönemli başarımını olumsuz etkileyebilir.

## 3. Deneysel Sistem ve Veri Toplama

### 3.1. Elektronik Burun Sistemi

Çalışmada Pirelli Labs tarafından geliştirilen çoklu sensörlü elektronik burun sistemi kullanılmıştır.

Sistemin bildirilen özellikleri:

| Özellik | Açıklama |
|:--|:--|
| Sensör teknolojisi | Metal oksit tabanlı kemorezistif sensörler |
| Gaz sensörü sayısı | 5 |
| Ek çevresel sensörler | Sıcaklık ve bağıl nem |
| Örnekleme | 8 saniyelik ölçümler |
| Veri saklama | 72 saate kadar |
| Veri aktarımı | GPRS |
| Modelleme verisi | Saatlik ortalamalar |
| Sistem ağırlığı | 2,5 kg'dan az |

Gaz sensörleri CO, NOx, O3, NO2 ve NMHC ile ilişkili ölçümler sağlamaktadır. Sıcaklık ve bağıl nem de sistem tarafından ölçülmektedir.

### 3.2. Referans Ölçüm Sistemi

Elektronik burun, geleneksel hava kalitesi analizörünün bulunduğu noktada çalıştırılmıştır. Referans cihazın sağladığı gaz konsantrasyonları, yapay sinir ağının hedef değerleri olarak kullanılmıştır.

İncelenen referans gazlar:

- CO
- NMHC
- C6H6
- NOx
- NO2

NMHC analizörünün ölçüm sisteminde sekiz gün sonra arızalanması nedeniyle bu gaz için uzun süreli hedef ölçümü elde edilememiştir.

Bu durum, sensör yanıtlarının başka gazların tahmininde yardımcı özellik olarak kullanılabilmesi konusunu daha önemli hâle getirmiştir.

### 3.3. Ölçüm Ortamı ve Zaman Aralığı

Ölçümler İtalya'da yoğun trafik bulunan bir şehir merkezindeki ana cadde üzerinde gerçekleştirilmiştir.

Veri toplama dönemi Mart 2004 ile Nisan 2005 arasındadır.

Sensörlerden ve referans analizöründen alınan ölçümler saatlik ortalamalara dönüştürülerek değerlendirilmiştir.

## 4. Yapay Sinir Ağı ve Düzenlileştirme Yöntemi

### 4.1. Ağ Mimarisi

Çalışmada regresyon amacıyla ileri beslemeli, geri yayılımlı yapay sinir ağı kullanılmıştır.

Model, sensörlerin saatlik ortalama yanıtlarını giriş olarak alır ve referans ölçüm cihazının sağladığı gaz konsantrasyonunu tahmin eder.

Gizli katmanda hiperbolik tanjant aktivasyon fonksiyonu kullanılmıştır.

Makalenin farklı deneylerinde farklı gizli katman büyüklükleri denenmiştir. Ön deneyde 25 gizli nöron kullanılmış, eğitim süresi ve Bayesçi düzenlileştirme deneylerinde ise 5 gizli nöronlu mimari değerlendirilmiştir.

Bu mimariler farklı deneylere aittir; tek bir sabit mimari gibi yorumlanmamalıdır.

### 4.2. Levenberg–Marquardt Algoritması

Ağın eğitimi için Levenberg–Marquardt (LM) algoritması kullanılmıştır.

LM algoritması, ikinci derece optimizasyon yöntemlerinden yararlanarak ağ ağırlıklarının güncellenmesini sağlar.

Makaledeki uygulamada LM, hem erken durdurma hem de otomatik Bayesçi düzenlileştirme yaklaşımıyla birlikte değerlendirilmiştir.

### 4.3. Erken Durdurma

Erken durdurma yaklaşımında eğitim sürecindeki model performansı doğrulama verisi üzerinden izlenir.

Doğrulama hatası iyileşmeyi bıraktığında veya kötüleşmeye başladığında eğitim durdurulur.

Bu yaklaşımın amacı, modelin eğitim verisine aşırı uyum göstermesini engellemektir.

Makalenin ilk iki haftalık ön deneyinde kalan örneklerin %40'ı erken durdurma doğrulaması için rastgele ayrılmıştır.

### 4.4. Otomatik Bayesçi Düzenlileştirme

Makalenin temel yöntemsel katkılarından biri Automatic Bayesian Regularization (ABR) yaklaşımının kullanılmasıdır.

Bayesçi düzenlileştirme, modelin yalnızca eğitim hatasını azaltmasını değil, aynı zamanda gereksiz büyük ağırlıklardan kaçınmasını da hedefler.

Genel amaç fonksiyonu aşağıdaki şekilde ifade edilmektedir:

\[
F(w)=\beta E_D(w)+\alpha E_W(w)
\]

Burada:

- \(E_D(w)\): Eğitim verisi üzerindeki hata
- \(E_W(w)\): Ağ ağırlıklarının kareleri toplamı
- \(\alpha\): Ağırlık karmaşıklığını kontrol eden katsayı
- \(\beta\): Veri hatasının önemini belirleyen katsayı

Bu yaklaşımda \(\alpha\) ve \(\beta\) parametreleri Bayesçi çerçevede otomatik olarak güncellenir.

Böylece modelin eğitim hatası ile ağırlık karmaşıklığı arasında denge kurulması amaçlanır.

ABR yönteminin temel avantajı, düzenlileştirme miktarının tamamen manuel belirlenmesine duyulan ihtiyacı azaltmasıdır.

## 5. Deneysel Tasarım

Makale farklı soruları inceleyen birden fazla deney içermektedir. Bu deneylerin veri bölme yöntemleri ve mimarileri birbirinden farklıdır.

### 5.1. Ön Deney: İki Haftalık Eğitim

İlk deneyde ölçüm kampanyasının başlangıcından itibaren iki haftalık veri eğitim için kullanılmıştır.

Bu deneyin özellikleri:

| Parametre | Değer |
|:--|:--|
| Eğitim süresi | 2 hafta |
| Gizli nöron sayısı | 25 |
| Eğitim algoritması | Levenberg–Marquardt |
| Doğrulama | Kalan verinin %40'ı |
| Tekrarlanan eğitim | 20 |

CO, NOx ve NO2 için ayrı yapay sinir ağı modelleri eğitilmiştir.

Bu deneyin amacı, kısa bir saha kalibrasyonunun farklı gazlar üzerindeki başarımını değerlendirmektir.

### 5.2. Eğitim Süresinin Etkisi

İkinci deney grubunda otomatik Bayesçi düzenlileştirme kullanılmıştır.

Başlangıçta 5 gizli nöronlu ağ mimarisi değerlendirilmiş ve farklı sürelerdeki eğitim verilerinin etkisi incelenmiştir.

Bu deneylerde doğrulama kümesi kullanılmamış, belirlenen eğitim döneminden sonraki ölçümler test amacıyla değerlendirilmiştir.

Eğitim süreleri farklı deney düzenlerinde 12 saatten 1200 saate kadar değişmektedir.

### 5.3. Sabit Test Dönemi

Eğitim süresinin karşılaştırılmasını daha tutarlı hâle getirmek amacıyla bazı deneylerde bütün modeller aynı son altı aylık test dönemi üzerinde değerlendirilmiştir.

Böylece farklı eğitim sürelerinin sonuçları ortak bir test dönemi üzerinden karşılaştırılabilmiştir.

### 5.4. Zaman Serisi Çapraz Doğrulaması

Makalenin önemli deneylerinden biri zaman serisi çapraz doğrulamasıdır.

Bu yaklaşımda eğitim ve test dönemleri zamansal sıralamayı koruyacak şekilde oluşturulmuştur.

Her test dönemi, kendisinden önce gelen eğitim döneminin hemen ardından başlamaktadır.

Bu düzen, modelin geçmiş ölçümlerden öğrenerek sonraki zaman aralığındaki performansını değerlendirmeyi amaçlamaktadır.

Her deney eşleşmesi için 20 ayrı ağ eğitimi gerçekleştirilmiş ve hata ölçütleri karşılaştırılmıştır.

Makale, ölçüm hatalarının zamansal otokorelasyon gösterebildiğini dikkate alarak klasik bağımsız örneklem varsayımlarına dayanan belirsizlik değerlendirmelerinin her durumda uygun olmayabileceğini belirtmektedir.

## 6. Deneysel Bulgular

### 6.1. İki Haftalık Ön Deney

İki haftalık eğitim verisiyle elde edilen ortalama göreli hata sonuçları:

| Hedef gaz | MRE |
|:--|--:|
| NO2 | 0,26 |
| NOx | 0,42 |
| CO | 0,32 |

Ön deney sonuçları, üç gaz için elde edilen tahmin performansının benzen üzerine yapılan önceki çalışmadaki sonuçlardan daha düşük olduğunu göstermektedir.

Makale, özellikle düşük konsantrasyonlarda ve gece saatlerinde göreli hataların artabildiğini belirtmektedir.

### 6.2. CO İçin Eğitim Süresi Deneyi

Zaman serisi çapraz doğrulamasında CO için bildirilen MRE değerleri:

| Eğitim süresi | MRE |
|:--|--:|
| 12 saat | 0,55 |
| 24 saat | 0,46 |
| 48 saat | 0,42 |
| 72 saat | 0,42 |
| 96 saat | 0,39 |
| 240 saat | 0,34 |
| 360 saat | 0,32 |
| 600 saat | 0,30 |
| 700 saat | 0,30 |
| 900 saat | 0,29 |
| 1200 saat | 0,29 |

Sonuçlar, eğitim süresi arttıkça CO tahminindeki ortalama göreli hatanın genel olarak azaldığını göstermektedir.

Bununla birlikte 600 saatten sonra sağlanan iyileşme sınırlıdır.

Makale, bu deney koşullarında yaklaşık iki haftadan daha uzun eğitim süresinin performansa sağladığı ek katkının istatistiksel olarak anlamlı olmayabildiğini bildirmektedir.

Bu bulgu, iki haftanın her veri seti için evrensel olarak en iyi eğitim süresi olduğu anlamına gelmez.

### 6.3. CO İçin Özellik Seçimi Sonuçları

CO tahmininde farklı sensör kombinasyonları karşılaştırılmıştır.

| Kullanılan sensör grubu | MRE | MAE (mg/m³) |
|:--|--:|--:|
| CO + NMHC | 0,27 | 0,35 |
| Yalnızca CO | 0,38 | 0,72 |
| Tüm sensörler | 0,33 | 0,48 |
| CO + NOx + NO2 + O3 | 0,31 | 0,43 |

CO ve NMHC sensörlerinin birlikte kullanılması, bu deneyde en iyi sonucu vermiştir.

Bu sonuç, daha fazla sensör kullanmanın her zaman daha iyi tahmin performansı sağlamadığını göstermektedir.

### 6.4. NO2 İçin Özellik Seçimi

NO2 tahmininde bütün sensör yanıtlarının kullanıldığı model en iyi sonucu vermiştir.

| Sensör grubu | MRE |
|:--|--:|
| Tüm sensörler | 0,22 |
| NOx + NO2 | 0,37 |
| CO + NMHC + NO2 | 0,29 |

Sensör kombinasyonlarının performansı hedef gaz değişkenine göre farklılaşmaktadır.

Bu nedenle tek bir sensör grubunun bütün gazlar için en iyi seçenek olduğu varsayılmamalıdır.

## 7. Özellik Seçimi ve Sensör İlişkileri

Makalenin önemli sonuçlarından biri, her hedef gaz için aynı sensör özelliklerinin kullanılmasının uygun olmayabileceğidir.

CO tahmininde CO ve NMHC sensörlerinin birlikte kullanılması daha başarılı sonuç vermiştir.

Yazarlar bu durumu CO ile benzen arasındaki güçlü ilişki ve NMHC sensörünün ölçüm performansıyla açıklamaktadır.

Makale, CO ve benzen konsantrasyonları arasında korelasyon katsayısını 0,93 ve Spearman korelasyon katsayısını 0,86 olarak bildirmektedir.

Bu tür ilişkiler, hedef gazı doğrudan ölçen sensörün yetersiz olduğu durumlarda başka sensörlerden yararlanılmasına olanak sağlayabilir.

Ancak gazlar arasındaki korelasyonların çevresel koşullarla değişebilmesi, bu yaklaşımın uzun dönemli genellenebilirliğini sınırlandırabilir.

Bu nedenle sensör özelliklerinin seçimi yalnızca başlangıç dönemindeki korelasyonlara göre yapılmamalıdır.

## 8. Zamansal Performans ve Kalibrasyonun Sürdürülebilirliği

Makale, 10 günlük eğitim verisiyle oluşturulan modellerin performansını yaklaşık 55 haftalık dönem boyunca incelemiştir.

Haftalık ortalama mutlak hata değerlerinde zaman içerisinde değişimler gözlenmiştir.

Yaklaşık altı aydan sonra bazı hedef gazlarda hata artışı ortaya çıkmıştır.

Yazarlar bu durumu özellikle kış döneminde gaz konsantrasyonlarının dağılımının ve farklı gazlar arasındaki ilişkilerin değişmesiyle açıklamaktadır.

Bu sonuç, sensör yanıtları arasındaki ilişkilerin sabit kabul edilmesinin riskli olabileceğini göstermektedir.

Çalışmanın sonuçlarına göre:

- Sensör kalibrasyon performansı zaman içerisinde değişebilir.
- Mevsimsel gaz dağılımları model başarımını etkileyebilir.
- Farklı gazlardan elde edilen korelasyonlar her dönemde aynı kalmayabilir.
- Hedefe özgü sensör kombinasyonları bazı dönemlerde daha dayanıklı olabilir.
- Yeniden kalibrasyon gereksinimi uzun dönemli performansla birlikte değerlendirilmelidir.

## 9. Makalenin Güçlü Yönleri

- Gerçek şehir ortamından elde edilen ölçümlerin kullanılması
- Referans ölçüm cihazıyla eş zamanlı veri toplanması
- Birden fazla hedef gazın ayrı ayrı incelenmesi
- Levenberg–Marquardt algoritmasıyla Bayesçi düzenlileştirmenin birlikte kullanılması
- Otomatik düzenlileştirme yaklaşımının değerlendirilmesi
- Farklı sensör kombinasyonlarının karşılaştırılması
- Eğitim süresinin etkisinin araştırılması
- Zaman serisi çapraz doğrulamasının kullanılması
- Uzun dönemli performans değişiminin incelenmesi

Makalenin önemli katkılarından biri, sensör füzyonunun hedef gaza göre değişebileceğini ve fazla sayıda sensör kullanmanın her zaman en iyi sonucu vermediğini deneysel olarak göstermesidir.

## 10. Sınırlılıklar ve Metodolojik Değerlendirme

### 10.1. Veri Bölme ve Özellik Seçimi

Özellik seçimi deneylerinde aynı test döneminin farklı sensör kombinasyonlarını değerlendirmek için kullanıldığı bölümler bulunmaktadır.

Yazarlar da bu yaklaşımın gerçek operasyonel performansı değerlendirmek için ideal olmadığını belirtmektedir.

Daha güvenilir bir deney tasarımında özellik seçimi eğitim ve doğrulama verileri üzerinden yapılmalı, nihai test verisi model seçimi sürecinden bağımsız tutulmalıdır.

### 10.2. Veri ve Sensör Bağımlılığı

Gaz konsantrasyonları ve sensör yanıtları zaman içerisinde değişebilir. Bu nedenle ölçümlerin bağımsız olduğu varsayımı her zaman geçerli olmayabilir.

### 10.3. Genellenebilirlik

Deneyler belirli bir cihaz ve ölçüm ortamında gerçekleştirilmiştir. Sonuçların farklı şehirlerde, cihazlarda veya ölçüm dönemlerinde aynı şekilde elde edileceği gösterilmemiştir.

### 10.4. Hedef Gazlara Göre Performans Farklılığı

CO, NO2 ve NOx için elde edilen sonuçlar birbirinden farklıdır. Bu durum, model performansının yalnızca kullanılan YSA algoritmasına değil, hedef gazın ölçülebilirliğine ve sensör dizisinin özelliklerine de bağlı olduğunu göstermektedir.

## 11. Mevcut Proje Açısından Önemi

Bu makale, gaz sensörü kalibrasyonunda yapay sinir ağlarının kullanımının yanında düzenlileştirme, özellik seçimi ve zamansal değerlendirme konularını birlikte ele alması açısından önemlidir.

Mevcut proje için çıkarılabilecek temel bilimsel ilkeler şunlardır:

1. Sensör kombinasyonları hedef değişkene göre değerlendirilmelidir.
2. Daha fazla sensör kullanmak otomatik olarak daha iyi sonuç sağlamaz.
3. Düzenlileştirme, aşırı öğrenme riskini azaltmak için değerlendirilebilir.
4. Eğitim süresi ve veri çeşitliliği model performansını etkileyebilir.
5. Zamansal bağımlılık dikkate alınarak deney tasarımı yapılmalıdır.
6. Özellik seçimi nihai test verisinden bağımsız gerçekleştirilmelidir.
7. Uzun dönemli performans ve dağılım değişimleri ayrıca incelenmelidir.

Bu ilkeler, proje kapsamında oluşturulacak veri hazırlama ve deney altyapısının bilimsel gerekçelerini desteklemektedir.

Makalede kullanılan ABR yaklaşımı ve sensör kombinasyonları mevcut veri setine doğrudan aktarılacak kesin tercihler değildir. Bunların uygulanabilirliği, veri özellikleri ve deney tasarımı doğrultusunda ayrıca değerlendirilecektir.

## 12. Kaynakça

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2009). CO, NO2 and NOx urban pollution monitoring with on-field calibrated electronic nose by automatic Bayesian regularization. *Sensors and Actuators B: Chemical, 143*, 182–191.

https://doi.org/10.1016/j.snb.2009.08.041

---

**İnceleme sonucu:** Makale, gaz sensörü kalibrasyonunda yapay sinir ağı kullanımını otomatik Bayesçi düzenlileştirme, hedefe özgü özellik seçimi ve zamansal performans değerlendirmesiyle birleştirmektedir. Özellikle her hedef gaz için uygun sensör kombinasyonunun ayrı değerlendirilmesi ve özellik seçiminin nihai test verisinden bağımsız yapılması gerektiği yönündeki bulgular, deney tasarımı açısından önem taşımaktadır.
