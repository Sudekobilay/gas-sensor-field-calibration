# AirQualityUCI Veri Setinin İncelenmesi

> **Proje alanı:** Düşük maliyetli gaz sensörlerinin yapay sinir ağları ile kalibrasyonu  
> **Çalışma aşaması:** Ön veri incelemesi  
> **Veri kaynağı:** AirQualityUCI  
> **Analiz durumu:** İlk veri denetimi tamamlandı

---

## İçindekiler

1. [Çalışmanın Amacı](#1-çalışmanın-amacı)
2. [Veri Setinin Genel Özellikleri](#2-veri-setinin-genel-özellikleri)
3. [Değişkenlerin İncelenmesi](#3-değişkenlerin-incelenmesi)
4. [Veri Kalitesi ve Eksik Değer Analizi](#4-veri-kalitesi-ve-eksik-değer-analizi)
5. [Referans Gaz Değişkenlerinin İstatistiksel Özeti](#5-referans-gaz-değişkenlerinin-istatistiksel-özeti)
6. [Veri Dosyalarının Karşılaştırılması](#6-veri-dosyalarının-karşılaştırılması)
7. [Modelleme Öncesi Veri Hazırlama İlkeleri](#7-modelleme-öncesi-veri-hazırlama-ilkeleri)
8. [Araştırma Açısından Değerlendirme](#8-araştırma-açısından-değerlendirme)
9. [Mevcut Durum ve Sonraki Aşama](#9-mevcut-durum-ve-sonraki-aşama)

---

## 1. Çalışmanın Amacı

Bu çalışmada, düşük maliyetli gaz sensörlerinin ölçüm yanıtlarından yararlanılarak referans gaz konsantrasyonlarının yapay sinir ağları aracılığıyla tahmin edilmesi problemi ele alınmaktadır.

Gaz sensörlerinin gerçek ortam koşullarındaki ölçümleri; diğer gazların varlığından, çevresel koşullardan ve sensör özelliklerinden etkilenebilmektedir. Bu nedenle sensör yanıtları ile referans gaz konsantrasyonları arasında doğrusal olmayan ilişkilerin modellenmesi önem taşımaktadır.

AirQualityUCI veri seti; referans gaz ölçümlerini, metal oksit sensör yanıtlarını ve çevresel değişkenleri birlikte içermesi nedeniyle bu problemin incelenmesine uygun bir araştırma kaynağı olarak değerlendirilmiştir.

Bu belgenin amacı, model geliştirmeye geçmeden önce veri setinin yapısını, değişkenlerini, eksik değerlerini ve modelleme açısından taşıdığı özellikleri sistematik biçimde ortaya koymaktır.

## 2. Veri Setinin Genel Özellikleri

İlk veri denetimi sonucunda belirlenen temel özellikler aşağıda sunulmuştur.

| Özellik | Değer |
|:--|--:|
| Gözlem sayısı | 9.357 |
| Değişken sayısı | 15 |
| İlk ölçüm | 10.03.2004 18:00 |
| Son ölçüm | 04.04.2005 14:00 |
| Ölçüm sıklığı | Saatlik |
| Zaman damgası tekrarı | Tespit edilmedi |
| Saatlik zaman boşluğu | Tespit edilmedi |

Veri seti yaklaşık bir yıllık ölçüm dönemini kapsamaktadır. Saatlik kayıt yapısı, gaz konsantrasyonlarının ve sensör yanıtlarının zamana bağlı değişimlerinin incelenmesine olanak sağlamaktadır.

**Veri bütünlüğü notu:** Zaman damgalarının sıralı ve düzenli olması, verinin bağımsız ve özdeş dağılımlı olduğu anlamına gelmez. Ardışık ölçümler arasında zamansal bağımlılık bulunabileceği modelleme ve veri bölme aşamalarında ayrıca dikkate alınmalıdır.

## 3. Değişkenlerin İncelenmesi

Veri setindeki 15 değişken, işlevlerine göre dört grupta değerlendirilmiştir.

### 3.1. Zaman Değişkenleri

| Değişken | Açıklama |
|:--|:--|
| `Date` | Ölçüm tarihi |
| `Time` | Ölçüm saati |

Tarih ve saat bilgileri, ölçümlerin kronolojik sıralamasının korunması ve zamana bağlı değişimlerin incelenmesi için kullanılacaktır.

### 3.2. Referans Gaz Ölçümleri

| Değişken | Açıklama |
|:--|:--|
| `CO(GT)` | Karbon monoksit referans ölçümü |
| `NMHC(GT)` | Metan dışı hidrokarbon referans ölçümü |
| `C6H6(GT)` | Benzen referans ölçümü |
| `NOx(GT)` | Azot oksitler referans ölçümü |
| `NO2(GT)` | Azot dioksit referans ölçümü |

`GT` ifadesi, değişkenlerin referans ölçüm cihazından elde edilen konsantrasyon değerlerini temsil ettiğini belirtmektedir.

### 3.3. Gaz Sensörü Yanıtları

| Değişken | Nominal ilişki |
|:--|:--|
| `PT08.S1(CO)` | CO |
| `PT08.S2(NMHC)` | NMHC |
| `PT08.S3(NOx)` | NOx |
| `PT08.S4(NO2)` | NO2 |
| `PT08.S5(O3)` | O3 |

Bu sütunlar metal oksit tabanlı gaz sensörlerinin yanıtlarını içermektedir. Değişken adlarındaki gaz ifadeleri sensörlerin nominal ilişkisini belirtir. Bu nedenle sensör yanıtları, referans gaz konsantrasyonlarıyla doğrudan eşdeğer kabul edilmemelidir.

Sensörlerin çapraz duyarlılık gösterebilmesi, birden fazla sensör yanıtının birlikte değerlendirilmesini önemli hâle getirmektedir.

### 3.4. Çevresel Değişkenler

| Değişken | Açıklama |
|:--|:--|
| `T` | Sıcaklık |
| `RH` | Bağıl nem |
| `AH` | Mutlak nem |

Sıcaklık ve nem koşulları sensör yanıtlarını etkileyebilecek çevresel faktörlerdir. Bu değişkenlerin model girdisi olarak kullanılması, hedef gaz ve sensör ilişkileri incelendikten sonra değerlendirilecektir.

## 4. Veri Kalitesi ve Eksik Değer Analizi

### 4.1. Eksik Değer Gösterimi

Veri setinde `-200` değeri eksik ölçümü temsil eden özel bir kod olarak kullanılmaktadır.

Bu değer gerçek bir gaz konsantrasyonu veya sensör ölçümü olarak değerlendirilmemelidir. Veri hazırlama sürecinde uygun eksik değer gösterimine dönüştürülmesi gerekmektedir.

### 4.2. Eksik Değer Sayıları

| Değişken | Eksik gözlem | Toplam gözleme oranı |
|:--|--:|--:|
| `CO(GT)` | 1.683 | %17,99 |
| `NMHC(GT)` | 8.443 | %90,23 |
| `C6H6(GT)` | 366 | %3,91 |
| `NOx(GT)` | 1.639 | %17,52 |
| `NO2(GT)` | 1.642 | %17,55 |
| `PT08.S1(CO)` | 366 | %3,91 |
| `PT08.S2(NMHC)` | 366 | %3,91 |
| `PT08.S3(NOx)` | 366 | %3,91 |
| `PT08.S4(NO2)` | 366 | %3,91 |
| `PT08.S5(O3)` | 366 | %3,91 |
| `T` | 366 | %3,91 |
| `RH` | 366 | %3,91 |
| `AH` | 366 | %3,91 |

*Oranlar 9.357 gözlem üzerinden hesaplanmıştır.*

Eksik değer miktarlarının değişkenlere göre önemli ölçüde farklılaştığı görülmektedir. Özellikle `NMHC(GT)` değişkenindeki yüksek eksiklik oranı, bu değişkenin hedef veya girdi olarak kullanılabilirliğini sınırlandırabilir.

Bununla birlikte eksik değer oranı tek başına bir değişkenin kullanılabilirliğine karar vermek için yeterli değildir. Eksikliklerin zamansal dağılımı ve diğer değişkenlerle ilişkisi de incelenmelidir.

### 4.3. Eksik Değer İşleme Yaklaşımı

Bu aşamada eksik değerler için kesin bir doldurma veya satır silme yöntemi seçilmemiştir.

Yöntem belirlenirken aşağıdaki ölçütler dikkate alınacaktır:

- Hedef değişkenin geçerli ölçüm sayısı
- Eksik değerlerin zaman içerisindeki dağılımı
- Eksik gözlemlerin diğer sensör değişkenleriyle ilişkisi
- Veri kaybı ve tahmin yanlılığı riski
- Eğitim ve test verileri arasında bilgi sızıntısı oluşma ihtimali

Eksik değer doldurma işlemi uygulanırsa, doldurma parametreleri yalnızca eğitim verisi kullanılarak öğrenilecektir. Böylece doğrulama ve test verilerinden eğitim sürecine bilgi aktarılması önlenecektir.

## 5. Referans Gaz Değişkenlerinin İstatistiksel Özeti

Referans gaz değişkenlerinin geçerli gözlemlerinden elde edilen temel istatistikler aşağıda verilmiştir.

| Değişken | Geçerli gözlem | Min. | Q1 | Medyan | Ortalama | Q3 | Maks. |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `CO(GT)` | 7.674 | 0,1 | 1,1 | 1,8 | 2,153 | 2,9 | 11,9 |
| `NMHC(GT)` | 914 | 7 | 67 | 150 | 218,812 | 297 | 1.189 |
| `C6H6(GT)` | 8.991 | 0,1 | 4,4 | 8,2 | 10,083 | 14 | 63,7 |
| `NOx(GT)` | 7.718 | 2 | 98 | 180 | 246,897 | 326 | 1.479 |
| `NO2(GT)` | 7.715 | 2 | 78 | 109 | 113,091 | 142 | 340 |

Bu istatistikler hedef değişkenlerin geçerli örnek sayıları ve dağılımları bakımından farklılık gösterdiğini ortaya koymaktadır.

Özellikle ortalama ile medyan arasındaki farklar ve maksimum değerler, bazı değişkenlerde sağa çarpık dağılım ve uç gözlem olasılığı bulunduğunu düşündürmektedir. Bu durum, yalnızca ortalama hata ölçütlerine dayalı değerlendirmelerin yetersiz kalabileceğine işaret etmektedir.

Modelleme aşamasında tahmin başarısı; uygun regresyon metrikleri, hata dağılımları ve gerçek-tahmin karşılaştırmalarıyla birlikte incelenmelidir.

## 6. Veri Dosyalarının Karşılaştırılması

İnceleme kapsamında `AirQualityUCI.csv` ve `AirQualityUCI.xlsx` dosyaları karşılaştırılmıştır.

Her iki dosya aynı temel gözlem kayıtlarını ve değişkenleri içermektedir. Bununla birlikte sayısal değerlerin saklanma hassasiyetleri birebir aynı değildir. CSV dosyasındaki bazı değerler yuvarlanmış biçimdedir.

XLSX dosyasındaki değerler CSV hassasiyetine yuvarlandığında kayıtların eşleştiği görülmüştür.

Bu nedenle proje çalışmalarında aşağıdaki kullanım düzeni benimsenmiştir:

| Dosya | Kullanım |
|:--|:--|
| `AirQualityUCI.xlsx` | Birincil çalışma veri kaynağı |
| `AirQualityUCI.csv` | Orijinal veri arşivinde yedek |

CSV dosyasında 9.357 gerçek kaydın ardından 114 boş satır ve tamamen boş iki sütun bulunmaktadır. XLSX dosyasında ise 9.357 kayıt ve 15 değişken yer almaktadır.

Aynı gözlemlerin iki ayrı veri kaynağı gibi kullanılması veya eğitim verisinin yapay biçimde çoğaltılması söz konusu olmayacaktır.

## 7. Modelleme Öncesi Veri Hazırlama İlkeleri

Bilimsel olarak güvenilir ve tekrarlanabilir sonuçlar elde edebilmek için veri hazırlama sürecinin kontrollü yürütülmesi gerekmektedir.

Bu kapsamda aşağıdaki ilkeler benimsenmiştir:

1. Ham veri dosyası değiştirilmeden korunacaktır.
2. Veri yükleme sonrasında gözlem ve değişken sayıları doğrulanacaktır.
3. Sütun adları ve veri tipleri kontrol edilecektir.
4. Tarih ve saat bilgileri birleştirilerek kronolojik sıralama doğrulanacaktır.
5. Yinelenen zaman damgaları kontrol edilecektir.
6. `-200` eksik değer kodu doğru biçimde tanınacaktır.
7. Eğitim, doğrulama ve test kümeleri ayrılmadan önce veri hazırlama stratejisi belirlenecektir.
8. Ölçeklendirme ve eksik değer doldurma gibi parametre öğrenen işlemler yalnızca eğitim verisi üzerinde gerçekleştirilecektir.
9. Veri bölme stratejisi, zaman bağımlılığını ve deneyin amacını dikkate alacaktır.
10. Uygulanan bütün dönüşümler ve deney ayarları tekrarlanabilir biçimde kaydedilecektir.

Özellikle saatlik ölçümlerde rastgele veri bölme, zamansal bağımlılığın göz ardı edilmesine ve değerlendirme sonuçlarının gerçeğinden daha iyimser görünmesine neden olabilir. Bu nedenle kronolojik değerlendirme seçenekleri deney tasarımı aşamasında ele alınacaktır.

## 8. Araştırma Açısından Değerlendirme

İlk veri incelemesi, veri setinin gaz sensörü kalibrasyonu problemini araştırmak için gerekli temel bileşenleri içerdiğini göstermektedir.

Bununla birlikte bilimsel açıdan güvenilir bir model geliştirmek için üç konu özellikle önem taşımaktadır.

### 8.1. Referans Ölçümlerin Güvenilirliği

Hedef gazın referans ölçümlerindeki eksiklik oranı, kullanılabilecek gözlem sayısını doğrudan etkileyecektir. Bu nedenle hedef seçimi yalnızca tahmin performansına göre yapılmamalıdır.

### 8.2. Sensörler Arası İlişkiler

Bir sensörün birden fazla gazdan etkilenebilmesi, sensör yanıtları arasında güçlü ilişkiler oluşturabilir. Bu ilişkiler modelin tahmin başarısını artırabileceği gibi, belirli koşullarda genellenebilirlik sorunlarına da yol açabilir.

Özellikle hedef değişken ile sensör girdileri arasındaki ilişkiler, özellik seçimi ve veri sızıntısı açısından ayrıca incelenmelidir.

### 8.3. Zamansal Genellenebilirlik

Veri setinin yaklaşık bir yıllık ölçüm dönemini kapsaması, mevsimsel ve zamana bağlı değişimlerin incelenmesine olanak sağlamaktadır.

Modelin yalnızca eğitim dönemindeki ölçümlerde değil, daha sonraki zaman aralıklarında da başarılı olup olmadığı değerlendirilmelidir.

Bu nedenle deney tasarımında zamansal genellenebilirlik önemli bir araştırma ölçütü olarak ele alınacaktır.

## 9. Mevcut Durum ve Sonraki Aşama

### 9.1. Tamamlanan İncelemeler

- [x] Veri boyutunun doğrulanması
- [x] Değişkenlerin gruplandırılması
- [x] `-200` eksik değer kodunun belirlenmesi
- [x] Eksik değer sayılarının incelenmesi
- [x] Referans gaz değişkenlerinin temel istatistiklerinin çıkarılması
- [x] CSV ve XLSX dosyalarının karşılaştırılması
- [x] Birincil çalışma veri kaynağının belirlenmesi

### 9.2. Henüz Kesinleştirilmemiş Konular

- Tahmin edilecek referans gaz değişkeni
- Model girdisi olarak kullanılacak sensör ve çevresel değişkenler
- Eksik değer işleme yöntemi
- Aykırı değer değerlendirme yöntemi
- Eğitim, doğrulama ve test bölme stratejisi
- Yapay sinir ağı mimarileri ve hiperparametreler
- Başarım değerlendirme ölçütleri

Bu kararlar literatür bulguları, veri özellikleri ve deneysel gereksinimler birlikte değerlendirilerek verilecektir.

### 9.3. Hedef Bağımsız Altyapı Çalışmaları

Tahmin hedefi henüz kesinleştirilmemiş olsa da aşağıdaki bileşenler bağımsız olarak geliştirilebilir:

- Veri yükleme modülü
- Veri yapısı ve tip kontrolü
- Zaman damgası doğrulaması
- Eksik değer tespiti
- Veri kalite raporlaması
- Tekrarlanabilir veri hazırlama altyapısı

Bu aşamada hedefe özgü satır eleme, özellik seçimi veya model eğitimi gerçekleştirilmeyecektir.

---

**Genel değerlendirme:** AirQualityUCI veri seti, düşük maliyetli gaz sensörlerinin referans ölçümlere göre kalibrasyonunu incelemek için uygun araştırma bileşenleri sunmaktadır. Ancak hedef değişkenin, özelliklerin ve deney düzeninin belirlenmesi öncesinde veri kalitesi ve zamansal yapı dikkatle değerlendirilmelidir.
