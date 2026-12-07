# Düşük Maliyetli Gaz Sensörlerinin Yapay Sinir Ağları ile Saha Kalibrasyonu

## Projenin amacı ve kapsamı

Bu akademik dönem projesi, düşük maliyetli metal oksit gaz sensörlerinin saha yanıtlarından referans gaz analizörü ölçümlerini tahmin etme problemini incelemeyi amaçlar. Depo; veri yükleme ve doğrulama, kronolojik veri hazırlama, yalnızca eğitim verisinde fit edilen ön işleme, Linear Regression ve MLP model altyapısı, regresyon metrikleri ve değerlendirme araçlarını içerir. Bu yazılım altyapısı, tek başına bilimsel performans sonucu veya bir modelin üstünlüğü anlamına gelmez.

## Mevcut bilimsel durum

- Hedef gaz henüz kesinleşmedi.
- Deney protokolü henüz kesinleşmedi.
- Teknik altyapı tamamlanmış olsa da nihai bilimsel deney sonuçları henüz mevcut değil.
- Mevcut modeller ve metrikler bilimsel performans sonucu olarak yorumlanmamalı.

## Proje durumu

- [x] Veri yükleme ve doğrulama altyapısı
- [x] Kronolojik veri bölme ve ön işleme
- [x] Linear Regression ve MLP altyapısı
- [x] Regresyon metrikleri ve değerlendirme araçları
- [ ] Hedef gaz ve deney protokolünün kesinleştirilmesi
- [ ] Bilimsel deneylerin yürütülmesi
- [ ] Deney sonuçlarının raporlanması

## Veri seti ve atıf

Projede UCI Machine Learning Repository – Air Quality veri setinin `Veri_Seti/raw/AirQualityUCI.xlsx` dosyası kullanılır. Önerilen veri kümesi atfı: Saverio Vito (2008), *Air Quality* [Dataset], UCI Machine Learning Repository, DOI: [10.24432/C59K5F](https://doi.org/10.24432/C59K5F). Veri içindeki `-200` değeri eksik ölçüm sentinel’ıdır. Veri setinin resmî atıf ve lisans koşullarına uyulmalıdır.

## Python desteği

Projenin açık minimum destek sürümü **Python 3.12**'dir. Kaynak kodda kullanılan
`X | None` tür gösterimi Python 3.10 veya sonrasını gerektirse de 3.12, proje
için desteklenen ve kurulum yönergelerinde hedeflenen Python taban çizgisidir.
Bağımlılık alt sınırları da bu sürümde mevcut olan wheel ve paket desteği
dikkate alınarak seçilmiştir; karar yalnızca kurulu NumPy metadata'sına
dayanmamaktadır. Örneğin NumPy 1.26 Python 3.12 desteğini ekleyen sürümdür,
scikit-learn 1.3 Python 3.12'yi destekler ve Matplotlib 3.8.1 için CPython 3.12
Windows wheel'i yayımlanmıştır.

`pyproject.toml` içindeki `target-version = "py312"` Ruff'ın lint hedefidir;
tek başına Python çalışma zamanı desteğini belirlemez.

Kurulumdan önce [Python 3.12 veya üstünü](https://www.python.org/downloads/)
kurun. Bu yönergeler Windows PowerShell içindir.

## Kurulum

Proje kökünde, Python 3.12'yi özellikle seçerek sanal ortam oluşturup
etkinleştirin:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Python 3.13 kullanmak isterseniz aynı adımlardaki ilk komutu şu şekilde
değiştirin:

```powershell
py -3.13 -m venv .venv
```

Runtime bağımlılıklarını kurun:

```powershell
python -m pip install -r requirements.txt
```

Test ve lint araçlarıyla geliştirme ortamı kurmak için bunun yerine şu dosyayı
kullanın; bu dosya runtime bağımlılıklarını da içerir:

```powershell
python -m pip install -r requirements-dev.txt
```

### PyTorch CPU kurulumu

`requirements.txt`, PyTorch için genel bir sürüm aralığı tanımlar; belirli bir
CPU wheel kaynağını veya `2.15.0+cpu` kurulumunu garanti etmez. CPU-only
kurulum gerekiyorsa, işletim sistemi, pip, Python ve **CPU** seçeneklerini
belirterek komutu [resmi PyTorch kurulum sayfasından](https://pytorch.org/get-started/locally/)
üretin ve çalıştırın. Projenin mevcut ortamındaki `2.15.0+cpu` paketinin hangi
kaynak üzerinden kurulduğu mevcut metadata ile doğrulanamadığından, bu sürümün
başka bilgisayarda aynı şekilde kurulabileceği iddia edilmemektedir.

PyTorch CPU komutunu, `requirements.txt` kurulumundan sonra çalıştırın. Böylece
seçilen CPU wheel'i kurulumun son adımında uygulanır. Kurulumun CPU-only
olduğunu doğrulamak için:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

CPU-only build için `torch.version.cuda` değeri `None` olmalıdır. Tek başına
`torch.cuda.is_available()` sonucu CPU build kanıtı değildir: CUDA destekli bir
build de uygun GPU/sürücü bulunmadığında `False` döndürebilir.

## Testler

Proje testlerini sanal ortam Python'ı ile çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m pytest Testler -q
```

## Ruff kontrolü

Mevcut Ruff ayarlarını kullanarak proje kökünden lint kontrolü çalıştırın:

```powershell
.\.venv\Scripts\ruff.exe check .
```

`requirements-dev.txt`, runtime bağımlılıklarına ek olarak pytest ve Ruff'ı
kurar. `pytz`, uygulamanın runtime gereksinimi değildir; yalnızca pytz kaynaklı
saat dilimi reddetme testini etkinleştirmek için isteğe bağlı kurulabilir:

```powershell
python -m pip install pytz
```

## Bağımlılık aralıkları

`requirements.txt` yalnızca doğrudan runtime bağımlılıklarını listeler.
Sürüm aralıkları mevcut ortamın paket ana sürümleriyle uyumluluğu hedefler;
tüm transitif paketleri veya ortamın tamamını sabitlemez. PyTorch CPU wheel
seçimi ayrıca resmi kurulum yönergesinden yapılmalıdır.
