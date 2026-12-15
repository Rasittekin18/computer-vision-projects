# 📄 DocSnap Desktop v2.0 — Akıllı Belge, Fiş ve Ders Notu Tarayıcı
### Classical OpenCV Perspective & Illumination Normalization Studio with FastAPI, PyMuPDF and Tesseract-OCR

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B%20%2F%205.x-green?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-PDF%20Import%20%26%20Export-orange)
![Tesseract](https://img.shields.io/badge/OCR-Tesseract%20(eng%2Ftur)-blueviolet)
![Pytest](https://img.shields.io/badge/Tests-20%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-purple)

<br/>

**Telefon veya webcam ile çekilmiş eğik, gölgeli ders notlarını, kitap sayfalarını, mevcut PDF belgelerini ve fiş/faturaları tek tıkla "tarayıcıdan çıkmış" net çok sayfalı (isteğe bağlı aranabilir OCR katmanlı) PDF'lere ve CSV harcama raporlarına dönüştüren tam kapsamlı masaüstü belge tarama stüdyosu.**

Developed by **[Raşit Tekin](https://github.com/Rasittekin18)**

</div>

---

## 📌 Proje Genel Bakışı

Günlük hayatta ders notlarını, kitap sayfalarını veya market/kasa fişlerini telefonla çektiğimizde iki büyük görsel problem oluşur: **perspektif bozulması (trapezoidal eğiklik)** ve **kağıt üzerindeki eşit olmayan el/telefon gölgeleri**.

**DocSnap Desktop**, klasik OpenCV görüntü işleme algoritmalarını modern bir 3 panelli masaüstü stüdyo arayüzüyle birleştirir:
- Edge / Chrome kurulu Windows sistemlerde adres çubuksuz **bağımsız masaüstü penceresi (`--app` modu)** olarak açılır ve pencere kapatıldığında arka plan sunucusunu otomatik sonlandırır.
- Görüntülerin yanı sıra **mevcut `.pdf` belgelerini** de sayfa sayfa yüksek çözünürlükle içeri aktarabilir (`200` DPI), panodan **`Ctrl+V` ile anında ekran görüntüsü/fotoğraf yapıştırabilir** veya yerel/tarayıcı kamerasından belge yakalayabilirsiniz.
- **8 noktalı (4 köşe + 4 kenar ortası)** etkileşimli editör, **`3x` yakınlaştırma büyüteci**, **`3x3` hizalama ızgarası** ve **Canlı Önce/Sonra bölünmüş perde** ile taramadan önce piksel hassasiyetinde kontrol sağlar.
- Tarama sonrası tek tıkla **çok sayfalı PDF**, **aranabilir OCR katmanlı PDF**, **ZIP PNG paketi**, tekli **PNG/JPG** veya POS fiş özetli **UTF-8 BOM `.csv` harcama raporu** üretir.

---

## 🔬 Görüntü İşleme Boru Hattı ve Teknik Mimari

```text
[Girdi: JPG / PNG / WebP / BMP / TIFF / Çok Sayfalı PDF / Pano (Ctrl+V) / Webcam]
                                       │
                                       ▼
          [1. Akıllı Belge Sınır Tespiti (corner_detector.py)]
   ┌────────────────────────────────────────────────────────────────────┐
   │ 6 Aday Harita Stratejisi + Kontur/Dışbükey Zarf Çokgen Skorlaması:  │
   │  • morph_canny      (Morfolojik kapatma + dinamik eşikli Canny)     │
   │  • bilateral_canny  (Dokulu masa zemininde kenar koruyucu Canny)    │
   │  • otsu_light/dark  (LAB L kanalı Otsu ikili eşikleme)              │
   │  • saturation_mask  (HSV doygunluk farkı — renkli zeminde kağıt)   │
   │  • subtle_canny     (Düşük kontrastlı açık zemin ince kenar harita)│
   └────────────────────────────────────────────────────────────────────┘
                                       │ (TL, TR, BR, BL saat yönü)
                                       ▼
          [2. Perspektif Düzeltme & İnce Hizalama (perspective.py + deskew.py)]
   • Doğal en-boy oranı: max_w = max(||TR-TL||, ||BR-BL||), max_h = max(||TR-BR||, ||BL-TL||)
   • cv2.getPerspectiveTransform + cv2.warpPerspective (INTER_CUBIC)
   • Deskew (-15°..+15°): AdaptiveThreshold -> Yatay Dilation -> HoughLinesP
     (OpenCV 4 & 5 uyumlu) + Yatay Projeksiyon Profili yedeği
                                       │
                                       ▼
          [3. Aydınlatma Normalizasyonu & Filtre Motoru (filters.py)]
   • _estimate_illumination_bg: Geniş eliptik dilation + Gauss bulanıklaştırma +
     0.35 * P92 kağıt tavan alt sınırı (katı siyah logo/damga içi oyulmasını önler)
   • cv2.divide(channel, bg, scale=255): BGR kanallarında gölge silme + renkli mürekkep koruma
   • _whiten_paper_highlights: HSV (S < 52, V > 195) yumuşak beyaz-nokta esnetme
   • compute_histogram_data: cv2.calcHist ile 64 dilimli RGB + Luma canlı histogram
                                       │
                                       ▼
          [4. Dışa Aktarım, Yerel OCR & Raporlama (pdf_exporter.py + ocr_engine.py)]
   • PyMuPDF (A4 / Letter / Orijinal, kenar boşluğu mm, JPEG kalite kontrolü)
   • Tesseract-OCR (eng / tur otomatik algılama, Aranabilir PDF katmanı)
   • POS Fiş Ayrıştırıcı (*tutar, KDV, tarih, işletme) -> UTF-8 BOM Excel CSV Raporu
```

---

## 🎨 Ön İşleme Modları ve Canlı İnce Ayar

| Mod ID | Arayüz Adı | Temel OpenCV Teknikleri | İdeal Kullanım Alanı |
| :--- | :--- | :--- | :--- |
| `magic_white` | **Belge Beyazlatma** | Bölme tabanlı gölge giderme + yumuşak LAB CLAHE (`%28` karışım) + HSV kağıt beyazlatma + Unsharp keskinleştirme | Gündelik renkli ders notları, renkli fosforlu vurgular, gölgeli kitap sayfaları |
| `bw_print` | **Siyah-Beyaz Baskı** | Aydınlatma normalizasyonu + `cv2.adaptiveThreshold` (Gaussian) + morfolojik kapatma & bağlı bileşenle `<= 2 px` leke temizliği | Faks/yazıcı çıktısı görünümü, keskin metinli fatura ve formlar |
| `contrast_boost` | **Kontrast Artırılmış** | Gölge giderme + güçlü LAB CLAHE (`clipLimit = 2.2 * contrast`) + kağıt beyazlatma | Silik kurşun kalem notları, düşük kontrastlı fotokopiler |
| `clean_gray` | **Temiz Gri Tarama** | Gri ton normalizasyonu + gürültü azaltma + LAB CLAHE (`1.8`) + beyazlatma | Sade, hafif ve düşük boyutlu monokrom taramalar |
| `original` | **Orijinal** | Yalnızca perspektif (+ opsiyonel deskew), parlaklık/kontrast ve keskinleştirme | Renklerin ve dokunun ham haliyle korunması gereken kimlik/kart/görseller |

**Canlı Sürgü Kontrolleri:** `Gölge Giderme` (`0.0–1.0`), `Kağıt Beyazlatma` (`0.0–1.0`), `Kontrast` (`0.5–2.4`), `Parlaklık` (`-50..+50`), `Keskinlik` (`0.0–1.8`), `Gürültü Azaltma` (`0–9`), artı Siyah-Beyaz moduna özel `Eşik Blok Boyutu`, `Eşik Sabiti (C)` ve `Morfolojik Küçük Leke Temizliği`.

---

## 🖥️ Pro Stüdyo Arayüzü ve Kısayollar

Arayüz üç ana alandan oluşur: sol **Sayfa Kuyruğu & Sıralama**, orta **8 Noktalı Tuval / Bölünmüş Karşılaştırma Sahnesi** ve sağda sekmeli denetçi (**`Düzen & Filtre`** | **`OCR & Fiş`** | **`PDF & Rapor`**).

### Temel Etkileşimler
- **4 Köşe + 4 Kenar Ortası Tutamacı:** Köşeleri bağımsız sürükleyerek eğriliği düzeltin veya kenar ortalarından tutarak ilgili iki köşeyi paralel kaydırın.
- **`3x` Büyüteç Lupu:** Köşe veya kenar tutamacını sürüklerken imleç altında otomatik olarak büyütülmüş piksel nişangahı açılır.
- **Bölünmüş Önce/Sonra Perdesi:** `Karşılaştırma` modunda düzeltilmiş ham görünüm ile filtrelenmiş sonucu sürüklenebilir perde ile kıyaslayın.
- **Canlı Webcam & Tarayıcı Yedeği:** OpenCV `VideoCapture` akışında gerçek zamanlı yeşil belge çerçeve vurgusu, kamera indeksi (`0–3`) + ayna modu seçimi; sunucu kamerası erişilemezse tarayıcı `getUserMedia` yedek akışı otomatik sunulur.
- **Kalıcı Kullanıcı Ayarları:** Varsayılan filtre modu, PDF sayfa boyutu, kenar boşluğu, JPEG kalitesi, aranabilir OCR tercihi ve son toplu klasör yolu yerel kullanıcı dizininde (`settings.json`) saklanır.

### Klavye Kısayolları

| Kısayol | İşlem |
| :--- | :--- |
| `Ctrl + O` | Belge görseli veya `.pdf` ekle |
| `Ctrl + V` | Panodaki görseli / ekran görüntüsünü anında kuyruğa yapıştır |
| `Ctrl + S` | Çok sayfalı PDF oluştur ve indir |
| `Ctrl + Z` | Son köşe değişikliğini geri al |
| `Space` | Seçili sayfada otomatik köşe tespitini yeniden çalıştır |
| `R` | Seçili sayfayı saat yönünde `90°` döndür |
| `Yukarı / Aşağı Ok` | Sayfa kuyruğunda önceki / sonraki belgeye geç |
| `Shift + Sürükle` | Köşe veya kenar tutamacını hassas adımlarla (`%35` hız) konumlandır |
| `Fare Tekerleği` | İmleç konumuna odaklı yakınlaştırma / uzaklaştırma |
| `Çift Tıkla` | Tuval zoom ve kaydırmayı sıfırla |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/Rasittekin18/computer-vision-projects.git
cd computer-vision-projects/DocSnap_Desktop
```

### 2. Sanal Ortam ve Bağımlılıkları Yükleyin
```bash
# Windows
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Uygulamayı Başlatın
- **Windows Tek Tıkla Başlatma:** `Start_DocSnap.bat` dosyasına çift tıklayın.
- **Masaüstü Uygulama Modu (Edge / Chrome `--app`):**
  ```bash
  python launch_docsnap.py
  ```
- **Tarayıcı Modu (Başsız Sunucu):**
  ```bash
  python launch_docsnap.py --no-browser --port 8765
  ```
  Ardından tarayıcınızdan `http://127.0.0.1:8765` adresini açın.
- **Docker ile Tek Komutta Başlatma (Tesseract `eng` + `tur` dahil):**
  ```bash
  docker compose up --build
  ```
  Ardından `http://127.0.0.1:8765` adresinden stüdyoya erişebilirsiniz.

*(Alternatif paket girişi: `python -m docsnap`)*

### 4. OCR & Türkçe Dil Desteği (İsteğe Bağlı)
DocSnap Desktop sistemdeki **`Tesseract-OCR`** kurulumunu (`PATH` ve Windows standart kurulum yolları üzerinden) otomatik tanır. Yalnızca `eng` paketi yüklü ortamlarda bile tam OCR ve fiş tutar ayrıştırma çalışır; Türkçe karakter doğruluğunu artırmak için Tesseract `tessdata` klasörüne `tur.traineddata` eklemeniz yeterlidir (`eng+tur` veya `tur` otomatik seçilir).

---

## 🔌 REST API Özeti

| Yöntem | Uç Nokta | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Sunucu sürümü (`2.0.0`), OCR yetenekleri, preset ve kullanıcı ayarları |
| `GET / PUT` | `/api/settings` | Kalıcı kullanıcı tercihlerini oku veya güncelle |
| `POST` | `/api/pages/upload` | Görsel ve çok sayfalı `.pdf` dosyalarını kuyruğa yükle |
| `POST` | `/api/pages/import-local-folder` | Yerel klasördeki görsel ve PDF'leri kuyruğa ekle |
| `PUT` | `/api/pages/{page_id}` | Köşe noktalarını veya canlı filtre parametrelerini güncelle |
| `POST` | `/api/pages/{page_id}/deskew` | `HoughLinesP` / projeksiyon profili ile otomatik satır hizalama uygula |
| `POST` | `/api/pages/{page_id}/duplicate` | Seçili sayfayı bağımsız kopya olarak çoğalt |
| `GET` | `/api/pages/{page_id}/histogram` | Seçili sayfanın `64` dilimli RGB ve Luma histogramını döndür |
| `GET` | `/api/pages/{page_id}/download` | İşlenmiş sayfayı tekli `.png` veya `.jpg` olarak indir (`?fmt=jpg`) |
| `POST` | `/api/pages/{page_id}/ocr` & `/api/pages/ocr-all` | Tek sayfa veya tüm kuyruk için metin + fiş alanı çıkarımı |
| `POST` | `/api/export/pdf` & `/api/export/zip` | Çok sayfalı (veya aranabilir OCR'lı) PDF ya da PNG ZIP arşivi üret |
| `POST` | `/api/export/receipts-csv` | Tüm sayfaların fiş & OCR özetini Excel uyumlu UTF-8 BOM `.csv` indir |
| `POST / GET` | `/api/batch/start` & `/api/batch/{job_id}` | Yerel klasör için arka plan toplu tarama görevi başlat ve izle |
| `GET / POST` | `/api/webcam/stream`, `/capture`, `/stop` | Canlı OpenCV MJPEG kamera akışı ve yüksek çözünürlüklü yakalama |

---

## 🧪 Test Paketini Çalıştırma

Proje; köşe tespiti, perspektif düzeltme, gölge/aydınlatma filtreleri, PDF içe/dışa aktarım, deskew işaret doğruluğu, POS fiş ayrıştırıcı, kalıcı ayarlar ve FastAPI uçtan uca akışlarını doğrulayan **20 otomatik test** içerir:

```bash
cd DocSnap_Desktop
python -m pytest -v
```

Test dosyaları:
- `tests/test_corner_and_perspective.py` — 4 köşe tespiti, saat yönü sıralama, perspektif dönüşüm ve `90°` döndürme
- `tests/test_filters_and_utils.py` — Unicode yol I/O, gölge temizleme, katı koyu alan koruması, `bw_print` & `contrast_boost`
- `tests/test_pdf_and_ocr.py` — Çok sayfalı PDF üretimi, A4/Letter yatay-dikey yönelim, fiş alan ayrıştırma ve gerçek Tesseract OCR
- `tests/test_api_integration.py` — Uçtan uca REST oturumu, geri alma (`Undo`), sıralama, PDF/ZIP ve toplu klasör işleme
- `tests/test_v2_enhancements.py` — PDF içe aktarma, `+5°/-5°` deskew işaret/kalıntı doğrulaması, kağıt beyazlatma, `64` dilim histogram, POS `*tutar` + UTF-8 BOM CSV ve v2 API uçları

---

## 📁 Proje Dosya Yapısı

```text
DocSnap_Desktop/
├── docsnap/
│   ├── __init__.py               # Paket sürümü (2.0.0)
│   ├── __main__.py               # `python -m docsnap` giriş noktası
│   ├── config.py                 # Sabitler, desteklenen uzantılar, Tesseract bulucu ve presetler
│   ├── models.py                 # Pydantic veri modelleri (FilterParams, PageInfo, UserSettings vb.)
│   ├── core/
│   │   ├── corner_detector.py    # 6 stratejili akıllı belge sınırı ve 4 köşe tespiti
│   │   ├── perspective.py        # warpPerspective ve eşzamanlı 90° köşe döndürme
│   │   ├── deskew.py             # HoughLinesP + projeksiyon profili ince hizalama
│   │   ├── filters.py            # Gölge normalizasyonu, kağıt beyazlatma, 5 filtre ve histogram
│   │   ├── image_utils.py        # Türkçe yol güvenli OpenCV I/O ve EXIF yön düzeltme
│   │   ├── pdf_importer.py       # PyMuPDF ile mevcut PDF'leri sayfa sayfa PNG'ye çıkarma
│   │   ├── pdf_exporter.py       # Çok sayfalı / aranabilir OCR PDF üreticisi
│   │   └── ocr_engine.py         # Tesseract OCR, POS fiş ayrıştırıcı ve UTF-8 BOM CSV üretici
│   ├── services/
│   │   ├── session_store.py      # Çok sayfalı oturum, undo geçmişi ve render ön belleği
│   │   ├── batch_processor.py    # Çok iş parçacıklı toplu klasör tarama motoru
│   │   └── settings_store.py     # JSON tabanlı kalıcı kullanıcı ayarları deposu
│   ├── api/
│   │   ├── main.py               # FastAPI uygulama fabrikası ve yaşam döngüsü
│   │   └── routes.py             # REST uç noktaları ve WebcamManager
│   └── static/
│       ├── index.html            # 3 panelli sekmeli masaüstü stüdyo arayüzü
│       ├── css/styles.css        # Koyu tema stüdyo stilleri
│       └── js/
│           ├── canvas_editor.js  # 8 noktalı editör, 3x büyüteç, 3x3 ızgara ve zoom/pan
│           └── app.js            # Uygulama durumu, API istemcisi, histogram çizimi ve kısayollar
├── tests/                        # Birim ve FastAPI entegrasyon test paketi (20 test)
├── launch_docsnap.py             # Otomatik portlu FastAPI + Edge/Chrome --app başlatıcısı
├── Start_DocSnap.bat             # Windows hızlı başlatıcı
├── pytest.ini
├── requirements.txt
├── TODO.md                       # Geliştirme aşamaları ve tamamlanan v2.0 kontrol listesi
└── README.md
```

---

## 🛠️ Kullanılan Teknolojiler

- **Dil:** Python 3.10+
- **Görüntü İşleme:** OpenCV (`Canny`, `findContours`, `approxPolyDP`, `minAreaRect`, `getPerspectiveTransform`, `warpPerspective`, `adaptiveThreshold`, `HoughLinesP`, `CLAHE`, `calcHist`), NumPy, Pillow
- **PDF & OCR:** PyMuPDF (`fitz`), Tesseract-OCR (`eng` / `tur`)
- **Backend & Arayüz:** FastAPI, Uvicorn, Pydantic, HTML5 Canvas, Vanilla JavaScript & CSS
- **Test:** Pytest, FastAPI TestClient (`httpx`)

---

## 👤 Yazar

**Raşit Tekin**  
- GitHub: [@Rasittekin18](https://github.com/Rasittekin18)  
- E-posta: [rasittekin18@gmail.com](mailto:rasittekin18@gmail.com)  
- Konum: İstanbul, Türkiye
