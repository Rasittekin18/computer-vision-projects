# 📐 SnapMeasure 3D (Ölç & Sığar mı?) — Tek Referanslı 2D & 3D Kamera Metrolojisi
### Single-Reference Perspective Metrology, 3D `solvePnP` Room Layout & Collision Analyzer (OpenCV + FastAPI + PWA)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B%20%2F%205.x-green?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![PWA](https://img.shields.io/badge/Frontend-Mobile%20PWA%20%2B%20WebRTC-purple)
![ArUco](https://img.shields.io/badge/Calibration-EXIF%20%2B%20ArUco%20DICT__4X4-orange)
![Pytest](https://img.shields.io/badge/Tests-10%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blueviolet)

<br/>

**Yanınızda mezura yokken cebinizdeki standart bir Kredi/Kimlik Kartını (`8.56 × 5.40 cm`), bir A4 Kağıdı (`29.7 × 21.0 cm`) ya da yazdırılabilir `15 × 15 cm` ArUco işaretçiyi ölçülecek yüzeyle aynı düzleme koyup fotoğraf çekerek santimetre hassasiyetinde uzunluk/eğim/alan ölçümü yapan, *"Bu valiz / dolap / kanepe buraya sığar mı, oda içinde diğer eşyalarla çakışmadan nasıl durur?"* sorusunu 2D ve 3D AR önizlemesiyle yanıtlayan tam kapsamlı bilgisayarlı görü ve PWA uygulaması.**

Developed by **[Raşit Tekin](https://github.com/Rasittekin18)**

</div>

---

## 📌 Problem ve Çözüm Yaklaşımı

Günlük hayatta ikinci el dolap/masa alırken, araç bagajına valiz yerleştirirken, duvara TV/tablo asarken veya eve yeni kanepe seçerken yanımızda mezura bulunmaz; *"Göz kararı burası yeter"* tahmini çoğu zaman birkaç santimetrelik hatalarla maliyetli sorunlara yol açar.

**SnapMeasure 3D**, harici hiçbir derinlik sensörü (LiDAR, ToF, stereo kamera) gerektirmeden yalnızca tek bir telefon kamerası ve klasik bilgisayarlı görü geometrisiyle iki katmanlı çözüm sunar:

1. **Düzlemsel 2D Metroloji (Çift Yönlü Homografi):** Eğik açıyla çekilmiş fotoğraflarda bile referans nesnenin 4 köşesinden $3 \times 3$ projektif dönüşüm matrisi ($H$ ve $H^{-1}$) kurarak görüntü düzlemini fiziksel santimetre uzayına projekte eder; iki nokta arası gerçek mesafe, yatay eğim açısı, çokgen alan ve 90° döndürme destekli AR *"Sığar mı?"* kutusu hesaplar.
2. **3D Oda Pozu ve Çoklu Mobilya Simülasyonu (`cv2.SOLVEPNP_IPPE`):** Zemindeki A4 / Kart / ArUco referansından kameranın yerden yüksekliğini ve bakış eğimini çözer; parametrik 3D mobilyaları (`Kanepe`, `L-Koltuk`, `Yatak`, `Masa`, `Gardırop`) oda duvarlarına otomatik yaslar veya kullanıcının sahnede sürükleyip döndürmesine izin vererek **eşya-eşya çarpışma** ve **`< 55 cm` dar yürüme geçidi** analizini canlı olarak üretir.

---

## 🔬 Bilgisayarlı Görü Boru Hattı ve Matematiksel Mimari

```text
[Girdi: Telefon Kamerası / Galeri / WebRTC 3x Stabilize Çekim / 2D-3D Demo]
                                    │
                                    ├──► [0. EXIF Odak Çıkarımı (exif_calib.py)]
                                    │     • IFD 0x8769 (35mm eq. / f_mm) -> f_px, FOV°
                                    │     • Lens profili önerisi (wide / standard / tele)
                                    ▼
[1. Çok Aşamalı Referans Tespiti (detector.py)]
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ • ArUco Modu (aruco_15): DICT_4X4_50 + CORNER_REFINE_SUBPIX (0.99 conf) │
 │ • Kart / A4 Modu (4 Tamamlayıcı Ön İşleme Haritası):                    │
 │   - bilateral_canny   (CLAHE 2.2 + Bilateral + Canny 20/65)            │
 │   - adaptive_thresh   (Koyu kartlar için ters adaptif eşikleme)        │
 │   - adaptive_bright   (Aydınlık oda zemini üzerinde beyaz A4 kağıt)     │
 │   - saturation_canny  (Açık masa üzerinde renkli kart doygunluk kenarı)│
 │ • Doğrulama & İnce Ayar: En-boy oranı + iç gradyan + 4 kenar boyunca    │
 │   Huber ağırlıklı (DIST_HUBER) yönlü gradyan çizgi kesişimi            │
 └─────────────────────────────────────────────────────────────────────────┘
                                    │ (TL, TR, BR, BL -> saat yönü sıralama)
        ┌───────────────────────────┴───────────────────────────┐
        ▼                                                       ▼
[2A. 2D Homografi & Zemin Bulucu]                    [2B. 3D Kamera Pozu & Çoklu Sahne]
 • H_img_to_world / H_world_to_img                   • cv2.SOLVEPNP_IPPE -> R, t, H_cam (cm)
 • auto-floor (floor_seg.py):                        • Parametrik 3D mobilya parçaları + global
   Lab renk + Canny bariyer -> Top-down metrik         Painter algoritması (derinlik sıralı yüzeyler)
   ızgara (4 cm/px) -> Histogram DP en büyük iç      • SAT konveks çokgen çarpışma testi +
   dikdörtgen -> Odaya perspektifli geri yansıtma      nokta-kenar mesafesi (< 55 cm dar geçit)
```

---

## ✨ Temel Özellikler

- **Sıfır Harici Donanım:** Sadece telefon kamerası (veya web tarayıcısı) ile çalışır; cebinizdeki kartı veya yazıcıdan çıkan tek A4 kağıdı kullanır.
- **EXIF Otomatik Odak Kalibrasyonu:** Yüklenen fotoğrafın 35 mm eşdeğer odak uzaklığını okuyarak geniş/standart/tele lens açısını otomatik tanır ve 3D perspektif derinliğini buna göre kalibre eder.
- **Yazdırılabilir ArUco Referans Sayfası (`15 × 15 cm`):** Geniş salonlar ve düşük ışıklı ortamlar için `/api/aruco-sheet` üzerinden birebir `15.0 × 15.0 cm` doğrulama cetvelli A4 baskı PNG'si indirilir.
- **Büyüteçli (`2.4×`) Dokunmatik İnce Ayar:** Parmağın altını kapatmadan köşeleri piksel hassasiyetinde düzeltmek için otomatik konumlanan canlı dairesel büyüteç.
- **Akıllı Otomatik Zemin Bulucu (`🪄 Zemini Bul`):** Referans çevresindeki zemini `Lab` renk homojenliği ve `Canny` duvar/süpürgelik kenarlarına göre kuş-bakışı tarayarak boş zemin alanını tek tıkla çıkarır.
- **Çoklu 3D Mobilya + Sahnede Canlı Sürükleme:**
  - `Kanepe`, `L-Koltuk`, `Yatak`, `Masa/Sehpa` ve `Gardırop/Kutu` modellerinden sahneye birden fazla eşya eklenebilir (`➕ Odaya Ekle`).
  - Seçili eşya parmak veya fare ile zemin düzlemi üzerinde doğrudan sürüklenebilir, `↺ -15° / ↻ +15° / ↻ 90°` butonlarıyla döndürülebilir.
  - Eşyalar birbirine girdiğinde **kırmızı çarpışma**, geçiş boşluğu `55 cm` altına indiğinde **sarı dar geçit** uyarısı verir.
- **WebRTC Canlı Kamera & Oda Kaydetme:** Tarayıcı içinden **3 kare ortalamalı stabilize çekim (`🎥 Canlı`)** yapar ve `localStorage` üzerinden ölçülü oda yerleşimlerini (**`💾 Odayı Kaydet` / `📂 Odalarım`**) saklar.
- **Kamerasız Anında Test:** **`✨ 2D Demo`** (25° perspektifli raf sahnesi) ve **`🛋️ 3D Oda Demo`** (zeminde A4 kağıtlı sentetik salon sahnesi) tek tıkla denenebilir.

---

## 🗂️ Klasör Yapısı

```text
SnapMeasure_3D/
├── app/
│   ├── cv/
│   │   ├── references.py   # ISO ID-1 kart (8.56×5.398), A4 (29.7×21), A5, ArUco 15×15, Özel
│   │   ├── detector.py     # Çok aşamalı OpenCV + ArUco tespiti ve Huber çizgi kesişimi alt-piksel iyileştirme
│   │   ├── geometry.py     # Çift yönlü Homografi (H / H⁻¹), mesafe, eğim, alan ve 2D "Sığar mı?" motoru
│   │   ├── exif_calib.py   # Pillow EXIF IFD (0x8769) 35mm odak -> piksel kalibrasyonu
│   │   ├── floor_seg.py    # Lab + Canny bariyer + Top-Down DP en büyük iç dikdörtgen zemin bulucu
│   │   ├── pose3d.py       # cv2.SOLVEPNP_IPPE kamera pozu, 3D mobilya modelleri, SAT çarpışma & geçit analizi
│   │   └── overlay.py      # 2D dışa aktarım, ArUco A4 baskı sayfası ve 2D/3D sentetik demo sahneler
│   ├── static/
│   │   ├── index.html      # Mobil öncelikli Türkçe PWA arayüzü + WebRTC / Odalarım modalları
│   │   ├── styles.css      # Yüksek kontrastlı koyu tema duyarlı tasarım
│   │   ├── app.js          # 2.4× büyüteç, homografi tabanlı 3D mobilya sürükleme & WebRTC stabilizasyon
│   │   ├── manifest.json   # PWA manifest ('Ana Ekrana Ekle')
│   │   ├── sw.js           # Service Worker
│   │   └── icon.svg        # Uygulama ikonu
│   ├── main.py             # FastAPI API uç noktaları ve statik sunumu
│   └── schemas.py          # Pydantic v2 istek/yanıt şemaları
├── tests/
│   └── test_metrology.py   # Homografi, EXIF, ArUco, Auto-Floor, 3D solvePnP & çarpışma/geçit testleri
└── requirements.txt
```

---

## 🔌 FastAPI Uç Noktaları

| Metod | Yol | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Sunucu durumu ve OpenCV sürüm kontrolü |
| `GET` | `/api/references` | Standart referans nesne boyut listesi |
| `GET` | `/api/aruco-sheet` | Yazdırılabilir A4 sayfa boyutunda `15×15 cm` ArUco `DICT_4X4_50` PNG indirir |
| `POST` | `/api/detect-reference` | Fotoğraftan 4 referans köşesini ve varsa EXIF kamera odak bilgisini çıkarır |
| `POST` | `/api/measure` | 2D segment uzunluk/açı, çokgen alan ve 2D *"Sığar mı?"* analizini hesaplar |
| `POST` | `/api/export-annotated` | Üzerinde ölçü ve AR kutusu çizili PNG çıktısı üretir |
| `POST` | `/api/auto-floor` | Referans etrafındaki boş oda zemin dörtgenini otomatik tahmin eder |
| `POST` | `/api/measure-3d` | Tekil 3D mobilya için kamera yüksekliği, otomatik duvar yaslama ve 3D projeksiyon döner |
| `POST` | `/api/measure-scene-3d` | Çoklu 3D mobilya, global derinlik sırası, SAT çarpışma ve `< 55 cm` dar geçit analizi döner |
| `GET` | `/api/demo-scene` / `/api/demo-room` | Hazır 2D raf ve 3D salon demo sahnelerini üretir |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Bağımlılıkları Yükleyin
```bash
cd SnapMeasure_3D
pip install -r requirements.txt
```

### 2. Sunucuyu Başlatın
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 3. Docker ile Tek Komutta Başlatın
```bash
docker compose up --build
```
*(Uygulama `http://127.0.0.1:8000` üzerinde ayağa kalkar.)*

### 3. Bilgisayardan ve Telefondan Kullanım
- **Bilgisayar:** Tarayıcıda `http://localhost:8000` adresini açın.
- **Telefon (PWA):** Bilgisayar ve telefon **aynı Wi-Fi** ağındayken bilgisayarın yerel IP'sini öğrenin (`ipconfig` -> örn. `192.168.1.42`) ve telefon tarayıcısından `http://192.168.1.42:8000` adresine girin; menüden **"Ana Ekrana Ekle"** ile uygulama gibi kullanabilirsiniz. *(Not: Tarayıcıların WebRTC canlı kamera akışı güvenlik politikası gereği `localhost` veya HTTPS üzerinde açılır; yerel HTTP IP üzerinden telefonun yerleşik **📷 Kamera** butonunu doğrudan kullanabilirsiniz.)*

> **Doğruluk İpucu:** Ölçüm yapmak istediğiniz yüzey veya oda zeminiyle referans kartı **aynı düzleme** koyun. Kamera açısı eğik olsa dahi Homografi ve `solvePnP` perspektifi otomatik düzeltir.

---

## 🧪 Otomatik Testler (`pytest`)

Projede perspektif doğruluğu, EXIF 35mm kalibrasyonu, ArUco baskı/tespit, otomatik zemin tahmini, `SOLVEPNP_IPPE` 3D kamera yüksekliği ve çoklu mobilya çarpışma/dar geçit senaryolarını kapsayan **10 otomatik test** yer alır:

```bash
cd SnapMeasure_3D
python -m pytest -v
```
Beklenen çıktı: `10 passed` (0 hata, 0 atlanan test).
