# DocSnap Desktop — Yapılacaklar Listesi (To-Do List)

**Proje:** DocSnap Desktop — Akıllı Belge, Fiş ve Ders Notu Tarayıcı  
**Mimari:** OpenCV 5 + NumPy + Pillow + PyMuPDF + FastAPI + Etkileşimli Stüdyo Masaüstü Arayüzü + Tesseract OCR

---

## Faz 1: Planlama ve Proje İskeleti
- [x] Çalışma ortamını ve kurulu kütüphaneleri doğrulamak (`cv2 5.0`, `numpy`, `pillow`, `pymupdf`, `reportlab`, `fastapi`, `uvicorn`, `pytest`, `Tesseract-OCR`)
- [x] `DocSnap_Desktop` modüler klasör yapısını ve yapılandırma dosyalarını (`requirements.txt`, `pytest.ini`, `config.py`, `models.py`) oluşturmak

## Faz 2: Görüntü İşleme Çekirdeği (OpenCV Core)
- [x] `image_utils.py`: Türkçe/Unicode yol güvenli okuma-yazma (`imdecode`/`imencode`), EXIF yön düzeltme ve önizleme ölçekleme yardımcıları
- [x] `corner_detector.py`: Çoklu stratejili akıllı 4 köşe belge sınır tespiti (`Canny`, morfolojik kapatma, dinamik eşikleme, ince kenar `subtle_canny`, skorlama, fallback ve saat yönü `TL, TR, BR, BL` sıralama)
- [x] `perspective.py`: Geometrik en-boy oranı hesaplama, `getPerspectiveTransform` / `warpPerspective` ile perspektif düzeltme ve `90°` döndürme
- [x] `filters.py`: Bölüm 3 ön işleme filtreleri ve ince ayar motoru (`magic_white`, `bw_print`, `contrast_boost`, `clean_gray`, `original`)

## Faz 3: PDF Dışa Aktarım, OCR ve Toplu İşleme Servisleri
- [x] `pdf_exporter.py`: `PyMuPDF` ile çok sayfalı PDF üretimi (`Orijinal`, `A4`, `Letter`, kenar boşluğu ve DPI/kalite kontrolü)
- [x] `ocr_engine.py`: Yerel `Tesseract-OCR` entegrasyonu (metin çıkarma, aranabilir PDF katmanı üretimi ve Fiş/Fatura alan ayrıştırıcı)
- [x] `session_store.py`: Çok sayfalı belge oturumu, köşe geçmişi (`Undo`), sayfa sıralama ve ayar güncelleme yönetimi
- [x] `batch_processor.py`: Klasör/çoklu dosya toplu işleme servisi ve canlı ilerleme takibi

## Faz 4: Backend API ve Profesyonel Masaüstü Arayüzü
- [x] `api/main.py` ve `api/routes.py`: FastAPI REST endpoint'leri
- [x] `static/index.html` & `static/css/styles.css`: Koyu temalı 3 panelli stüdyo arayüzü
- [x] `static/js/canvas_editor.js`: Sürüklenebilir 4 köşe editörü, `3x` büyüteç lupu ve bölünmüş Önce/Sonra karşılaştırma sürgüsü
- [x] `static/js/app.js`: Sürükle-bırak yükleme, sıralama, canlı parametreler, kısayollar, OCR/fiş paneli, webcam ve toplu PDF indirme
- [x] `launch_docsnap.py` & `Start_DocSnap.bat`: Windows Edge/Chrome `--app` masaüstü başlatıcı

## Faz 5: Doğrulama v1.0
- [x] `tests/`: v1.0 birim ve entegrasyon testlerini yazmak ve çalıştırmak (`13/13` geçti)
- [x] Gerçek örnek görseller (`kart.png`, `sudoku.jpg`) ve `README.md` dokümantasyonunu tamamlamak

## Faz 6: v2.0 Profesyonel İyileştirmeler & Mükemmelleştirme
- [x] **PDF İçeri Aktarma (`pdf_importer.py`):** Mevcut tarama/fotoğraf PDF dosyalarını sayfa sayfa yüksek çözünürlükle açıp temizleme kuyruğuna almak
- [x] **Otomatik İnce Hizalama (`deskew.py`):** Metin satırı eğikliğini (`-15°..+15°`) otomatik tespit edip düzeltmek
- [x] **Kağıt Beyazlatma v2 & Canlı Histogram (`filters.py`):** Yumuşak beyaz-nokta esnetme (saf beyaz kağıt zemini) + canlı RGB/Luminans histogram grafiği API'si ve stüdyo göstergesi
- [x] **Kalıcı Kullanıcı Ayarları (`settings_store.py`):** Son filtre, PDF boyutu, kenar boşluğu ve toplu işlem tercihlerini kullanıcı dizininde kalıcı saklamak
- [x] **Gelişmiş Fiş OCR & Toplu CSV Dışa Aktarım:** POS `*tutar` formatı desteği, tüm sayfalar için toplu OCR (`ocr-all`) ve Excel uyumlu `.csv` (UTF-8 BOM) harcama raporu üretmek
- [x] **Pro Stüdyo Arayüzü v2:** 8 noktalı (köşe + paralel kenar orta tutamaçlı) editör, `3x3` hizalama ızgarası, `Ctrl+V` panodan yapıştırma, sekmeli sağ denetçi (`Filtre & Histogram` | `OCR & Fiş` | `PDF & Rapor`), imleç odaklı zoom ve geliştirilmiş kamera seçici + `getUserMedia` yedek kamera desteği
- [x] **v2.0 Kapsamlı Test Paketi:** Tüm yeni modüller için birim ve entegrasyon testlerini çalıştırıp `README.md` dosyasını güncellemek
