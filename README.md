# 👁️ Computer Vision & OpenCV Project Hub

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x%2F5.x-green?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Google-orange?logo=google&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Studio-009688?logo=fastapi&logoColor=white)
![PWA](https://img.shields.io/badge/PWA-WebRTC%20%2B%20Canvas-blueviolet)
![Streamlit](https://img.shields.io/badge/Streamlit-1.62-red?logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-yellow?logo=yolo&logoColor=white)
[![CI](https://github.com/Rasittekin18/computer-vision-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/Rasittekin18/computer-vision-projects/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/License-MIT-purple)
![Maintained](https://img.shields.io/badge/Status-Active-brightgreen)

<br/>

**A comprehensive, production-oriented monorepo showcasing 15 real-world Computer Vision, Deep Learning, and OpenCV applications.**  
Developed by **[Raşit Tekin](https://github.com/Rasittekin18)**.

[Proje Listesi](#-projeler-ve-modüller) • [Kurulum & Çalıştırma](#-kurulum-ve-genel-kullanım) • [Teknolojiler](#-kullanılan-teknolojiler) • [İletişim](#-yazar)

</div>

---

## 📌 Genel Bakış (Overview)

Bu repo; sürücü güvenliğinden akıllı otopark sistemlerine, MediaPipe tabanlı biyometrik ve iskelet takibinden YOLOv8 nesne tespitine, **PyTorch Autoencoder tabanlı ergonomi asistanından**, **OpenCV + FastAPI + Tesseract-OCR destekli belge tarama stüdyosuna (DocSnap Desktop)** ve **tek referanslı 2D/3D kamera metrolojisi & oda mobilya yerleştiricisine (SnapMeasure 3D)** kadar **15 farklı bilgisayarlı görü ve derin öğrenme projesini** tek bir düzenli çatı altında bir araya getirir.

Her proje kendi alt dizininde bağımsız çalışabilir halde korunmuştur; kendi kaynak kodlarını, modellerini, veri setlerini ve özel dokümantasyonunu içerir.

---

## 📂 Projeler ve Modüller

| # | Proje Adı | Açıklama | Anahtar Teknolojiler | Klasör Linki |
| :-: | :--- | :--- | :--- | :-: |
| 01 | **Driver Drowsiness Detection** | Sürücünün göz kırpma ve kapanma oranını (EAR) analiz ederek yorgunluk/uyuklama anında sesli ve görsel alarm üreten gerçek zamanlı güvenlik sistemi. | OpenCV, MediaPipe / Dlib, SciPy | [`/driver-drowsiness-detection`](./driver-drowsiness-detection) |
| 02 | **Road Lane Tracking System** | Otonom sürüş için kamera görüntüsünden yol şerit çizgilerini tespit eden ve takip eden görüntü işleme boru hattı. | OpenCV, Canny Edge, Hough Transform | [`/road-lane-tracking-system`](./road-lane-tracking-system) |
| 03 | **Parking Space Detection** | Otopark kamera akışlarında park alanlarının doluluk/boşluk durumunu piksel yoğunluğu ve eşikleme ile gerçek zamanlı tespit eden akıllı sistem. | OpenCV, Adaptive Thresholding, NumPy | [`/parking-space-detection`](./parking-space-detection) |
| 04 | **3D Face Landmark Detection** | Yüz üzerinde 468 adet üç boyutlu referans noktasını yüksek FPS ile tespit eden yüz geometrisi analizi. | MediaPipe Face Mesh, OpenCV | [`/3d-face-landmark-detection`](./3d-face-landmark-detection) |
| 05 | **Facial Detection** | Yüz sınır kutusu tespiti ve yüz özelliklerinin gerçek zamanlı video akışında izlenmesi. | OpenCV Haar Cascades / MediaPipe | [`/facial-detection`](./facial-detection) |
| 06 | **Human Pose Tracking System** | İnsan vücudundaki eklem noktalarını ve duruş pozisyonunu 33 anahtar nokta üzerinden izleyen iskelet takip sistemi. | MediaPipe Pose, OpenCV | [`/human-pose-tracking-system`](./human-pose-tracking-system) |
| 07 | **AI Personal Workout Trainer** | Egzersiz hareketlerini (ör. biceps curl, squat) kamera karşısında analiz eden, açı hesaplayarak tekrar (rep) sayan yapay zeka antrenörü. | MediaPipe Pose, Trigonometri, OpenCV | [`/ai-personal-workout-trainer`](./ai-personal-workout-trainer) |
| 08 | **Hand Gesture Tracking** | El üzerindeki 21 eklem noktasını eşzamanlı izleyen ve el hareketlerini tanıyan hassas etkileşim modülü. | MediaPipe Hands, OpenCV | [`/hand-gesture-tracking`](./hand-gesture-tracking) |
| 09 | **Finger Counting System** | Kameraya gösterilen parmak sayısını el geometrisi ve kontur analiziyle hatasız sayan bilgisayarlı görü uygulaması. | OpenCV, Convexity Defects, Math | [`/finger-counting-computer-vision`](./finger-counting-computer-vision) |
| 10 | **Bottle Detector** | Konveyör veya masa üstündeki şişeleri tespit eden ve boyut/konum analizleri yapan YOLOv8 nesne tanıma modeli. | YOLOv8 (Ultralytics), OpenCV | [`/BottleDetector`](./BottleDetector) |
| 11 | **7 - Image Processing with OpenCV** | Filtreleme, morfolojik işlemler, kenar bulma ve renk uzayları üzerine kapsamlı modüler eğitim serisi. | OpenCV, NumPy, Matplotlib | [`/7-Image_Processing_with_OpenCV`](./7-Image_Processing_with_OpenCV) |
| 12 | **OpenCV Image Processing** | Geometrik dönüşümler, eşikleme ve özellik çıkarımı üzerine pratik kod kütüphanesi. | OpenCV, Python | [`/OpenCV_Image_Processing`](./OpenCV_Image_Processing) |
| 13 | **DeskPosture & Focus Guardian** | Kameraya olan mesafeden bağımsız; MediaPipe iskelet takibi, PostureMLP (%100 doğruluk) ve Autoencoder anomali tespitiyle çalışan, masaüstü yüzen durum rozeti ve Streamlit analitik paneli destekli akıllı ergonomi asistanı. | PyTorch, MediaPipe Pose, OpenCV, Streamlit, Tkinter | [`/DeskPosture-Guardian`](./DeskPosture-Guardian) |
| 14 | **DocSnap Desktop v2.0** | Telefon veya webcam ile çekilmiş eğik/gölgeli ders notlarını, mevcut PDF'leri ve fişleri 6 stratejili köşe tespiti, perspektif düzeltme, Hough deskew, gölge giderme/beyazlatma, 8 noktalı etkileşimli stüdyo arayüzü ve Tesseract OCR ile temiz çok sayfalı/aranabilir PDF & UTF-8 BOM CSV harcama raporlarına dönüştüren masaüstü belge tarayıcı. | OpenCV, FastAPI, PyMuPDF, Tesseract-OCR, Pillow, Pytest | [`/DocSnap_Desktop`](./DocSnap_Desktop) |
| 15 | **SnapMeasure 3D (Ölç & Sığar mı?)** | Cebinizdeki kart, A4 kağıt veya yazdırılabilir `15×15 cm` ArUco işaretçi ile fotoğraftan santimetre hassasiyetinde uzunluk/alan ölçen; EXIF kamera kalibrasyonu, otomatik boş zemin bulucu (`/api/auto-floor`), `cv2.SOLVEPNP_IPPE` tabanlı çoklu 3D mobilya yerleşimi, SAT çarpışma & `< 55 cm` dar geçit analizi ve 3× WebRTC stabilizasyonu sunan 2D/3D PWA aracı. | OpenCV (5.x), solvePnP / ArUco, FastAPI, Pillow EXIF, PWA (Canvas & WebRTC), Pytest | [`/SnapMeasure_3D`](./SnapMeasure_3D) |

---

## 🚀 Kurulum ve Genel Kullanım

Herhangi bir alt projeyi çalıştırmak için öncelikle repoyu klonlayıp bir Python sanal ortamı oluşturun:

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/Rasittekin18/computer-vision-projects.git
cd computer-vision-projects
```

### 2. Sanal Ortam Oluşturun (Tavsiye Edilen)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Genel Bağımlılıkları Yükleyin
```bash
pip install opencv-python mediapipe ultralytics torch torchvision streamlit numpy matplotlib scipy pystray plyer fastapi uvicorn python-multipart pymupdf pillow
```

### 4. İstediğiniz Projeyi Çalıştırın
Her proje bağımsız bir klasör içindedir. İlgili klasöre girip ana Python dosyasını çalıştırmanız yeterlidir:

```bash
# Örnek 1: Sürücü yorgunluk tespiti
cd driver-drowsiness-detection
python driver-drowsiness-detection.py

# Örnek 2: AI Antrenör / Tekrar Sayacı
cd ../ai-personal-workout-trainer
python main.py

# Örnek 3: DeskPosture Guardian (Canlı Ergonomi & Duruş Takibi)
cd ../DeskPosture-Guardian
python main.py --live

# Örnek 4: DocSnap Desktop v2.0 (Akıllı Belge, Fiş ve Ders Notu Tarayıcı)
cd ../DocSnap_Desktop
python launch_docsnap.py

# Örnek 5: SnapMeasure 3D (Tek Referanslı 2D & 3D Ölçü / Mobilya Yerleşim PWA)
cd ../SnapMeasure_3D
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(Detaylı proje-özel ayarlar için her alt klasördeki kendi `README.md` dosyasına başvurabilirsiniz).*

---

## 🛠️ Kullanılan Teknolojiler

- **Programlama Dili:** Python 3.8+
- **Görüntü İşleme & Çizim:** OpenCV (cv2), Pillow
- **Biyometrik / İskelet Takibi:** Google MediaPipe (Hands, Pose, Face Mesh)
- **Derin Öğrenme:** PyTorch (MLP, Autoencoder Anomaly Detection), Ultralytics YOLOv8
- **Belge & OCR İşleme:** PyMuPDF (PDF içe/dışa aktarım), Tesseract-OCR
- **Web & Arayüz:** FastAPI, Uvicorn, Streamlit, PWA (HTML5 Canvas, WebRTC, Service Worker), Tkinter (Always-on-top Floating Widget), Pystray
- **Kalibrasyon & 3D Geometri:** Çift Yönlü Homografi, `cv2.SOLVEPNP_IPPE`, ArUco (`DICT_4X4_50`), EXIF Odak Uzaklığı Çıkarımı
- **Sayısal Hesaplama & Test:** NumPy, SciPy, Pandas, Matplotlib, Pytest, HTTPX

---

## 👨‍💻 Yazar

**Raşit Tekin**  
*AI & Machine Learning Engineer | Electronics Background*  
- Web: [rasittekin.com](https://www.rasittekin.com/)  
- LinkedIn: [linkedin.com/in/rasittekin](https://linkedin.com/in/rasittekin)  
- GitHub: [@Rasittekin18](https://github.com/Rasittekin18)  
- E-posta: [info@rasittekin.com](mailto:info@rasittekin.com)  
- Konum: İstanbul, Türkiye

---

## 📄 Lisans

Bu projedeki tüm çalışmalar **MIT Lisansı** altında sunulmaktadır.
