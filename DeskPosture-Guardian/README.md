# 🪑 DeskPosture & Focus Guardian
### Real-Time Scale-Invariant Posture & Ergonomics Assistant with PyTorch, MediaPipe and Streamlit

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Google-orange?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-green?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.62-red?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)

<br/>

**Masa başında çalışan yazılımcılar ve profesyoneller için geliştirilmiş; kameraya olan mesafeden bağımsız, gerçek zamanlı iskelet takibi, derin öğrenme (PostureMLP & Autoencoder) ve masaüstü yüzen durum rozeti destekli akıllı ergonomi asistanı.**

Developed by **[Raşit Tekin](https://github.com/Rasittekin18)**.

</div>

---

## 📌 Proje Genel Bakışı (Overview)

Gün boyunca bilgisayar karşısında kod yazarken veya çalışırken farkında olmadan kamburlaşır, boynumuzu öne büker ya da omurgamızı bir tarafa eğeriz. Bu durum uzun vadede kronik boyun fıtığına, sırt ağrılarına ve duruş bozukluğuna (kifoz) yol açar.

**DeskPosture Guardian**, standart bir web kamerasını kullanarak kullanıcının oturma duruşunu arka planda CPU'yu yormadan analiz eder:
- Tek kamera sahipliği ile arka plan servisi çalışırken dahi çakışma olmadan **Canlı Kamera (HUD)** ve **3 Saniyede Kalibrasyon** açılabilir.
- Duruşunuz bozulduğunda masaüstünüzde her zaman en üstte duran, konumu hatırlanan **yüzen mini durum rozeti (Floating Widget)** anında **KIRMIZI**'ya döner ve günlük ergonomi puanınızı gösterir.
- Bozuk duruş belirlenen süre boyunca sürerse nazik bir ses tonu ve Windows masaüstü bildirimi (Native Tray / WinRT Toast) ile sizi uyarır; toplantıdayken tek tıkla **30 dk Sessiz Mod (DND)** açılabilir.
- **20-20-20 Mola Hatırlatıcısı** kesintisiz oturma süresini takip eder (masadan 2 dk uzaklaşınca otomatik sıfırlanır) ve **Windows Açılışında Başlat** seçeneği sunar.
- Gün sonunda **Streamlit Analitik Paneli** üzerinden 0-100 omurga sağlık skorunuzu, 7 günlük trendinizi, Autoencoder anomali grafiğinizi inceleyebilir ve **Ayarlar** sekmesinden eşikleri canlı olarak değiştirebilirsiniz.

---

## 📸 Ekran Görüntüleri (Screenshots & UI)

### 1. Gerçek Zamanlı İskelet Takibi ve Akıllı HUD
Kamera akışında kullanıcının omuz eksenini, boyun omurga hattını ve biyomekanik metriklerini renk kodlarıyla (Yeşil: Dik, Kırmızı: Kambur, Turuncu: Yana Eğik) anlık olarak çizer.

<div align="center">
  <img src="assets/live_hud_preview.png" alt="Canlı Kamera HUD Önizleme" width="750" />
</div>

<br/>

### 2. Masaüstü Yüzen Durum Rozeti (Always-on-Top Floating Widget)
Kod yazarken ekranın en üstünde asılı duran, fareyle istenilen yere sürüklenebilen ve anlık duruş durumuna göre renk değiştiren mini widget:

<div align="center">
  <img src="assets/floating_widget.png" alt="Masaüstü Yüzen Durum Rozeti" width="650" />
</div>

| Renk & Durum | Anlamı | Açıklama |
| :---: | :--- | :--- |
| 🟢 **DİK & DENGELİ** | Sağlıklı Oturuş | Omuzlar simetrik, boyun omurga üzerinde dengeli. |
| 🔴 **KAMBUR!** | Baş Öne-Aşağı Çökmüş | Boyun düşüş oranı kritik eşiğin altına indiğinde anında kırmızı yanar. |
| 🟠 **YANA EĞİK!** | Asimetrik Omurga | Dirseğe yaslanma veya omurganın bir yana kayması durumu. |
| ⚪ **MASADA YOK** | Boş Sandalye | Masadan kalkıldığında otomatik algılanır; alarmlar uykuya alınır. |

<br/>

### 3. Streamlit İnteraktif Ergonomi ve Anomali Analitiği
0-100 Ergonomi Puanı, duruş dağılım pastası, zamana bağlı Autoencoder anomali skoru ve CSV/JSON dışa aktarma:

<div align="center">
  <img src="assets/streamlit_dashboard.png" alt="Streamlit Ergonomi Paneli" width="800" />
</div>

---

## 🔬 Teknik Mimari ve Biyomekanik Mühendislik

```
[Webcam Karesi (Herhangi Bir Mesafe)] 
          │
          ▼
[Google MediaPipe Pose Landmarker + %20 Adaptif Üst Pay]
(Kullanıcı çok yakında olsa dahi baş ve omuzları 80+ FPS ile tespit eder)
          │
          ▼
[Ölçek ve Mesafeden Bağımsız Boyutsuz Vektör Hesabı]
  1. Omuz Eğim Açısı:        θ_omuz = arctan2(|dy|, |dx|)      (Mesafe-bağımsız açı)
  2. Düşey Boyun Oranı:      R_v    = V_düşey / W_omuz         (Mesafe matematiksel sadeleşir)
  3. Boyun Öne Eğilme Açısı: θ_boyun = arctan2(|dx|, dy)
  4. Baş Yatay Sapma Oranı:  Offset_x = |dx| / W_omuz
          │
          ▼
┌─────────────────────────────────┬─────────────────────────────────┐
│  PostureMLP (Yapay Sinir Ağı)   │  PostureAutoencoder (Bölüm 7)   │
│  %100 Doğrulukla Sınıflandırır  │  Latent Space Anomali Skoru     │
└─────────────────────────────────┴─────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│         Akıllı Karar ve Kayan Pencere Motoru (Debounce)           │
│   • Duruş düzeltildiğinde sayaç anında sıfırlanır (Relapse Koruması)│
│   • Masadan kalkıldığında 'no_person' ile alarmlar durdurulur     │
└───────────────────────────────────────────────────────────────────┘
```

### 1. Mesafe Bağımsızlığı Nasıl Sağlandı? (Scale-Invariance)
Geleneksel piksel sınıflandırıcılar (CNN) kullanıcının kameraya 40 cm veya 1.5 metre uzaklıkta oturmasını ayırt edemez ve yakın oturuşları "too close" diyerek hatalı sınıflandırır.
DeskPosture Guardian'da tüm metrikler **boyutsuz oranlara** indirgenmiştir:
Kullanıcı kameraya yaklaştığında hem baş-omuz mesafesi ($V$) hem de omuz genişliği ($W$) aynı optik büyütme katsayısıyla ($k$) çarpan alır:
$$R_v = \frac{k \cdot V_{\text{düşey}}}{k \cdot W_{\text{omuz}}} = \frac{V_{\text{düşey}}}{W_{\text{omuz}}}$$
**Mesafe etkisi formülde birbirini götürerek tamamen sıfırlanır.**

### 2. Autoencoder ile Anomali Tespiti (Derin Öğrenme 2 - Bölüm 7)
- **Encoder:** 6 boyutlu biyomekanik duruş vektörünü 2 boyutlu gizli uzaya (Latent Space Bottleneck) sıkıştırır ($6 \to 16 \to 2$).
- **Decoder:** 2 boyutlu gizli uzaydan dik duruş profilini yeniden inşa eder ($2 \to 16 \to 6$).
- Yalnızca sağlıklı ve dik oturuş vektörleriyle eğitilir. Duruş bozulduğunda model bunu tanıyamaz ve rekonstrüksiyon hatası ($MSE = \frac{1}{D} \sum (x_i - \hat{x}_i)^2$) anomali skoru olarak yükselir.

### 3. Masada Değil (No Person) & Çözünürlükten Bağımsız Filtre
Önceki sistemlerde boş sandalyedeki kıyafet kıvrımları veya arka plandaki kişiler sahte alarmlara yol açıyordu. Güncel mimaride:
- Omuz genişliği kare genişliğinin en az **%15**'i (`min_shoulder_width_ratio: 0.15`) olmak zorundadır (480p ve 1080p kameralarla uyumludur).
- Kullanıcı yatay merkez koridorunda (%10 - %90) bulunmak zorundadır.
- Burun ve her iki omuz görünürlük güveni $\ge 0.35$ olmak zorundadır.
- Kayan pencere kare sayısına değil **saniyeye** (`sustained_bad_seconds`) bağlıdır; bu sayede 2 FPS arka plan modu ile yüksek FPS canlı HUD aynı kararlılıkta çalışır.
Bu sayede masadan kalkıldığında sistem anında `MASADA YOK` durumuna geçer ve düşük CPU bekleme moduna (`1.5s`) iner.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Klasöre Geçin
```bash
git clone https://github.com/Rasittekin18/computer-vision-projects.git
cd computer-vision-projects/DeskPosture-Guardian
```

### 2. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 3. Tek Tıkla Başlatma (.bat Kısayolları)
Klasör içindeki hazır batch script'leri ile doğrudan başlatabilirsiniz:

- **`ARKA_PLANDA_BASLAT.bat`**: Windows sistem tepsisinde ve ekranınızdaki **yüzen mini durum rozetiyle** sessiz arka plan takibini başlatır.
- **`CANLI_TAKIP_BASLAT.bat`**: Canlı iskelet ve HUD çizimli kamera penceresini açar (`Q` ile çıkış).
- **`ERGONOMI_PANELI.bat`**: Tarayıcınızda Streamlit interaktif analitik panelini (`http://localhost:8501`) açar.
- **`KALIBRE_ET.bat`**: 3 saniyede kişisel dik duruş kalibrasyonu yapar.

### 4. Komut Satırı Seçenekleri (CLI)
```bash
python main.py --tray       # Sistem tepsisi + Yüzen rozet (Varsayılan)
python main.py --live       # Canlı kamera HUD önizleme penceresi
python main.py --dashboard  # Streamlit analitik paneli
python main.py --calibrate  # 3 saniyelik kişisel kalibrasyon aracı
python main.py --train      # PostureMLP ve Autoencoder modellerini yeniden eğit
```

---

## 🎯 3 Saniyede Kişisel Kalibrasyon

Kameranızın masa üzerindeki açısı veya laptopunuzun konumu ne olursa olsun:
1. Kameranın karşısında rahat ve **dik oturun**.
2. Canlı HUD penceresindeyken klavyeden **`C`** tuşuna basın (veya `KALIBRE_ET.bat` çalıştırın).
3. Sistem omurganızı ve omuz açınızı 3 saniye içinde öğrenerek ideal referans profilinizi `configs/calibration.json` dosyasına işler.

---

## 📁 Proje Dosya Yapısı

```text
DeskPosture-Guardian/
├── assets/                  # README ve UI görsel ekran görüntüleri
│   ├── live_hud_preview.png
│   ├── floating_widget.png
│   └── streamlit_dashboard.png
├── configs/
│   ├── config.yaml          # Eşik değerleri, kamera ID, mola ve bildirim ayarları
│   └── calibration.json     # Kişisel kalibrasyon referans parametreleri
├── data/
│   └── posture_history.json # Örnek / eski zaman damgalı loglar (SQLite'a otomatik aktarılır)
├── models/
│   ├── pose_landmarker_lite.task  # Google MediaPipe LiteRT model dosyası
│   ├── posture_mlp.pth            # Z-Score normalize %100 Val Accuracy PyTorch MLP ağırlıkları
│   ├── posture_autoencoder.pth    # İdeal duruş Autoencoder ağırlıkları
│   └── feature_norm.json          # Z-Score normalizasyon istatistikleri
├── src/
│   ├── alert_manager.py     # Native Tray & WinRT Toast bildirim, ses ve DND yöneticisi
│   ├── detector.py          # Biyomekanik + MLP + Autoencoder hibrit motor ve Türkçe HUD
│   ├── floating_widget.py   # Konum hafızalı, thread-safe Always-on-Top durum rozeti
│   ├── model.py             # PostureMLP ve Autoencoder mimarileri
│   ├── storage.py           # Eşzamanlı erişime güvenli SQLite WAL depolama katmanı
│   ├── train.py             # Normalize edilmiş model eğitim boru hattı
│   └── tray_app.py          # Tek kameralı sistem tepsisi, gömülü HUD & kalibrasyon servisi
├── ARKA_PLANDA_BASLAT.bat   # Arka plan servisi başlatıcı
├── CANLI_TAKIP_BASLAT.bat   # Canlı HUD başlatıcı
├── ERGONOMI_PANELI.bat      # Streamlit panel başlatıcı
├── KALIBRE_ET.bat           # Hızlı kalibrasyon başlatıcı
├── calibrate.py             # Kalibrasyon konsol aracı
├── dashboard.py             # Streamlit web arayüzü
├── main.py                  # CLI ana giriş noktası
└── requirements.txt         # Proje bağımlılıkları
```

---

## 🛠️ Kullanılan Teknolojiler

- **Dil:** Python 3.8+
- **Derin Öğrenme:** PyTorch (MLP, Autoencoder), MediaPipe Pose (LiteRT)
- **Görüntü İşleme:** OpenCV (cv2)
- **Arayüz & Web:** Streamlit, Tkinter (Floating Widget), Pystray (System Tray)
- **Veri Analitiği & Depolama:** SQLite (WAL), Pandas, NumPy, Matplotlib
- **Bildirim & Ses:** Windows Native Tray Notify, WinRT Toast, Winsound

---

## 👤 Yazar

**Raşit Tekin**  
- GitHub: [@Rasittekin18](https://github.com/Rasittekin18)  
- LinkedIn: [Raşit Tekin](https://linkedin.com/in/rasittekin)  

---

<div align="center">
<i>Bu proje, sağlıklı ve ergonomik bir çalışma ortamı sağlamak amacıyla açık kaynak olarak geliştirilmiştir.</i>
</div>
