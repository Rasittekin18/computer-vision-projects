# OpenCV Image Processing — Temel & Orta Seviye Görüntü İşleme Serisi

OpenCV ve Python kullanarak görüntü okuma/yazma, geometrik dönüşümler, eşikleme, morfolojik işlemler, gradyan/kenar analizi, histogram eşitleme ve el takibi temellerini kapsayan 16 modüllük uygulamalı kod koleksiyonu.

---

## Modül Listesi

| # | Dosya | Konu |
| :-: | :--- | :--- |
| 01 | `1-python_hatırlatma.py` | Python temelleri ve dizi yapıları |
| 02 | `2-resim_ice_aktarma.py` | Görsel okuma, görüntüleme ve kaydetme |
| 03 | `3-video_ice_aktarma.py` | Video dosyalarını kare kare okuma |
| 04 | `4-kamera_acma_ve_video_kaydetme.py` | Canlı webcam yakalama ve video kaydı |
| 05 | `5-yeniden_boyutlandırma.py` | Görsel yeniden boyutlandırma ve kırpma |
| 06 | `6-sekil_ve_metin.py` | Çizgi, dikdörtgen, çember ve metin çizimi |
| 07 | `7-görüntü_birlestirme.py` | Yatay ve dikey görüntü birleştirme |
| 08 | `8-perspektif_carpıtma.py` | Perspektif dönüşüm matrisi (`warpPerspective`) |
| 09 | `9-goruntulerı_karıstırmak.py` | Ağırlıklı görüntü harmanlama (`addWeighted`) |
| 10 | `10-goruntu_esikleme.py` | Basit ve adaptif eşikleme (Thresholding) |
| 11 | `11-bulaniklastirma.py` | Ortalama, Gauss ve Medyan bulanıklaştırma |
| 12 | `12-morfolojik_operasyonlar.py` | Erozyon, genişleme, açma, kapama ve gradyan |
| 13 | `13-gradyan.py` | Sobel X/Y ve Laplacian kenar gradyanları |
| 14 | `14-histogram.py` | Renk/gri histogram hesaplama ve eşitleme |
| 15 | `15-ornek_uygulama.py` | Karma görüntü işleme alıştırması |
| 16 | `16-el_takibi(Hand_Tracking).py` | MediaPipe ile gerçek zamanlı el eklemi takibi |

---

## Çalıştırma

```bash
pip install opencv-python mediapipe numpy matplotlib
python 10-goruntu_esikleme.py
```
