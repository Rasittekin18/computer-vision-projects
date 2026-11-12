"""
DeskPosture Guardian - 3 Saniyelik Hızlı Kişisel Kalibrasyon Aracı
Kullanıcının ekran karşısındaki doğal dik oturuşunu analiz eder,
biyomekanik oranlarını (boyun/omuz oranı, omuz ekseni) ve Oto-Kodlayıcıyı
kullanıcının kendi anatomisine göre anında kalibre eder.
"""

import os
import sys
import time
import json
import math
import cv2
import numpy as np
import torch
import yaml

# Yerel modülleri dahil et
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model import PostureAutoencoder
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "config.yaml")
CALIB_PATH = os.path.join(os.path.dirname(__file__), "configs", "calibration.json")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task")
AE_PATH = os.path.join(os.path.dirname(__file__), "models", "posture_autoencoder.pth")
NORM_PATH = os.path.join(os.path.dirname(__file__), "models", "feature_norm.json")

def run_calibration():
    print("=" * 60)
    print("🎯 DeskPosture Guardian - Hızlı Kişisel Kalibrasyon")
    print("=" * 60)
    print("1. Kameranın karşısında rahat ve DIK oturun.")
    print("2. Açılan pencerede hazır olduğunuzda [SPACE] tuşuna basın.")
    print("3. Sistem 3 saniye boyunca omurga ve omuz açınızı kaydedecek.")
    print("=" * 60)

    # Pose Landmarker Başlat (Buffer ile güvenli yükleme)
    with open(MODEL_PATH, "rb") as f:
        model_buffer = f.read()
    base_options = python.BaseOptions(model_asset_buffer=model_buffer)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        num_poses=3,
        min_pose_detection_confidence=0.40,
        min_tracking_confidence=0.40
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Web kamerası açılamadı!")
        return False

    waiting = True
    collected_vectors = []
    collected_drops = []
    collected_tilts = []

    while waiting:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (20, 20), (w - 20, 100), (30, 30, 30), -1)
        cv2.rectangle(frame, (20, 20), (w - 20, 100), (0, 220, 0), 2)
        cv2.putText(frame, "DIK OTURUN VE [SPACE] BASIN", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.imshow("DeskPosture - Kisisel Kalibrasyon", frame)
        key = cv2.waitKey(20) & 0xFF
        if key == 32:  # SPACE
            waiting = False
        elif key == 27 or key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            print("[!] Kalibrasyon iptal edildi.")
            return False

    print("[*] Kalibrasyon verileri toplanıyor (lütfen dik duruşunuzu koruyun)...")
    start_time = time.time()
    frames_needed = 35

    while len(collected_vectors) < frames_needed and (time.time() - start_time) < 8.0:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        pad_top = int(h * 0.15)
        padded = cv2.copyMakeBorder(frame, pad_top, 0, 0, 0, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)

        if res.pose_landmarks:
            # En büyük omuz genişliğine sahip ön plan kişisini seç
            best_lm = None
            max_sw = -1
            for lm in res.pose_landmarks:
                dx = (lm[12].x - lm[11].x) * pw
                dy = (lm[12].y - lm[11].y) * ph
                sw = math.sqrt(dx**2 + dy**2)
                if sw > max_sw:
                    max_sw = sw
                    best_lm = lm

            if best_lm is not None and max_sw >= 90:
                lm = best_lm
                nose_x, nose_y = lm[0].x * pw, lm[0].y * ph - pad_top
                ls_x, ls_y = lm[11].x * pw, lm[11].y * ph - pad_top
                rs_x, rs_y = lm[12].x * pw, lm[12].y * ph - pad_top

                dx = rs_x - ls_x
                dy = rs_y - ls_y
                sw = math.sqrt(dx**2 + dy**2)
                tilt = math.degrees(math.atan2(abs(dy), abs(dx) + 1e-6))

                mid_s_x = (ls_x + rs_x) / 2.0
                mid_s_y = (ls_y + rs_y) / 2.0

                vert_dist = mid_s_y - nose_y
                drop_ratio = vert_dist / (sw + 1e-6)

                neck_dx = nose_x - mid_s_x
                neck_dy = mid_s_y - nose_y
                neck_angle = math.degrees(math.atan2(abs(neck_dx), max(1e-6, neck_dy)))
                off_x = abs(neck_dx) / (sw + 1e-6)

                ear_dist = abs(mid_s_y - (lm[7].y * ph - pad_top + lm[8].y * ph - pad_top) / 2.0) / (sw + 1e-6)
                eye_dist = abs(mid_s_y - (lm[2].y * ph - pad_top + lm[5].y * ph - pad_top) / 2.0) / (sw + 1e-6)

                feat_vec = [tilt, drop_ratio, neck_angle, off_x, ear_dist, eye_dist]
                collected_vectors.append(feat_vec)
                collected_drops.append(drop_ratio)
                collected_tilts.append(tilt)

        # Görsel ilerleme çubuğu
        progress = len(collected_vectors) / frames_needed
        cv2.rectangle(frame, (50, h - 80), (w - 50, h - 40), (40, 40, 40), -1)
        bar_w = int((w - 100) * progress)
        cv2.rectangle(frame, (50, h - 80), (50 + bar_w, h - 40), (0, 220, 0), -1)
        cv2.putText(frame, f"Kalibre Ediliyor: %{int(progress * 100)}", (60, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("DeskPosture - Kisisel Kalibrasyon", frame)
        cv2.waitKey(25)

    cap.release()
    cv2.destroyAllWindows()

    if len(collected_vectors) < 15:
        print("[!] Yeterli kare okunamadı veya kişi algılanamadı. Lütfen ışığı ve kamerayı kontrol edip tekrar deneyin.")
        return False

    # İstatistikleri hesapla
    base_drop = float(np.median(collected_drops))
    base_tilt = float(np.median(collected_tilts))
    base_vector = np.mean(collected_vectors, axis=0).tolist()

    calib_data = {
        "timestamp": time.time(),
        "baseline_drop_ratio": round(base_drop, 4),
        "baseline_tilt_deg": round(base_tilt, 2),
        "ideal_vector": [round(x, 4) for x in base_vector],
        "slouch_threshold": round(base_drop * 0.72, 4),
        "tilt_threshold": round(max(11.5, base_tilt + 9.5), 2)
    }

    with open(CALIB_PATH, "w", encoding="utf-8") as f:
        json.dump(calib_data, f, indent=2)

    # Autoencoder'ı bu kişisel vektörle hızlıca kalibre et
    try:
        if os.path.exists(NORM_PATH) and os.path.exists(AE_PATH):
            with open(NORM_PATH, "r", encoding="utf-8") as f:
                norm_stats = json.load(f)
            mean = np.array(norm_stats["mean"], dtype=np.float32)
            std = np.array(norm_stats["std"], dtype=np.float32)

            vec_norm = (np.array(collected_vectors, dtype=np.float32) - mean) / std
            vec_tensor = torch.tensor(vec_norm)

            ae = PostureAutoencoder(in_features=6, latent_dim=2)
            ae.load_state_dict(torch.load(AE_PATH, map_location="cpu"))
            ae.train()
            optimizer = torch.optim.Adam(ae.parameters(), lr=0.003)
            for _ in range(15):
                optimizer.zero_grad()
                recon = ae(vec_tensor)
                loss = torch.nn.MSELoss()(recon, vec_tensor)
                loss.backward()
                optimizer.step()
            torch.save(ae.state_dict(), AE_PATH)
            print("[+] Autoencoder kişisel duruş profilinizle güncellendi.")
    except Exception as e:
        print(f"[!] Autoencoder güncelleme notu: {e}")

    print("\n" + "=" * 60)
    print("✅ KALİBRASYON TAMAMLANDI!")
    print(f"  • İdeal Dik Düşüş Oranı (Baseline): {base_drop:.3f}")
    print(f"  • Kamburluk Eşiği (Slouch Cutoff): {calib_data['slouch_threshold']:.3f}")
    print(f"  • Doğal Omuz Açısı: {base_tilt:.1f}°")
    print(f"  • Ayarlar kaydedildi: {CALIB_PATH}")
    print("=" * 60)
    return True

if __name__ == "__main__":
    run_calibration()
