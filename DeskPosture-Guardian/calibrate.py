"""
DeskPosture Guardian - 3 Saniyelik Hızlı Kişisel Kalibrasyon Aracı
Bağımsız olarak çalıştırıldığında kameradan kullanıcının dik oturuşunu örnekler,
calibration.json ve PostureAutoencoder ağırlıklarını günceller.
"""

import os
import sys
import time
import ctypes
import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from detector import PostureDetector, _load_ui_font, load_config


def is_tray_running():
    """Arka plan tray servisinin kamerayı kullanıp kullanmadığını kontrol eder."""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenMutexW(0x00100000, False, "Global\\DeskPostureGuardianSingletonMutex")
        if handle:
            kernel32.CloseHandle(handle)
            return True
    except Exception:
        pass
    return False


def _draw_banner(frame_bgr, text, progress=None):
    rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    w, h = rgb.size
    font_title = _load_ui_font(19, bold=True)
    font_sub = _load_ui_font(15, bold=False)

    draw.rounded_rectangle([18, 18, w - 18, 86], radius=10, fill=(20, 25, 35), outline=(34, 197, 94), width=2)
    draw.text((32, 38), text, font=font_title, fill=(240, 253, 244))

    if progress is not None:
        draw.rounded_rectangle([40, h - 72, w - 40, h - 32], radius=8, fill=(30, 41, 59))
        bar_w = int((w - 80) * max(0.0, min(1.0, progress)))
        if bar_w > 0:
            draw.rounded_rectangle([40, h - 72, 40 + bar_w, h - 32], radius=8, fill=(14, 165, 233))
        draw.text((54, h - 62), f"Kalibre Ediliyor: %{int(progress * 100)}", font=font_sub, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def run_calibration():
    if is_tray_running():
        print("=" * 60)
        print("ℹ️  DeskPosture Guardian şu anda arka planda (Sistem Tepsisi) çalışıyor.")
        print("Kamerayı kilitlememek için lütfen sağ alttaki tepsi simgesine veya")
        print("yüzen rozete sağ tıklayıp '🎯 3 Saniyede Kalibre Et' seçeneğini kullanın.")
        print("=" * 60)
        return False

    cfg = load_config()
    cam_cfg = cfg.get("camera", {})
    cam_idx = int(cam_cfg.get("device_index", 0))
    req_w = int(cam_cfg.get("frame_width", 640))
    req_h = int(cam_cfg.get("frame_height", 480))
    mirror = bool(cam_cfg.get("mirror_preview", True))

    print("=" * 60)
    print("🎯 DeskPosture Guardian - Hızlı Kişisel Kalibrasyon")
    print("=" * 60)
    print("1. Kameranın karşısında rahat ve DİK oturun.")
    print("2. Açılan pencerede hazır olduğunuzda [SPACE] tuşuna basın.")
    print("3. Sistem ~3 saniye boyunca omurga ve omuz açınızı kaydedecek.")
    print("=" * 60)

    detector = PostureDetector(config=cfg)

    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[HATA] Web kamerası (ID: {cam_idx}) açılamadı!")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)

    win_name = "DeskPosture - Kisisel Kalibrasyon"
    waiting = True

    while waiting:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        disp = _draw_banner(frame, "DİK OTURUN VE [SPACE] TUŞUNA BASIN (Çıkış: Q)")
        cv2.imshow(win_name, disp)
        key = cv2.waitKey(20) & 0xFF
        if key == 32:  # SPACE
            waiting = False
        elif key in (27, ord("q"), ord("Q")):
            cap.release()
            cv2.destroyAllWindows()
            print("[!] Kalibrasyon iptal edildi.")
            return False

    print("[*] Kalibrasyon verileri toplanıyor (lütfen dik duruşunuzu koruyun)...")
    collected_vectors = []
    start_time = time.time()
    frames_needed = 30

    while len(collected_vectors) < frames_needed and (time.time() - start_time) < 7.0:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        data, status = detector.extract_landmarks(frame)
        if status == "detected" and data is not None:
            collected_vectors.append(data["feat_vector"])

        disp_src = cv2.flip(frame, 1) if mirror else frame
        progress = len(collected_vectors) / frames_needed
        disp = _draw_banner(disp_src, "LÜTFEN DİK DURUŞUNUZU KORUYUN...", progress=progress)
        cv2.imshow(win_name, disp)
        cv2.waitKey(25)

    cap.release()
    cv2.destroyAllWindows()

    if len(collected_vectors) < 12:
        print("[!] Yeterli kare okunamadı veya kişi algılanamadı. Lütfen ışığı ve kamerayı kontrol edip tekrar deneyin.")
        return False

    calib_data = detector.calibrate_from_vectors(collected_vectors)
    print("\n" + "=" * 60)
    print("✅ KALİBRASYON TAMAMLANDI!")
    print(f"  • İdeal Dik Düşüş Oranı (Baseline): {calib_data['baseline_drop_ratio']:.3f}")
    print(f"  • Kamburluk Eşiği (Slouch Cutoff): {calib_data['slouch_threshold']:.3f}")
    print(f"  • Doğal Omuz Açısı: {calib_data['baseline_tilt_deg']:.1f}°")
    print("=" * 60)
    return True


if __name__ == "__main__":
    run_calibration()
