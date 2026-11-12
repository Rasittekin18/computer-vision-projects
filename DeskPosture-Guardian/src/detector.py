"""
DeskPosture Guardian - Real-Time Scale-Invariant Posture Detector & Decision Engine
Google MediaPipe Pose Landmarker + PostureMLP + Autoencoder Anomali Tespiti.
Doğal çalışma alanı toleransları, boş masa (yokluk) filtresi ve kararlı karar motoru.
"""

import os
import sys
import time
import json
import math
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Yerel modül yolunu ekle
sys.path.insert(0, os.path.dirname(__file__))
from model import PostureMLP, PostureAutoencoder
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")
CALIB_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "calibration.json")

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

class PostureDetector:
    def __init__(self, config=None, use_gpu=False):
        self.cfg = config or load_config()
        self.device = torch.device("cpu")

        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        pose_model_path = os.path.join(models_dir, "pose_landmarker_lite.task")
        mlp_path = os.path.join(models_dir, "posture_mlp.pth")
        ae_path = os.path.join(models_dir, "posture_autoencoder.pth")
        norm_path = os.path.join(models_dir, "feature_norm.json")

        ergo = self.cfg.get("ergonomics", {})
        min_conf = ergo.get("min_pose_confidence", 0.40)
        self.min_sw_px = ergo.get("min_shoulder_width_px", 95)

        # 1. MediaPipe Pose Landmarker (Buffer ile güvenli yükleme)
        with open(pose_model_path, "rb") as f:
            model_buffer = f.read()
        base_options = python.BaseOptions(model_asset_buffer=model_buffer)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            num_poses=3,  # Çoklu kişi ayrımı
            min_pose_detection_confidence=min_conf,
            min_tracking_confidence=min_conf
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        # 2. PostureMLP Sınıflandırıcı Yükleme
        self.class_names = ["good_posture", "slouching", "leaning"]
        self.mlp = PostureMLP(in_features=6, num_classes=3).to(self.device)
        self.has_mlp = False
        if os.path.exists(mlp_path):
            self.mlp.load_state_dict(torch.load(mlp_path, map_location=self.device))
            self.mlp.eval()
            self.has_mlp = True

        # 3. PostureAutoencoder (Anomali) Yükleme
        self.autoencoder = PostureAutoencoder(in_features=6, latent_dim=2).to(self.device)
        self.has_autoencoder = False
        if os.path.exists(ae_path):
            self.autoencoder.load_state_dict(torch.load(ae_path, map_location=self.device))
            self.autoencoder.eval()
            self.has_autoencoder = True

        # 4. Normalizasyon Parametreleri
        self.feat_mean = np.array([4.0, 0.46, 7.0, 0.04, 0.38, 0.42], dtype=np.float32)
        self.feat_std = np.array([3.0, 0.08, 5.0, 0.03, 0.06, 0.06], dtype=np.float32)
        if os.path.exists(norm_path):
            try:
                with open(norm_path, "r", encoding="utf-8") as f:
                    norm_data = json.load(f)
                    self.feat_mean = np.array(norm_data["mean"], dtype=np.float32)
                    self.feat_std = np.array(norm_data["std"], dtype=np.float32)
            except Exception:
                pass

        # 5. Kalibrasyon Değerleri
        self.load_calibration()

        # 6. Zamansal Yumuşatma (Temporal Smoothing / EMA)
        self.smooth_tilt = None
        self.smooth_drop = None
        self.smooth_offx = None
        self.consecutive_no_person = 0
        self.consecutive_good = 0

        # 7. Karar Mekanizması & Kayan Pencere
        decision_cfg = self.cfg.get("decision", {})
        self.window_size = decision_cfg.get("window_size", 20)
        self.bad_ratio_threshold = decision_cfg.get("bad_posture_ratio", 0.60)
        self.cooldown_seconds = decision_cfg.get("cooldown_seconds", 35)

        self.history_window = deque(maxlen=self.window_size)
        self.last_alert_time = 0.0

        # Loglama
        self.log_file = os.path.join(os.path.dirname(__file__), "..", self.cfg.get("paths", {}).get("log_file", "data/posture_history.json"))
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        print("[+] DeskPosture Gelişmiş Hassasiyetli Dedektör hazır!")

    def load_calibration(self):
        """Kişisel kalibrasyon ayarlarını yükler veya esnek çalışma toleransları belirler."""
        ergo = self.cfg.get("ergonomics", {})
        self.tilt_thresh = ergo.get("shoulder_tilt_threshold_deg", 12.5)
        self.baseline_drop = ergo.get("default_baseline_drop_ratio", 0.44)
        self.slouch_thresh = self.baseline_drop * ergo.get("slouch_tolerance_ratio", 0.72)

        if os.path.exists(CALIB_PATH):
            try:
                with open(CALIB_PATH, "r", encoding="utf-8") as f:
                    calib = json.load(f)
                    self.baseline_drop = calib.get("baseline_drop_ratio", self.baseline_drop)
                    self.slouch_thresh = calib.get("slouch_threshold", self.baseline_drop * 0.72)
                    base_tilt = calib.get("baseline_tilt_deg", 2.5)
                    # Doğal kol/klavye toleransı: baseline + 9.5 derece
                    self.tilt_thresh = max(11.5, base_tilt + 9.5)
            except Exception:
                pass

    def quick_calibrate_single(self, feat_vec):
        """Canlı ekranda 'C' tuşuna basıldığında anlık dik oturuşu kalibre eder."""
        drop_ratio = feat_vec[1]
        tilt = feat_vec[0]
        self.baseline_drop = drop_ratio
        self.slouch_thresh = drop_ratio * 0.72
        self.tilt_thresh = max(11.5, tilt + 9.5)

        calib_data = {
            "timestamp": time.time(),
            "baseline_drop_ratio": round(float(drop_ratio), 4),
            "baseline_tilt_deg": round(float(tilt), 2),
            "ideal_vector": [round(float(x), 4) for x in feat_vec],
            "slouch_threshold": round(float(self.slouch_thresh), 4)
        }
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(calib_data, f, indent=2)
        print(f"[+] Hızlı Kalibrasyon Başarılı: Baseline Drop={drop_ratio:.3f}, Slouch Cutoff={self.slouch_thresh:.3f}, Tilt Cutoff={self.tilt_thresh:.1f}°")

    def extract_landmarks(self, frame_bgr):
        """
        Kareyi analiz ederek SADECE masa başındaki gerçek kullanıcıyı seçer.
        Boş sandalye, arka plandaki kişiler veya yatak üzerindeki nesneler elenir.
        """
        h, w = frame_bgr.shape[:2]
        pad_top = int(h * 0.20)
        padded = cv2.copyMakeBorder(frame_bgr, pad_top, 0, 0, 0, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_img)

        if not res.pose_landmarks:
            return None, "no_person"

        valid_candidates = []
        for lm in res.pose_landmarks:
            ls = lm[11]
            rs = lm[12]
            nose = lm[0]

            dx = (rs.x - ls.x) * pw
            dy = (rs.y - ls.y) * ph
            sw = math.sqrt(dx**2 + dy**2)
            cx = ((ls.x + rs.x) / 2.0) * pw

            # 1. Kural: Masa başı yakınlık kuralı (En az 95 piksel omuz genişliği)
            if sw < self.min_sw_px:
                continue

            # 2. Kural: Yatay merkezde olma kuralı (%12 ile %88 genişlik arasında)
            if cx < (0.12 * pw) or cx > (0.88 * pw):
                continue

            # 3. Kural: Görünürlük filtresi (Baş ve omuzlar belirgin olmalı)
            if nose.visibility < 0.35:
                continue
            if (ls.visibility < 0.35 and rs.visibility < 0.35):
                continue

            valid_candidates.append((sw, lm))

        if not valid_candidates:
            return None, "no_person"

        # En öndeki masa başı kullanıcısını seç (en büyük omuz genişliği)
        valid_candidates.sort(key=lambda x: x[0], reverse=True)
        sw, lm = valid_candidates[0]

        nose_x, nose_y = lm[0].x * pw, lm[0].y * ph - pad_top
        ls_x, ls_y = lm[11].x * pw, lm[11].y * ph - pad_top
        rs_x, rs_y = lm[12].x * pw, lm[12].y * ph - pad_top

        dx = rs_x - ls_x
        dy = rs_y - ls_y
        tilt_deg = math.degrees(math.atan2(abs(dy), abs(dx) + 1e-6))

        mid_s_x = (ls_x + rs_x) / 2.0
        mid_s_y = (ls_y + rs_y) / 2.0

        vert_dist = mid_s_y - nose_y
        drop_ratio = vert_dist / (sw + 1e-6)

        neck_dx = nose_x - mid_s_x
        neck_dy = mid_s_y - nose_y
        neck_angle = math.degrees(math.atan2(abs(neck_dx), max(1e-6, neck_dy)))
        off_x = abs(neck_dx) / (sw + 1e-6)

        ear_y = (lm[7].y * ph - pad_top + lm[8].y * ph - pad_top) / 2.0
        ear_dist = abs(mid_s_y - ear_y) / (sw + 1e-6)

        eye_y = (lm[2].y * ph - pad_top + lm[5].y * ph - pad_top) / 2.0
        eye_dist = abs(mid_s_y - eye_y) / (sw + 1e-6)

        data = {
            "shoulder_width": sw,
            "tilt_deg": tilt_deg,
            "drop_ratio": drop_ratio,
            "neck_angle": neck_angle,
            "off_x": off_x,
            "ear_dist": ear_dist,
            "eye_dist": eye_dist,
            "feat_vector": [tilt_deg, drop_ratio, neck_angle, off_x, ear_dist, eye_dist],
            "points": {
                "nose": (int(nose_x), int(nose_y)),
                "left_shoulder": (int(ls_x), int(ls_y)),
                "right_shoulder": (int(rs_x), int(rs_y)),
                "mid_shoulder": (int(mid_s_x), int(mid_s_y))
            }
        }
        return data, "detected"

    def predict_frame(self, frame_bgr):
        """Tek bir OpenCV karesini analiz eder ve duruş durumunu döner."""
        data, status = self.extract_landmarks(frame_bgr)
        if status == "no_person":
            self.consecutive_no_person += 1
            if self.consecutive_no_person >= 2:
                # Masadan kalkıldı, yumuşatılmış değerleri sıfırla
                self.smooth_tilt = None
                self.smooth_drop = None
                self.smooth_offx = None
            return "no_person", 1.0, 0.0, None

        self.consecutive_no_person = 0

        # Zamansal Yumuşatma (Exponential Moving Average)
        raw_tilt = data["tilt_deg"]
        raw_drop = data["drop_ratio"]
        raw_offx = data["off_x"]

        alpha = 0.50
        if self.smooth_tilt is None:
            self.smooth_tilt = raw_tilt
            self.smooth_drop = raw_drop
            self.smooth_offx = raw_offx
        else:
            self.smooth_tilt = alpha * raw_tilt + (1.0 - alpha) * self.smooth_tilt
            self.smooth_drop = alpha * raw_drop + (1.0 - alpha) * self.smooth_drop
            self.smooth_offx = alpha * raw_offx + (1.0 - alpha) * self.smooth_offx

        # Yumuşatılmış değerleri vektöre işle
        smoothed_feat = [self.smooth_tilt, self.smooth_drop, data["neck_angle"], self.smooth_offx, data["ear_dist"], data["eye_dist"]]
        data["tilt_deg"] = self.smooth_tilt
        data["drop_ratio"] = self.smooth_drop
        data["off_x"] = self.smooth_offx

        feat_raw = np.array(smoothed_feat, dtype=np.float32)
        feat_norm = (feat_raw - self.feat_mean) / self.feat_std
        tensor = torch.tensor(feat_norm).unsqueeze(0).to(self.device)

        # 1. PostureMLP Çıkarımı
        pred_class = "good_posture"
        confidence = 0.92
        if self.has_mlp:
            with torch.no_grad():
                out = self.mlp(tensor)
                probs = F.softmax(out, dim=1).numpy()[0]
                idx = int(np.argmax(probs))
                pred_class = self.class_names[idx]
                confidence = float(probs[idx])

        # 2. Autoencoder Anomali Skoru
        anomaly_score = 0.0
        if self.has_autoencoder:
            recon = self.autoencoder(tensor)
            mse = torch.mean((tensor - recon) ** 2).item()
            anomaly_score = float(mse)

        # 3. Gerçekçi Biyomekanik Kural Birleşimi (False Positive Koruması)
        # Yana eğilme şartı: Omuz eğimi belirgin olmalı (> 15°) VEYA (> tilt_thresh VE baş da yana kaymış)
        is_truly_leaning = (self.smooth_tilt > 15.0) or (self.smooth_tilt > self.tilt_thresh and self.smooth_offx > 0.09)

        if is_truly_leaning:
            pred_class = "leaning"
            confidence = max(confidence, 0.94)
        elif self.smooth_drop < self.slouch_thresh:
            pred_class = "slouching"
            confidence = max(confidence, 0.94)
        else:
            # Baş ve omuz dengeli ise her zaman dik & doğru kabul et
            pred_class = "good_posture"
            confidence = max(confidence, 0.90)

        return pred_class, confidence, anomaly_score, data

    def update_decision(self, pred_class, confidence, anomaly_score):
        """Kayan pencere karar motoru."""
        is_bad = (pred_class in ["slouching", "leaning"])
        is_active = (pred_class != "no_person")
        now = time.time()

        if is_active:
            if not is_bad:
                self.consecutive_good += 1
                # Kullanıcı dik oturduğunda eski bozuk geçmişi temizle ve alarm beklemesini sıfırla
                if self.consecutive_good >= 4:
                    if len(self.history_window) > 0 and any(x["is_bad"] for x in self.history_window):
                        self.history_window.clear()
                    self.last_alert_time = 0.0
            else:
                self.consecutive_good = 0

            self.history_window.append({
                "is_bad": is_bad,
                "class": pred_class,
                "conf": confidence,
                "anomaly": anomaly_score,
                "time": now
            })
        else:
            # Masadan kalkıldığında kayan penceredeki birikmiş bozuklukları temizle
            if len(self.history_window) > 0 and self.consecutive_no_person >= 3:
                self.history_window.clear()

        if len(self.history_window) < max(4, self.window_size // 3) or not is_active:
            return False, None, {"bad_ratio": 0.0, "current": pred_class}

        bad_count = sum(1 for item in self.history_window if item["is_bad"])
        bad_ratio = bad_count / len(self.history_window)

        alert_triggered = False
        dominant_issue = None

        if bad_ratio >= self.bad_ratio_threshold:
            if (now - self.last_alert_time) > self.cooldown_seconds:
                alert_triggered = True
                self.last_alert_time = now
                bad_classes = [item["class"] for item in self.history_window if item["is_bad"]]
                if bad_classes:
                    dominant_issue = max(set(bad_classes), key=bad_classes.count)

        stats = {
            "bad_ratio": bad_ratio,
            "window_len": len(self.history_window),
            "current": pred_class,
            "confidence": confidence,
            "anomaly_score": anomaly_score
        }

        # Periyodik log kaydı
        if is_active and len(self.history_window) % 6 == 0:
            self._append_log(pred_class, confidence, anomaly_score, is_bad)

        return alert_triggered, dominant_issue, stats

    def _append_log(self, pred_class, confidence, anomaly_score, is_bad):
        entry = {
            "timestamp": time.time(),
            "readable_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "class": pred_class,
            "confidence": round(confidence, 3),
            "anomaly_score": round(anomaly_score, 4),
            "is_bad": is_bad
        }
        try:
            history_data = []
            if os.path.exists(self.log_file):
                with open(self.log_file, "r", encoding="utf-8") as f:
                    history_data = json.load(f)
            history_data.append(entry)
            if len(history_data) > 2500:
                history_data = history_data[-2500:]
            with open(self.log_file, "w", encoding="utf-8") as f:
                json.dump(history_data, f, indent=2)
        except Exception:
            pass

    def run_live_preview(self):
        """Modern HUD ve İskelet Çizimli Canlı Test Modu."""
        cam_idx = self.cfg.get("camera", {}).get("device_index", 0)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            print(f"[HATA] Web kamerası (ID: {cam_idx}) açılamadı!")
            return

        print("=" * 65)
        print("🎥 DeskPosture Guardian Canlı Takip Başlatıldı.")
        print("   • [C] Tuşuna Basın: Mevcut dik oturuşunuzu İDEAL referans olarak kalibre eder.")
        print("   • [Q] Tuşuna Basın: Çıkış yapar.")
        print("=" * 65)

        color_map = {
            "good_posture": (0, 220, 0),     # Yeşil
            "slouching": (0, 0, 255),        # Kırmızı
            "leaning": (0, 140, 255),        # Turuncu
            "no_person": (140, 140, 140)     # Gri
        }

        calib_msg_time = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            pred_class, conf, anomaly, data = self.predict_frame(frame)
            alert_on, issue, stats = self.update_decision(pred_class, conf, anomaly)

            color = color_map.get(pred_class, (200, 200, 200))

            # 1. Kullanıcı İskelet & Biyomekanik Çizimi (Yalnızca masada kişi varken)
            if data is not None and "points" in data:
                pts = data["points"]
                nose = pts["nose"]
                ls = pts["left_shoulder"]
                rs = pts["right_shoulder"]
                mid = pts["mid_shoulder"]

                # Omuz ekseni çizgisi
                cv2.line(frame, ls, rs, color, 3)
                # Boyun omurga bağlantı çizgisi
                cv2.line(frame, mid, nose, color, 2)
                # Eklem noktaları
                cv2.circle(frame, nose, 6, (255, 255, 255), -1)
                cv2.circle(frame, ls, 8, color, -1)
                cv2.circle(frame, rs, 8, color, -1)
                cv2.circle(frame, mid, 5, (0, 255, 255), -1)

            # 2. Modern Yarı Saydam Bilgi Kartı (HUD)
            overlay = frame.copy()
            cv2.rectangle(overlay, (15, 15), (490, 125), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
            cv2.rectangle(frame, (15, 15), (490, 125), color, 2)

            status_labels = {
                "good_posture": "DURUŞ: DİK & DOĞRU",
                "slouching": "DURUŞ: KAMBUR (SLOUCHING)",
                "leaning": "DURUŞ: YANA EĞİK (LEANING)",
                "no_person": "KULLANICI MASADA DEĞİL"
            }
            title_text = status_labels.get(pred_class, pred_class.upper())
            cv2.putText(frame, title_text, (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)

            # Metrikler
            if data is not None:
                tilt_val = data["tilt_deg"]
                drop_val = data["drop_ratio"]
                metrics_text = f"Omuz: {tilt_val:.1f}° (Eşik: {self.tilt_thresh:.1f}°) | Boyun: {drop_val:.2f} (Eşik: {self.slouch_thresh:.2f})"
                cv2.putText(frame, metrics_text, (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1)
                sub_text = f"Bozukluk Oranı: %{stats['bad_ratio']*100:.0f} | Anomali Skoru: {anomaly:.3f}"
                cv2.putText(frame, sub_text, (25, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1)
            else:
                cv2.putText(frame, "Masada kimse tespit edilmedi. Alarmlar duraklatıldı.", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 180, 180), 1)
                cv2.putText(frame, "Kamera karşısına oturduğunuzda takip otomatik başlar.", (25, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)

            # Kalibrasyon / Kısayol Bilgisi
            cv2.putText(frame, "[C] Kalibre Et | [Q] Cikis", (w - 210, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

            # Kalibrasyon Başarılı Bildirimi
            if (time.time() - calib_msg_time) < 2.5:
                cv2.rectangle(frame, (w//2 - 200, h - 70), (w//2 + 200, h - 20), (0, 180, 0), -1)
                cv2.putText(frame, "Yeni Ideal Durus Kalibre Edildi!", (w//2 - 170, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Sesli/Görsel Alarm Uyarısı
            if alert_on:
                cv2.rectangle(frame, (w//2 - 230, h//2 - 40), (w//2 + 230, h//2 + 40), (0, 0, 200), -1)
                cv2.putText(frame, "⚠️ DURUSUNUZU DIKLESTIRIN!", (w//2 - 210, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

            cv2.imshow("DeskPosture Guardian - Canli Takip", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('c') or key == ord('C'):
                if data is not None:
                    self.quick_calibrate_single(data["feat_vector"])
                    calib_msg_time = time.time()

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = PostureDetector()
    detector.run_live_preview()
