"""
DeskPosture Guardian - Real-Time Scale-Invariant Posture Detector & Decision Engine
Google MediaPipe Pose Landmarker + PostureMLP + Autoencoder Anomali Tespiti.
Çözünürlükten bağımsız filtreleme, zaman tabanlı kayan pencere, SQLite loglama ve Türkçe HUD.
"""

import json
import math
import os
import sys
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from model import PostureAutoencoder, PostureMLP
from storage import PostureStorage

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_PATH = os.path.join(BASE_DIR, "configs", "config.yaml")
CALIB_PATH = os.path.join(BASE_DIR, "configs", "calibration.json")


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_config(cfg):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def _load_ui_font(size=18, bold=False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


class PostureDetector:
    def __init__(self, config=None, storage=None, use_gpu=False):
        self._lock = threading.RLock()
        self.cfg = config or load_config()
        self.device = torch.device("cpu")

        models_dir = os.path.join(BASE_DIR, "models")
        pose_model_path = os.path.join(models_dir, "pose_landmarker_lite.task")
        self.mlp_path = os.path.join(models_dir, "posture_mlp.pth")
        self.ae_path = os.path.join(models_dir, "posture_autoencoder.pth")
        self.norm_path = os.path.join(models_dir, "feature_norm.json")

        # 1. MediaPipe Pose Landmarker (Buffer ile güvenli yükleme)
        ergo = self.cfg.get("ergonomics", {})
        min_conf = float(ergo.get("min_pose_confidence", 0.40))
        with open(pose_model_path, "rb") as f:
            model_buffer = f.read()
        base_options = python.BaseOptions(model_asset_buffer=model_buffer)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            num_poses=3,
            min_pose_detection_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        # 2. PostureMLP Sınıflandırıcı Yükleme
        self.class_names = ["good_posture", "slouching", "leaning"]
        self.mlp = PostureMLP(in_features=6, num_classes=3).to(self.device)
        self.has_mlp = False
        if os.path.exists(self.mlp_path):
            self.mlp.load_state_dict(torch.load(self.mlp_path, map_location=self.device, weights_only=True))
            self.mlp.eval()
            self.has_mlp = True

        # 3. PostureAutoencoder (Anomali) Yükleme
        self.autoencoder = PostureAutoencoder(in_features=6, latent_dim=2).to(self.device)
        self.has_autoencoder = False
        self._load_autoencoder_weights()

        # 4. Z-Score Normalizasyon Parametreleri
        self.feat_mean = np.array([12.9, 0.29, 21.6, 0.11, 0.26, 0.31], dtype=np.float32)
        self.feat_std = np.array([11.6, 0.19, 13.1, 0.11, 0.12, 0.12], dtype=np.float32)
        self._load_norm_stats()

        # 5. Depolama (SQLite)
        db_rel = self.cfg.get("paths", {}).get("db_file", "data/posture_history.db")
        json_rel = self.cfg.get("paths", {}).get("log_file", "data/posture_history.json")
        self.storage = storage or PostureStorage(
            db_path=os.path.join(BASE_DIR, db_rel),
            legacy_json_path=os.path.join(BASE_DIR, json_rel),
        )

        # 6. Konfigürasyon ve Kalibrasyon Yükle
        self._config_mtime = os.path.getmtime(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else 0.0
        self._calib_mtime = os.path.getmtime(CALIB_PATH) if os.path.exists(CALIB_PATH) else 0.0
        self._apply_config(self.cfg)
        self.load_calibration()

        # 7. Zamansal Yumuşatma (EMA) & Zaman Tabanlı Karar Motoru
        self.smooth_tilt = None
        self.smooth_drop = None
        self.smooth_offx = None
        self.smooth_neck = None
        self.consecutive_no_person = 0

        self.history_window = deque()
        self.last_alert_time = 0.0
        self.good_streak_start = None
        self._last_log_time = 0.0
        self._last_logged_class = None

        # HUD Fontları (Önbellekli)
        self._font_title = _load_ui_font(20, bold=True)
        self._font_sub = _load_ui_font(14, bold=False)
        self._font_small = _load_ui_font(12, bold=False)
        self._font_alert = _load_ui_font(22, bold=True)

        print("[+] DeskPosture Gelişmiş Hassasiyetli Dedektör hazır!")

    def _load_autoencoder_weights(self):
        if os.path.exists(self.ae_path):
            self.autoencoder.load_state_dict(
                torch.load(self.ae_path, map_location=self.device, weights_only=True)
            )
            self.autoencoder.eval()
            self.has_autoencoder = True

    def _load_norm_stats(self):
        if os.path.exists(self.norm_path):
            try:
                with open(self.norm_path, "r", encoding="utf-8") as f:
                    norm_data = json.load(f)
                self.feat_mean = np.array(norm_data["mean"], dtype=np.float32)
                self.feat_std = np.array(norm_data["std"], dtype=np.float32)
            except Exception:
                pass

    def _apply_config(self, cfg):
        ergo = cfg.get("ergonomics", {})
        self.min_sw_ratio = float(ergo.get("min_shoulder_width_ratio", 0.15))
        self.min_sw_px = float(ergo.get("min_shoulder_width_px", 80))
        self.neck_forward_thresh = float(ergo.get("neck_forward_angle_threshold", 25.0))
        self.anomaly_thresh = float(ergo.get("autoencoder_anomaly_threshold", 1.80))

        decision_cfg = cfg.get("decision", {})
        self.sustained_bad_seconds = float(decision_cfg.get("sustained_bad_seconds", 8.0))
        self.bad_ratio_threshold = float(decision_cfg.get("bad_posture_ratio", 0.65))
        self.good_recovery_seconds = float(decision_cfg.get("good_recovery_seconds", 3.0))
        self.cooldown_seconds = float(decision_cfg.get("cooldown_seconds", 45.0))
        self.log_interval_seconds = float(decision_cfg.get("log_interval_seconds", 5.0))

    def check_reload(self):
        """Config veya calibration dosyaları dışarıdan değişmişse canlı olarak yeniden yükler."""
        with self._lock:
            if os.path.exists(CONFIG_PATH):
                mtime = os.path.getmtime(CONFIG_PATH)
                if mtime > self._config_mtime:
                    self._config_mtime = mtime
                    self.cfg = load_config()
                    self._apply_config(self.cfg)
                    self.load_calibration()
            if os.path.exists(CALIB_PATH):
                cmtime = os.path.getmtime(CALIB_PATH)
                if cmtime > self._calib_mtime:
                    self._calib_mtime = cmtime
                    self.load_calibration()
                    self._load_autoencoder_weights()

    def load_calibration(self):
        """Kişisel kalibrasyon ayarlarını yükler."""
        ergo = self.cfg.get("ergonomics", {})
        self.tilt_thresh = float(ergo.get("shoulder_tilt_threshold_deg", 12.5))
        self.baseline_drop = float(ergo.get("default_baseline_drop_ratio", 0.44))
        slouch_tol = float(ergo.get("slouch_tolerance_ratio", 0.72))
        self.slouch_thresh = self.baseline_drop * slouch_tol
        self.ideal_vector = None

        if os.path.exists(CALIB_PATH):
            try:
                with open(CALIB_PATH, "r", encoding="utf-8") as f:
                    calib = json.load(f)
                self.baseline_drop = float(calib.get("baseline_drop_ratio", self.baseline_drop))
                self.slouch_thresh = float(calib.get("slouch_threshold", self.baseline_drop * slouch_tol))
                base_tilt = float(calib.get("baseline_tilt_deg", 2.5))
                self.tilt_thresh = float(calib.get("tilt_threshold", max(11.5, base_tilt + 9.5)))
                self.ideal_vector = calib.get("ideal_vector")
            except Exception:
                pass

    def calibrate_from_vectors(self, collected_vectors):
        """Toplanan dik oturuş vektörlerinden kalibrasyon dosyası üretir ve Autoencoder'ı günceller."""
        if not collected_vectors:
            return None

        arr = np.array(collected_vectors, dtype=np.float32)
        base_tilt = float(np.median(arr[:, 0]))
        base_drop = float(np.median(arr[:, 1]))
        base_vector = np.mean(arr, axis=0).tolist()
        slouch_tol = float(self.cfg.get("ergonomics", {}).get("slouch_tolerance_ratio", 0.72))

        calib_data = {
            "timestamp": time.time(),
            "baseline_drop_ratio": round(base_drop, 4),
            "baseline_tilt_deg": round(base_tilt, 2),
            "ideal_vector": [round(float(x), 4) for x in base_vector],
            "slouch_threshold": round(base_drop * slouch_tol, 4),
            "tilt_threshold": round(max(11.5, base_tilt + 9.5), 2),
        }

        os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(calib_data, f, indent=2)

        # Autoencoder'ı kişisel dik duruş vektörüne hafifçe adapte et
        try:
            if self.has_autoencoder:
                scaled = self._scale_features_for_model(arr)
                vec_norm = (scaled - self.feat_mean) / self.feat_std
                vec_tensor = torch.tensor(vec_norm, dtype=torch.float32)
                ae = PostureAutoencoder(in_features=6, latent_dim=2)
                if os.path.exists(self.ae_path):
                    ae.load_state_dict(torch.load(self.ae_path, map_location="cpu", weights_only=True))
                ae.train()
                optimizer = torch.optim.Adam(ae.parameters(), lr=0.002)
                for _ in range(12):
                    optimizer.zero_grad()
                    recon = ae(vec_tensor)
                    loss = torch.nn.MSELoss()(recon, vec_tensor)
                    loss.backward()
                    optimizer.step()
                ae.eval()
                torch.save(ae.state_dict(), self.ae_path)
        except Exception as e:
            print(f"[!] Autoencoder kalibrasyon notu: {e}")

        with self._lock:
            self._calib_mtime = os.path.getmtime(CALIB_PATH)
            self.load_calibration()
            self._load_autoencoder_weights()

        return calib_data

    def quick_calibrate_single(self, feat_vec):
        """Canlı ekranda 'C' tuşuna basıldığında anlık dik oturuşu kalibre eder."""
        return self.calibrate_from_vectors([feat_vec])

    def _scale_features_for_model(self, feat_arr):
        """
        Kişisel kamera açısına göre düşey oranları modelin eğitim dağılımına hizalar.
        feat_arr shape: (6,) veya (N, 6)
        """
        arr = np.array(feat_arr, dtype=np.float32, copy=True)
        scale_drop = 0.48 / max(0.15, float(self.baseline_drop))
        if arr.ndim == 1:
            arr[1] = arr[1] * scale_drop
            arr[4] = arr[4] * scale_drop
            arr[5] = arr[5] * scale_drop
        else:
            arr[:, 1] = arr[:, 1] * scale_drop
            arr[:, 4] = arr[:, 4] * scale_drop
            arr[:, 5] = arr[:, 5] * scale_drop
        return arr

    def extract_landmarks(self, frame_bgr):
        """
        Kareyi analiz ederek SADECE masa başındaki gerçek kullanıcıyı seçer.
        Çözünürlükten bağımsız omuz oranı ve çift omuz görünürlük filtresi uygular.
        """
        h, w = frame_bgr.shape[:2]
        pad_top = int(h * 0.20)
        padded = cv2.copyMakeBorder(frame_bgr, pad_top, 0, 0, 0, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock:
            res = self.landmarker.detect(mp_img)

        if not res.pose_landmarks:
            return None, "no_person"

        min_sw_required = max(pw * self.min_sw_ratio, min(self.min_sw_px, pw * 0.25))
        valid_candidates = []
        for lm in res.pose_landmarks:
            ls = lm[11]
            rs = lm[12]
            nose = lm[0]

            dx = (rs.x - ls.x) * pw
            dy = (rs.y - ls.y) * ph
            sw = math.sqrt(dx**2 + dy**2)
            cx = ((ls.x + rs.x) / 2.0) * pw

            # 1. Masa başı yakınlık kuralı (çözünürlükten bağımsız oran)
            if sw < min_sw_required:
                continue

            # 2. Yatay merkezde olma kuralı
            if cx < (0.10 * pw) or cx > (0.90 * pw):
                continue

            # 3. Görünürlük filtresi (baş ve her iki omuz görünür olmalı)
            if nose.visibility < 0.35 or ls.visibility < 0.35 or rs.visibility < 0.35:
                continue

            valid_candidates.append((sw, lm))

        if not valid_candidates:
            return None, "no_person"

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
                "mid_shoulder": (int(mid_s_x), int(mid_s_y)),
            },
        }
        return data, "detected"

    def predict_frame(self, frame_bgr):
        """Tek bir OpenCV karesini analiz eder ve (sınıf, güven, anomali_skoru, veri) döner."""
        data, status = self.extract_landmarks(frame_bgr)
        with self._lock:
            if status == "no_person":
                self.consecutive_no_person += 1
                if self.consecutive_no_person >= 2:
                    self.smooth_tilt = None
                    self.smooth_drop = None
                    self.smooth_offx = None
                    self.smooth_neck = None
                return "no_person", 1.0, 0.0, None

            self.consecutive_no_person = 0

            # Zamansal Yumuşatma (EMA)
            raw_tilt = data["tilt_deg"]
            raw_drop = data["drop_ratio"]
            raw_offx = data["off_x"]
            raw_neck = data["neck_angle"]

            alpha = 0.45
            if self.smooth_tilt is None:
                self.smooth_tilt = raw_tilt
                self.smooth_drop = raw_drop
                self.smooth_offx = raw_offx
                self.smooth_neck = raw_neck
            else:
                self.smooth_tilt = alpha * raw_tilt + (1.0 - alpha) * self.smooth_tilt
                self.smooth_drop = alpha * raw_drop + (1.0 - alpha) * self.smooth_drop
                self.smooth_offx = alpha * raw_offx + (1.0 - alpha) * self.smooth_offx
                self.smooth_neck = alpha * raw_neck + (1.0 - alpha) * self.smooth_neck

            smoothed_feat = [
                self.smooth_tilt,
                self.smooth_drop,
                self.smooth_neck,
                self.smooth_offx,
                data["ear_dist"],
                data["eye_dist"],
            ]
            data["tilt_deg"] = self.smooth_tilt
            data["drop_ratio"] = self.smooth_drop
            data["off_x"] = self.smooth_offx
            data["neck_angle"] = self.smooth_neck

            # Kalibrasyona göre ölçeklenmiş vektör + Z-score normalizasyon
            scaled_feat = self._scale_features_for_model(smoothed_feat)
            feat_norm = (scaled_feat - self.feat_mean) / self.feat_std
            tensor = torch.tensor(feat_norm, dtype=torch.float32).unsqueeze(0).to(self.device)

            mlp_class = "good_posture"
            mlp_conf = 0.90
            anomaly_score = 0.0

            with torch.no_grad():
                if self.has_mlp:
                    out = self.mlp(tensor)
                    probs = F.softmax(out, dim=1).cpu().numpy()[0]
                    idx = int(np.argmax(probs))
                    mlp_class = self.class_names[idx]
                    mlp_conf = float(probs[idx])

                if self.has_autoencoder:
                    recon = self.autoencoder(tensor)
                    anomaly_score = float(torch.mean((tensor - recon) ** 2).item())

            # Hibrit Karar: Biyomekanik kurallar + PostureMLP + Autoencoder Anomali
            is_truly_leaning = (self.smooth_tilt > 15.0) or (
                self.smooth_tilt > self.tilt_thresh and self.smooth_offx > 0.085
            )
            is_truly_slouching = (self.smooth_drop < self.slouch_thresh) or (
                self.smooth_neck > self.neck_forward_thresh and self.smooth_drop < self.baseline_drop * 0.85
            )

            if is_truly_leaning:
                pred_class = "leaning"
                confidence = max(mlp_conf if mlp_class == "leaning" else 0.92, 0.92)
            elif is_truly_slouching:
                pred_class = "slouching"
                confidence = max(mlp_conf if mlp_class == "slouching" else 0.92, 0.92)
            elif mlp_class != "good_posture" and mlp_conf >= 0.88 and anomaly_score > self.anomaly_thresh:
                # Biyomekanik sınırın hemen üstünde ama hem MLP hem Autoencoder anomali yakaladıysa
                pred_class = mlp_class
                confidence = mlp_conf
            else:
                pred_class = "good_posture"
                confidence = max(mlp_conf if mlp_class == "good_posture" else 0.88, 0.88)

            return pred_class, float(confidence), float(anomaly_score), data

    def update_decision(self, pred_class, confidence, anomaly_score):
        """Zaman tabanlı kayan pencere karar motoru ve periyodik SQLite loglayıcı."""
        now = time.time()
        is_bad = pred_class in ("slouching", "leaning")
        is_active = pred_class != "no_person"

        with self._lock:
            # 1. Eski pencere kayıtlarını temizle (zaman tabanlı pencere)
            cutoff = now - self.sustained_bad_seconds
            while self.history_window and self.history_window[0]["time"] < cutoff:
                self.history_window.popleft()

            if is_active:
                if not is_bad:
                    if self.good_streak_start is None:
                        self.good_streak_start = now
                    # Yeterince uzun süre dik durulduysa eski bozuk pencereyi temizle
                    if (now - self.good_streak_start) >= self.good_recovery_seconds:
                        if any(x["is_bad"] for x in self.history_window):
                            self.history_window.clear()
                        self.last_alert_time = 0.0
                else:
                    self.good_streak_start = None

                self.history_window.append(
                    {
                        "is_bad": is_bad,
                        "class": pred_class,
                        "conf": confidence,
                        "anomaly": anomaly_score,
                        "time": now,
                    }
                )
            else:
                self.good_streak_start = None
                if self.consecutive_no_person >= 3:
                    self.history_window.clear()

            # 2. Zaman tabanlı SQLite loglama (durum değişiminde veya her log_interval_seconds'ta bir)
            if self._last_log_time == 0.0:
                self._last_log_time = now
                self._last_logged_class = pred_class
            else:
                elapsed = now - self._last_log_time
                class_changed = pred_class != self._last_logged_class
                if (is_active and elapsed >= self.log_interval_seconds) or (class_changed and elapsed >= 1.0):
                    # Önceki durumu kendi süresiyle kaydetmemiz en doğrusu; basitlik için mevcut aktif/geçiş süresini sınırla
                    self.storage.append_record(
                        posture_class=pred_class,
                        confidence=confidence,
                        anomaly_score=anomaly_score,
                        is_bad=is_bad,
                        duration_sec=min(elapsed, self.log_interval_seconds * 2.0),
                        timestamp=now,
                    )
                    self._last_log_time = now
                    self._last_logged_class = pred_class

            # 3. Uyarı tetikleme kontrolü
            if not is_active or len(self.history_window) < 3:
                return False, None, {"bad_ratio": 0.0, "window_span": 0.0, "current": pred_class}

            window_span = now - self.history_window[0]["time"]
            min_span = min(self.sustained_bad_seconds * 0.65, 5.0)
            bad_count = sum(1 for item in self.history_window if item["is_bad"])
            bad_ratio = bad_count / len(self.history_window)

            alert_triggered = False
            dominant_issue = None

            if window_span >= min_span and bad_ratio >= self.bad_ratio_threshold:
                if (now - self.last_alert_time) > self.cooldown_seconds:
                    alert_triggered = True
                    self.last_alert_time = now
                    bad_classes = [item["class"] for item in self.history_window if item["is_bad"]]
                    if bad_classes:
                        dominant_issue = max(set(bad_classes), key=bad_classes.count)

            stats = {
                "bad_ratio": bad_ratio,
                "window_span": window_span,
                "window_len": len(self.history_window),
                "current": pred_class,
                "confidence": confidence,
                "anomaly_score": anomaly_score,
            }
            return alert_triggered, dominant_issue, stats

    def draw_hud_frame(self, frame_bgr, pred_class, anomaly, stats, data, mirror=True, calib_banner=False, alert_banner=False):
        """Kare üzerine iskelet çizgilerini ve Türkçe destekli yarı saydam HUD kartını çizer."""
        disp = frame_bgr.copy()
        h, w = disp.shape[:2]

        color_map = {
            "good_posture": (0, 210, 80),
            "slouching": (50, 50, 235),
            "leaning": (0, 150, 255),
            "no_person": (150, 150, 150),
        }
        color = color_map.get(pred_class, (200, 200, 200))

        def _pt(p):
            return (w - p[0], p[1]) if mirror else p

        if mirror:
            disp = cv2.flip(disp, 1)

        # 1. İskelet ve Biyomekanik Çizgiler
        if data is not None and "points" in data:
            pts = data["points"]
            nose = _pt(pts["nose"])
            ls = _pt(pts["left_shoulder"])
            rs = _pt(pts["right_shoulder"])
            mid = _pt(pts["mid_shoulder"])

            cv2.line(disp, ls, rs, color, 3, cv2.LINE_AA)
            cv2.line(disp, mid, nose, color, 2, cv2.LINE_AA)
            cv2.circle(disp, nose, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(disp, ls, 7, color, -1, cv2.LINE_AA)
            cv2.circle(disp, rs, 7, color, -1, cv2.LINE_AA)
            cv2.circle(disp, mid, 5, (0, 240, 240), -1, cv2.LINE_AA)

        # 2. Yarı Saydam HUD Paneli
        card_w = min(w - 24, 490)
        overlay = disp.copy()
        cv2.rectangle(overlay, (12, 12), (12 + card_w, 118), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.78, disp, 0.22, 0, disp)
        cv2.rectangle(disp, (12, 12), (12 + card_w, 118), color, 2)

        # PIL ile net Türkçe metin çizimi
        rgb_pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(rgb_pil)
        rgb_color = (color[2], color[1], color[0])

        status_labels = {
            "good_posture": "DURUŞ: DİK & DENGELİ",
            "slouching": "DURUŞ: KAMBUR (SLOUCHING)",
            "leaning": "DURUŞ: YANA EĞİK (LEANING)",
            "no_person": "MASADA KİMSE YOK",
        }
        draw.text((24, 20), status_labels.get(pred_class, pred_class.upper()), font=self._font_title, fill=rgb_color)

        if data is not None:
            metrics_text = (
                f"Omuz Eğimi: {data['tilt_deg']:.1f}° (Eşik: {self.tilt_thresh:.1f}°)  |  "
                f"Boyun Oranı: {data['drop_ratio']:.2f} (Eşik: {self.slouch_thresh:.2f})"
            )
            sub_text = (
                f"Bozukluk Oranı: %{stats.get('bad_ratio', 0.0)*100:.0f}  |  "
                f"Anomali (MSE): {anomaly:.3f}  |  [C] Kalibre  [M] Ayna  [Q] Çıkış"
            )
            draw.text((24, 54), metrics_text, font=self._font_sub, fill=(230, 235, 240))
            draw.text((24, 82), sub_text, font=self._font_small, fill=(170, 180, 195))
        else:
            draw.text((24, 54), "Masada kimse tespit edilmedi. Alarmlar beklemeye alındı.", font=self._font_sub, fill=(200, 205, 210))
            draw.text((24, 82), "Kamera karşısına oturduğunuzda takip otomatik devam eder.", font=self._font_small, fill=(150, 160, 170))

        if calib_banner:
            bx1, by1, bx2, by2 = w // 2 - 190, h - 66, w // 2 + 190, h - 22
            draw.rounded_rectangle([bx1, by1, bx2, by2], radius=10, fill=(22, 163, 74))
            draw.text((bx1 + 26, by1 + 11), "Yeni İdeal Duruş Kalibre Edildi!", font=self._font_sub, fill=(255, 255, 255))

        if alert_banner:
            ax1, ay1, ax2, ay2 = w // 2 - 210, h // 2 - 34, w // 2 + 210, h // 2 + 34
            draw.rounded_rectangle([ax1, ay1, ax2, ay2], radius=12, fill=(200, 30, 30))
            draw.text((ax1 + 32, ay1 + 19), "LÜTFEN DURUŞUNUZU DİKLEŞTİRİN!", font=self._font_alert, fill=(255, 255, 255))

        return cv2.cvtColor(np.array(rgb_pil), cv2.COLOR_RGB2BGR)

    def run_live_preview(self):
        """Bağımsız Canlı Kamera HUD önizleme penceresini çalıştırır."""
        cam_cfg = self.cfg.get("camera", {})
        cam_idx = int(cam_cfg.get("device_index", 0))
        req_w = int(cam_cfg.get("frame_width", 640))
        req_h = int(cam_cfg.get("frame_height", 480))
        mirror = bool(cam_cfg.get("mirror_preview", True))

        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            print(f"[HATA] Web kamerası (ID: {cam_idx}) açılamadı! Arka plan servisi çalışıyor olabilir.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)

        print("=" * 65)
        print("🎥 DeskPosture Guardian Canlı Takip Başlatıldı.")
        print("   • [C] Tuşu: Mevcut dik oturuşunuzu kalibre eder.")
        print("   • [M] Tuşu: Ayna modunu açar/kapatır.")
        print("   • [Q] Tuşu: Çıkış yapar.")
        print("=" * 65)

        calib_msg_time = 0.0
        alert_msg_time = 0.0
        win_name = "DeskPosture Guardian - Canli Takip"

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            self.check_reload()
            pred_class, conf, anomaly, data = self.predict_frame(frame)
            alert_on, issue, stats = self.update_decision(pred_class, conf, anomaly)
            if alert_on:
                alert_msg_time = time.time()

            now = time.time()
            hud = self.draw_hud_frame(
                frame,
                pred_class,
                anomaly,
                stats,
                data,
                mirror=mirror,
                calib_banner=(now - calib_msg_time) < 2.5,
                alert_banner=(now - alert_msg_time) < 2.5,
            )

            cv2.imshow(win_name, hud)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                mirror = not mirror
            elif key in (ord("c"), ord("C")):
                if data is not None:
                    self.quick_calibrate_single(data["feat_vector"])
                    calib_msg_time = time.time()

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = PostureDetector()
    detector.run_live_preview()
