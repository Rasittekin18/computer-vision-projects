"""
DeskPosture Guardian - Windows System Tray & Floating Widget Background Service
Tek kamera sahipliği, gömülü Tkinter Canlı HUD & 3 saniyelik kalibrasyon,
Toplantı (Sessiz) Modu, 20-20-20 mola hatırlatıcı ve Windows Başlangıç desteği.
"""

import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser

import cv2
from PIL import Image, ImageDraw, ImageTk
import pystray
from pystray import MenuItem as item
import tkinter as tk

sys.path.insert(0, os.path.dirname(__file__))
from alert_manager import AlertManager
from detector import BASE_DIR, PostureDetector, load_config
from floating_widget import FloatingPostureWidget

STARTUP_VBS_NAME = "DeskPostureGuardian.vbs"


def get_startup_vbs_path():
    appdata = os.environ.get("APPDATA", "")
    return os.path.join(appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Startup", STARTUP_VBS_NAME)


def is_autostart_enabled():
    return os.path.exists(get_startup_vbs_path())


def toggle_autostart():
    vbs_path = get_startup_vbs_path()
    if os.path.exists(vbs_path):
        try:
            os.remove(vbs_path)
            return False
        except Exception:
            return True
    try:
        os.makedirs(os.path.dirname(vbs_path), exist_ok=True)
        pythonw_exe = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        if not os.path.exists(pythonw_exe):
            pythonw_exe = sys.executable
        main_py = os.path.join(BASE_DIR, "main.py")
        vbs_content = (
            'Set WshShell = CreateObject("WScript.Shell")\n'
            f'WshShell.CurrentDirectory = "{BASE_DIR}"\n'
            f'WshShell.Run """{pythonw_exe}"" ""{main_py}""", 0, False\n'
        )
        with open(vbs_path, "w", encoding="utf-8") as f:
            f.write(vbs_content)
        return True
    except Exception:
        return False


def acquire_single_instance_mutex():
    """Aynı anda iki arka plan servisinin kamerayı kilitlemesini engeller."""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, "Global\\DeskPostureGuardianSingletonMutex")
        last_err = kernel32.GetLastError()
        if last_err == 183:  # ERROR_ALREADY_EXISTS
            return None
        return handle
    except Exception:
        return True


def is_port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except Exception:
        return False


def create_tray_icon_image(color="green"):
    """Sistem tepsisi için ergonomik insan/sandalye simgesi üretir."""
    img = Image.new("RGBA", (64, 64), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    palette = {
        "green": (22, 163, 74, 255),
        "red": (220, 38, 38, 255),
        "orange": (234, 88, 12, 255),
        "gray": (120, 130, 145, 255),
        "blue": (2, 132, 199, 255),
    }
    fill_color = palette.get(color, palette["green"])

    draw.ellipse((22, 6, 42, 26), fill=fill_color)
    draw.rounded_rectangle((24, 28, 40, 54), radius=4, fill=fill_color)
    draw.rectangle((14, 52, 50, 58), fill=(80, 80, 90, 255))
    return img


class DeskPostureTrayApp:
    def __init__(self):
        self.config = load_config()
        self.detector = PostureDetector(config=self.config)
        self.alert_mgr = AlertManager(config=self.config)

        self.is_running = True
        self.is_paused = False
        self.icon = None
        self.worker_thread = None
        self.dashboard_proc = None

        self.current_posture = "no_person"
        self.bad_ratio = 0.0
        self.today_score = None
        self.active_sitting_sec = 0.0
        self.away_sec = 0.0
        self._last_score_refresh = 0.0
        self._last_tray_color = None

        # Gömülü HUD ve Kalibrasyon Durumu (Tek kamera sahipliği)
        self.hud_win = None
        self.hud_img_label = None
        self.hud_status_label = None
        self.hud_photo = None
        self.hud_open = False
        self.mirror_preview = bool(self.config.get("camera", {}).get("mirror_preview", True))

        self.calibrating = False
        self.calib_vectors = []
        self.calib_start_time = 0.0
        self.calib_banner_until = 0.0
        self.alert_banner_until = 0.0

        widget_opacity = self.config.get("widget", {}).get("opacity", 0.93)
        self.widget = FloatingPostureWidget(
            on_calibrate_callback=self._start_calibration,
            on_pause_callback=self._on_widget_pause,
            on_live_callback=self._open_live_preview,
            on_dashboard_callback=self._open_dashboard,
            on_dnd_callback=self._set_dnd,
            on_exit_callback=self._exit_app,
            opacity=widget_opacity,
        )
        if not self.config.get("widget", {}).get("enable", True):
            self.widget.root.withdraw()

    def start(self):
        self.worker_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.worker_thread.start()

        menu = pystray.Menu(
            item(lambda text: self._tray_header_text(), lambda: None, enabled=False),
            pystray.Menu.SEPARATOR,
            item(lambda text: "▶ Devam Et" if self.is_paused else "⏸ Duraklat", self._toggle_pause),
            item(
                lambda text: (
                    f"🔔 Sessiz Modu Kapat ({self.alert_mgr.dnd_remaining_minutes()} dk)"
                    if self.alert_mgr.is_dnd_active()
                    else "🔇 Toplantı Modu (30 dk Sessiz)"
                ),
                self._toggle_dnd_30m,
            ),
            item("🪟 Yüzen Rozeti Göster / Gizle", self._toggle_widget_visibility),
            item("📷 Canlı Önizlemeyi Aç (HUD)", self._open_live_preview),
            item("🎯 3 Saniyede Kalibre Et", self._start_calibration),
            item("📊 Ergonomi Paneli (Dashboard)", self._open_dashboard),
            pystray.Menu.SEPARATOR,
            item(
                "🚀 Windows Açılışında Başlat",
                self._toggle_autostart,
                checked=lambda item_ref: is_autostart_enabled(),
            ),
            item("🔔 Test Uyarısı Çal", self._test_notification),
            pystray.Menu.SEPARATOR,
            item("❌ Çıkış", self._exit_app),
        )

        self.icon = pystray.Icon(
            "DeskPosture_Guardian",
            create_tray_icon_image("gray"),
            "DeskPosture Guardian: Başlatılıyor...",
            menu,
        )
        self.alert_mgr.set_tray_notifier(self._tray_notify)

        self.icon.run_detached()
        print("[+] DeskPosture Guardian sistem tepsisinde ve yüzen rozetle aktif!")

        try:
            self.widget.run()
        except KeyboardInterrupt:
            self._exit_app()

    def _tray_header_text(self):
        score_str = f"{self.today_score}/100" if self.today_score is not None else "--"
        sit_min = int(self.active_sitting_sec // 60)
        return f"Skor: {score_str} | Kesintisiz: {sit_min} dk"

    def _tray_notify(self, message, title):
        if self.icon:
            self.icon.notify(message, title)

    def _monitor_loop(self):
        cam_cfg = self.config.get("camera", {})
        cam_idx = int(cam_cfg.get("device_index", 0))
        req_w = int(cam_cfg.get("frame_width", 640))
        req_h = int(cam_cfg.get("frame_height", 480))

        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)

        last_loop_ts = time.time()

        while self.is_running:
            now = time.time()
            dt = max(0.0, min(now - last_loop_ts, 5.0))
            last_loop_ts = now

            # Konfigürasyon / Kalibrasyon canlı yenileme
            self.detector.check_reload()
            if self.detector.cfg is not self.config:
                self.config = self.detector.cfg
                self.alert_mgr.update_config(self.config)

            if self.is_paused and not self.hud_open:
                self.widget.update_status("paused")
                time.sleep(0.8)
                continue

            if not cap.isOpened():
                cap.open(cam_idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.open(cam_idx)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                time.sleep(2.0)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.5)
                continue

            try:
                pred_class, conf, anomaly, data = self.detector.predict_frame(frame)

                # Kalibrasyon modu aktifse vektörleri topla
                if self.calibrating:
                    self._handle_calibration_step(frame, data)
                    time.sleep(0.05)
                    continue

                if not self.is_paused:
                    alert_on, dominant_issue, stats = self.detector.update_decision(pred_class, conf, anomaly)
                    self.current_posture = pred_class
                    self.bad_ratio = stats.get("bad_ratio", 0.0)

                    # Oturma & Mola sayacı güncellemesi
                    self._update_sitting_and_breaks(pred_class, dt)

                    # Her 10 saniyede bir günlük skoru SQLite'tan tazele
                    if (now - self._last_score_refresh) >= 10.0:
                        self._last_score_refresh = now
                        score, _ = self.detector.storage.get_today_score()
                        self.today_score = score

                    dnd_rem = self.alert_mgr.dnd_remaining_minutes()
                    self.widget.update_status(pred_class, today_score=self.today_score, dnd_minutes=dnd_rem)
                    self._update_tray_icon(pred_class, stats)

                    if alert_on:
                        if self.alert_mgr.trigger_alert(dominant_issue=dominant_issue):
                            self.alert_banner_until = now + 2.5
                else:
                    stats = {"bad_ratio": 0.0}

                # HUD Penceresi açıksa kareyi Tkinter'a aktar
                if self.hud_open:
                    hud_bgr = self.detector.draw_hud_frame(
                        frame,
                        pred_class,
                        anomaly,
                        stats,
                        data,
                        mirror=self.mirror_preview,
                        calib_banner=(now < self.calib_banner_until),
                        alert_banner=(now < self.alert_banner_until),
                    )
                    self._push_hud_frame(hud_bgr)

            except Exception as e:
                print(f"[HATA] Çıkarım döngüsü hatası: {e}")

            if self.hud_open:
                time.sleep(0.05)
            elif self.current_posture == "no_person":
                idle_int = float(self.config.get("camera", {}).get("idle_interval_seconds", 1.5))
                time.sleep(idle_int)
            else:
                active_int = float(self.config.get("camera", {}).get("check_interval_seconds", 0.5))
                time.sleep(active_int)

        cap.release()

    def _handle_calibration_step(self, frame, data):
        elapsed = time.time() - self.calib_start_time
        if data is not None:
            self.calib_vectors.append(data["feat_vector"])

        progress = min(1.0, max(len(self.calib_vectors) / 25.0, elapsed / 3.5))
        disp = cv2.flip(frame, 1) if self.mirror_preview else frame.copy()
        h, w = disp.shape[:2]
        cv2.rectangle(disp, (30, h - 75), (w - 30, h - 35), (25, 30, 40), -1)
        bar_w = int((w - 60) * progress)
        cv2.rectangle(disp, (30, h - 75), (30 + bar_w, h - 35), (14, 165, 233), -1)
        if self.hud_open:
            self._push_hud_frame(disp, status_override=f"Dik oturun! Kalibre ediliyor... %{int(progress * 100)}")

        if len(self.calib_vectors) >= 25 or elapsed >= 4.0:
            self.calibrating = False
            if len(self.calib_vectors) >= 10:
                res = self.detector.calibrate_from_vectors(self.calib_vectors)
                self.calib_banner_until = time.time() + 3.0
                if res:
                    self._tray_notify(
                        f"Kişisel dik duruş kaydedildi (Boyun eşiği: {res['slouch_threshold']:.2f}).",
                        "DeskPosture - Kalibrasyon Tamam",
                    )
            else:
                self._tray_notify(
                    "Yüz ve omuzlar net algılanamadı. Lütfen ışığı kontrol edip tekrar deneyin.",
                    "DeskPosture - Kalibrasyon Başarısız",
                )
            self.calib_vectors = []

    def _update_sitting_and_breaks(self, pred_class, dt):
        breaks_cfg = self.config.get("breaks", {})
        enable_breaks = bool(breaks_cfg.get("enable_break_reminder", True))
        eye_interval_sec = float(breaks_cfg.get("eye_break_interval_minutes", 20)) * 60.0
        away_reset_sec = float(breaks_cfg.get("away_reset_seconds", 120))

        if pred_class == "no_person":
            self.away_sec += dt
            if self.away_sec >= away_reset_sec:
                self.active_sitting_sec = 0.0
        else:
            self.away_sec = 0.0
            self.active_sitting_sec += dt
            if enable_breaks and eye_interval_sec > 0 and self.active_sitting_sec >= eye_interval_sec:
                if self.alert_mgr.trigger_break_reminder(self.active_sitting_sec / 60.0):
                    self.active_sitting_sec = 0.0

    def _update_tray_icon(self, pred_class, stats):
        if not self.icon:
            return
        color_key = {
            "no_person": "gray",
            "good_posture": "green",
            "leaning": "orange",
            "slouching": "red",
        }.get(pred_class, "gray")

        if color_key != self._last_tray_color:
            self.icon.icon = create_tray_icon_image(color_key)
            self._last_tray_color = color_key

        if pred_class == "no_person":
            status_str = "DeskPosture: Masada Kimse Yok"
        elif pred_class == "good_posture":
            status_str = f"DeskPosture: Dik & Dengeli (Skor: {self.today_score or '--'})"
        elif pred_class == "leaning":
            status_str = f"DeskPosture: Yana Eğik (%{stats.get('bad_ratio', 0)*100:.0f})"
        else:
            status_str = f"DeskPosture: KAMBUR! (%{stats.get('bad_ratio', 0)*100:.0f})"
        self.icon.title = status_str

    # --- Gömülü Tkinter HUD Penceresi ---

    def _open_live_preview(self):
        self.widget.root.after(0, self._show_hud_window)

    def _show_hud_window(self):
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.deiconify()
            self.hud_win.lift()
            self.hud_open = True
            return

        win = tk.Toplevel(self.widget.root)
        win.title("DeskPosture Guardian - Canlı Kamera HUD")
        win.configure(bg="#0f172a")
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", self._close_hud_window)

        self.hud_img_label = tk.Label(win, bg="#0f172a", text="Kamera hazırlanıyor...", fg="#cbd5e1", width=80, height=28)
        self.hud_img_label.pack(padx=10, pady=(10, 6))

        bar = tk.Frame(win, bg="#1e293b")
        bar.pack(fill="x", padx=10, pady=(0, 10))

        self.hud_status_label = tk.Label(
            bar, text="Canlı Takip Aktif", bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 9, "bold")
        )
        self.hud_status_label.pack(side="left", padx=10, pady=8)

        tk.Button(
            bar, text="✖ Kapat", command=self._close_hud_window, bg="#dc2626", fg="white", relief="flat", padx=10
        ).pack(side="right", padx=6, pady=6)
        tk.Button(
            bar, text="🪞 Ayna", command=self._toggle_mirror, bg="#334155", fg="white", relief="flat", padx=10
        ).pack(side="right", padx=4, pady=6)
        tk.Button(
            bar, text="🎯 3 sn Kalibre Et", command=self._start_calibration, bg="#0284c7", fg="white", relief="flat", padx=10
        ).pack(side="right", padx=4, pady=6)

        self.hud_win = win
        self.hud_open = True

    def _close_hud_window(self):
        self.hud_open = False
        if self.hud_win is not None:
            try:
                self.hud_win.destroy()
            except Exception:
                pass
            self.hud_win = None
            self.hud_img_label = None

    def _toggle_mirror(self):
        self.mirror_preview = not self.mirror_preview

    def _push_hud_frame(self, bgr_frame, status_override=None):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        def _update():
            if not self.hud_open or self.hud_img_label is None or not self.hud_win.winfo_exists():
                return
            self.hud_photo = ImageTk.PhotoImage(image=pil_img)
            self.hud_img_label.config(image=self.hud_photo, text="", width=pil_img.width, height=pil_img.height)
            if status_override and self.hud_status_label is not None:
                self.hud_status_label.config(text=status_override)
            elif self.hud_status_label is not None:
                self.hud_status_label.config(text=f"Durum: {self.current_posture} | Bugün Skor: {self.today_score or '--'}")

        try:
            self.widget.root.after(0, _update)
        except Exception:
            pass

    def _start_calibration(self):
        self.widget.root.after(0, self._begin_calibration_ui)

    def _begin_calibration_ui(self):
        self._show_hud_window()
        self.calib_vectors = []
        self.calib_start_time = time.time()
        self.calibrating = True
        self.widget.update_status("calibrating")

    # --- Menü & Durum Kontrolleri ---

    def _toggle_pause(self):
        self.is_paused = not self.is_paused
        self.widget.set_paused_state(self.is_paused)
        if self.icon:
            if self.is_paused:
                self.icon.icon = create_tray_icon_image("gray")
                self.icon.title = "DeskPosture: Duraklatıldı"
            else:
                self.icon.icon = create_tray_icon_image("green")
                self.icon.title = "DeskPosture: Aktif"
            self._last_tray_color = "gray" if self.is_paused else "green"

    def _on_widget_pause(self, is_paused):
        self.is_paused = is_paused
        if self.icon:
            self.icon.icon = create_tray_icon_image("gray" if is_paused else "green")
            self.icon.title = "DeskPosture: Duraklatıldı" if is_paused else "DeskPosture: Aktif"

    def _set_dnd(self, minutes):
        if minutes and minutes > 0:
            self.alert_mgr.set_dnd(minutes)
        else:
            self.alert_mgr.clear_dnd()

    def _toggle_dnd_30m(self):
        if self.alert_mgr.is_dnd_active():
            self.alert_mgr.clear_dnd()
        else:
            self.alert_mgr.set_dnd(30)

    def _toggle_widget_visibility(self):
        self.widget.toggle_visibility()

    def _open_dashboard(self):
        if is_port_open("127.0.0.1", 8501):
            webbrowser.open("http://localhost:8501")
            return
        dash_path = os.path.join(BASE_DIR, "dashboard.py")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.dashboard_proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", dash_path, "--server.headless", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        threading.Thread(target=self._wait_and_open_dashboard, daemon=True).start()

    def _wait_and_open_dashboard(self):
        for _ in range(25):
            if is_port_open("127.0.0.1", 8501):
                webbrowser.open("http://localhost:8501")
                return
            time.sleep(0.35)
        webbrowser.open("http://localhost:8501")

    def _toggle_autostart(self):
        enabled = toggle_autostart()
        msg = (
            "Windows açılışında otomatik başlatma etkinleştirildi."
            if enabled
            else "Windows açılışında otomatik başlatma kapatıldı."
        )
        self._tray_notify(msg, "DeskPosture Ayar")

    def _test_notification(self):
        self.alert_mgr.trigger_alert(dominant_issue="slouching", force=True)

    def _exit_app(self):
        self.is_running = False
        self.hud_open = False
        try:
            if self.icon:
                self.icon.stop()
        except Exception:
            pass
        if self.dashboard_proc is not None and self.dashboard_proc.poll() is None:
            try:
                self.dashboard_proc.terminate()
            except Exception:
                pass
        self.widget.safe_destroy()


if __name__ == "__main__":
    mutex = acquire_single_instance_mutex()
    if mutex is None:
        print("[!] DeskPosture Guardian zaten arka planda çalışıyor!")
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                "DeskPosture Guardian zaten sistem tepsisinde çalışıyor.\nSağ alttaki simgeden kontrol edebilirsiniz.",
                "DeskPosture Guardian",
                0x40,
            )
        except Exception:
            pass
        sys.exit(0)

    app = DeskPostureTrayApp()
    app.start()
