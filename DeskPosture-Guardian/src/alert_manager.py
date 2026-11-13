"""
DeskPosture Guardian - Windows Alert & Notification Manager
Masaüstü bildirimleri (Tray Native Notify + WinRT Toast Fallback) ve hafif sesli uyarılar.
Günlük kullanım için Toplantı/Sessiz Mod (DND) ve mola hatırlatıcı desteği içerir.
"""

import html
import subprocess
import threading
import time
import winsound


class AlertManager:
    def __init__(self, config=None, tray_notify_callback=None):
        self.config = config or {}
        self.tray_notify_callback = tray_notify_callback
        self._lock = threading.Lock()

        self.last_alert_time = 0.0
        self.last_break_alert_time = 0.0
        self.dnd_until = 0.0  # 0 => kapalı, float('inf') => süresiz, timestamp => süreli

        self.issue_messages = {
            "slouching": "Kambur duruş tespit edildi! Lütfen sırtınızı ve omurganızı dikleştirin.",
            "leaning": "Yana eğik oturduğunuz fark edildi. Lütfen omurganızı merkeze alın.",
            "too_close": "Ekrana çok yakınsınız! Gözlerinizi korumak için biraz geri yaslanın.",
            "anomaly": "Duruşunuz kalibre edilen dik pozisyondan saptı. Lütfen oturuşunuzu düzeltin.",
            "default": "Duruşunuz bozuldu! Lütfen dik oturun ve derin bir nefes alın.",
        }

        self.update_config(self.config)

    def update_config(self, config):
        """Konfigürasyon değişikliklerini canlı olarak uygular."""
        self.config = config or {}
        alert_cfg = self.config.get("alerts", {})
        self.enable_sound = bool(alert_cfg.get("enable_sound", True))
        self.enable_toast = bool(alert_cfg.get("enable_toast", True))
        self.default_title = str(alert_cfg.get("toast_title", "DeskPosture Ergonomi Asistanı"))
        self.cooldown = float(self.config.get("decision", {}).get("cooldown_seconds", 45))

    def set_tray_notifier(self, callback):
        self.tray_notify_callback = callback

    def set_dnd(self, minutes=30):
        """Belirtilen dakika boyunca (veya None/0 ise süresiz) sessiz moda alır."""
        if minutes is None or minutes <= 0:
            self.dnd_until = float("inf")
        else:
            self.dnd_until = time.time() + float(minutes) * 60.0

    def clear_dnd(self):
        self.dnd_until = 0.0

    def is_dnd_active(self):
        if self.dnd_until == 0.0:
            return False
        if self.dnd_until == float("inf"):
            return True
        if time.time() < self.dnd_until:
            return True
        self.dnd_until = 0.0
        return False

    def dnd_remaining_minutes(self):
        if not self.is_dnd_active():
            return 0
        if self.dnd_until == float("inf"):
            return -1
        return max(1, int((self.dnd_until - time.time()) / 60.0) + 1)

    def reset_cooldown(self):
        """Kullanıcı dik duruşu koruduğunda bekleme süresini sıfırlar."""
        self.last_alert_time = 0.0

    def trigger_alert(self, dominant_issue=None, force=False):
        """Duruş bozukluğu uyarısını asenkron tetikler."""
        if not force and self.is_dnd_active():
            return False

        now = time.time()
        with self._lock:
            if not force and (now - self.last_alert_time < self.cooldown):
                return False
            self.last_alert_time = now

        msg = self.issue_messages.get(dominant_issue, self.issue_messages["default"])
        threading.Thread(
            target=self._notify_worker,
            args=(self.default_title, msg, self.enable_sound),
            daemon=True,
        ).start()
        return True

    def trigger_break_reminder(self, minutes_sat):
        """20-20-20 göz ve omurga dinlendirme hatırlatıcısı gönderir."""
        if self.is_dnd_active():
            return False
        now = time.time()
        with self._lock:
            if (now - self.last_break_alert_time) < 600:
                return False
            self.last_break_alert_time = now

        title = "DeskPosture - Mola Zamanı (20-20-20)"
        msg = f"{int(minutes_sat)} dakikadır aralıksız oturuyorsunuz. 20 saniye uzağa bakın ve omuzlarınızı esnetin."
        threading.Thread(
            target=self._notify_worker,
            args=(title, msg, self.enable_sound),
            daemon=True,
        ).start()
        return True

    def _notify_worker(self, title, message, play_sound):
        if play_sound:
            self._play_gentle_chime()

        if self.enable_toast:
            sent = False
            if self.tray_notify_callback is not None:
                try:
                    self.tray_notify_callback(message, title)
                    sent = True
                except Exception:
                    sent = False

            if not sent:
                self._send_winrt_toast(title, message)

    @staticmethod
    def _play_gentle_chime():
        try:
            winsound.Beep(523, 110)  # C5 yumuşak nota
            time.sleep(0.04)
            winsound.Beep(659, 150)  # E5 yumuşak nota
        except Exception:
            try:
                winsound.MessageBeep(winsound.MB_OK)
            except Exception:
                pass

    @staticmethod
    def _send_winrt_toast(title, message):
        """Windows 10/11 WinRT Toast bildirimi (plyer olmadan güvenli)."""
        safe_title = html.escape(str(title))
        safe_msg = html.escape(str(message))
        ps_script = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
            "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null;"
            f"$xml = '<toast><visual><binding template=\"ToastText02\"><text id=\"1\">{safe_title}</text><text id=\"2\">{safe_msg}</text></binding></visual></toast>';"
            "$doc = New-Object Windows.Data.Xml.Dom.XmlDocument;"
            "$doc.LoadXml($xml);"
            "$toast = [Windows.UI.Notifications.ToastNotification]::new($doc);"
            "$appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast);"
        )
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=creation_flags,
            )
        except Exception:
            pass


if __name__ == "__main__":
    mgr = AlertManager()
    print("Test uyarısı gönderiliyor...")
    mgr.trigger_alert(dominant_issue="slouching", force=True)
    time.sleep(2.5)
    print("Test tamamlandı.")
