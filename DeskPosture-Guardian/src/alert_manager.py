"""
DeskPosture Guardian - Windows Alert & Notification Manager
Masaüstü bildirimleri (Windows Toast) ve hafif sesli uyarıları yönetir.
"""

import time
import winsound
import threading
from plyer import notification

class AlertManager:
    def __init__(self, config=None):
        self.config = config or {}
        alert_cfg = self.config.get("alerts", {})
        self.enable_sound = alert_cfg.get("enable_sound", True)
        self.enable_toast = alert_cfg.get("enable_toast", True)
        self.default_title = alert_cfg.get("toast_title", "🪑 DeskPosture Guardian")
        
        self.last_alert_time = 0.0
        self.cooldown = self.config.get("decision", {}).get("cooldown_seconds", 15)

        # Hata mesajı eşlemeleri
        self.issue_messages = {
            "slouching": "Kambur duruş tespit edildi! Lütfen sırtınızı ve omurganızı dikleştirin.",
            "leaning": "Yana eğik oturduğunuz fark edildi. Lütfen omurganızı merkeze alın.",
            "too_close": "Ekrana çok yakınsınız! Lütfen gözlerinizi korumak için arkaya yaslanın.",
            "default": "Duruşunuz bozuldu! Lütfen dik oturun ve derin bir nefes alın."
        }

    def reset_cooldown(self):
        """Kullanıcı duruşunu düzelttiğinde bekleme süresini sıfırlar."""
        self.last_alert_time = 0.0

    def trigger_alert(self, dominant_issue=None, force=False):
        """Duruş bozukluğu uyarısını asenkron tetikler."""
        now = time.time()
        if not force and (now - self.last_alert_time < self.cooldown):
            return False

        self.last_alert_time = now
        msg = self.issue_messages.get(dominant_issue, self.issue_messages["default"])

        # Thread içinde ses ve bildirimi çalıştır (ana akışı kilitlemesin)
        threading.Thread(target=self._notify_worker, args=(msg,), daemon=True).start()
        return True

    def _notify_worker(self, message):
        # 1. Ses Çal (Hafif ve nazik ton)
        if self.enable_sound:
            try:
                # 600 Hz 150ms ardından 800 Hz 200ms melodik çift ses
                winsound.Beep(600, 150)
                time.sleep(0.05)
                winsound.Beep(850, 200)
            except Exception:
                try:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                except Exception:
                    pass

        # 2. Windows Masaüstü Bildirimi
        if self.enable_toast:
            try:
                notification.notify(
                    title=self.default_title,
                    message=message,
                    app_name="DeskPosture Guardian",
                    timeout=5
                )
            except Exception as e:
                print(f"[UYARI] Masaüstü bildirimi gönderilemedi: {e}")

if __name__ == "__main__":
    mgr = AlertManager()
    print("Test uyarısı gönderiliyor...")
    mgr.trigger_alert(dominant_issue="slouching", force=True)
    time.sleep(2)
    print("Test tamamlandı.")

