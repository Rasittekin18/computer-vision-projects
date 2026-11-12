"""
DeskPosture Guardian - Always-On-Top Floating Status Widget
Masaüstünde her zaman en üstte duran, kullanıcının istediği yere sürükleyebileceği,
arka planda çalışırken anlık dik/kambur durumunu gösteren hafif (Tkinter) mini rozet.
"""

import sys
import os
import tkinter as tk
from tkinter import font as tkfont
import subprocess

class FloatingPostureWidget:
    def __init__(self, on_calibrate_callback=None, on_pause_callback=None, on_live_callback=None):
        self.root = tk.Tk()
        self.root.title("DeskPosture Status")
        
        # Pencere boyutları ve başlangıç konumu (Ekranın sağ üst köşesi)
        self.width = 175
        self.height = 36
        screen_w = self.root.winfo_screenwidth()
        start_x = screen_w - self.width - 25
        start_y = 35
        self.root.geometry(f"{self.width}x{self.height}+{start_x}+{start_y}")

        # Çerçevesiz ve her zaman en üstte
        self.root.overrideredirect(True)
        self.root.wm_attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", 0.93)
        except Exception:
            pass

        self.on_calibrate = on_calibrate_callback
        self.on_pause = on_pause_callback
        self.on_live = on_live_callback

        self.is_paused = False
        self.current_state = "no_person"

        # Tema Renkleri
        self.colors = {
            "good_posture": {"bg": "#1e7e34", "fg": "#ffffff", "text": "●  DİK & DENGELİ"},
            "slouching":    {"bg": "#c82333", "fg": "#ffffff", "text": "⚠️  KAMBUR!"},
            "leaning":      {"bg": "#d39e00", "fg": "#ffffff", "text": "⚠️  YANA EĞİK!"},
            "no_person":    {"bg": "#343a40", "fg": "#adb5bd", "text": "⚪  MASADA YOK"},
            "paused":       {"bg": "#495057", "fg": "#f8f9fa", "text": "⏸️  DURAKLATILDI"}
        }

        # Ana Etiket
        self.font = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self.label = tk.Label(
            self.root,
            text=self.colors["no_person"]["text"],
            bg=self.colors["no_person"]["bg"],
            fg=self.colors["no_person"]["fg"],
            font=self.font,
            cursor="fleur",
            relief="flat",
            bd=0
        )
        self.label.pack(fill="both", expand=True)

        # Fare Sürükleme Olayları (Drag & Drop)
        self.start_x = 0
        self.start_y = 0
        self.label.bind("<Button-1>", self._start_drag)
        self.label.bind("<B1-Motion>", self._on_drag)
        self.label.bind("<Double-Button-1>", self._on_double_click)
        self.label.bind("<Button-3>", self._show_context_menu)

        # Sağ Tık Menüsü
        self.menu = tk.Menu(self.root, tearoff=0)
        self.menu.add_command(label="📷 Canlı Kamerayı Aç (HUD)", command=self._trigger_live)
        self.menu.add_command(label="🎯 Duruşu Kalibre Et (C)", command=self._trigger_calibrate)
        self.menu.add_command(label="📊 Ergonomi Paneli (Dashboard)", command=self._trigger_dashboard)
        self.menu.add_separator()
        self.menu.add_command(label="⏸️ Duraklat / Devam Et", command=self._trigger_pause)
        self.menu.add_separator()
        self.menu.add_command(label="❌ Rozeti Kapat", command=self.root.destroy)

        # Yanıp sönme (Pulse) animasyonu durumu
        self.pulse_state = False

    def _start_drag(self, event):
        self.start_x = event.x
        self.start_y = event.y

    def _on_drag(self, event):
        deltax = event.x - self.start_x
        deltay = event.y - self.start_y
        x = self.root.winfo_x() + deltax
        y = self.root.winfo_y() + deltay
        self.root.geometry(f"+{x}+{y}")

    def _show_context_menu(self, event):
        self.menu.post(event.x_root, event.y_root)

    def _on_double_click(self, event):
        self._trigger_live()

    def _trigger_live(self):
        if self.on_live:
            self.on_live()
        else:
            main_py = os.path.join(os.path.dirname(__file__), "..", "main.py")
            subprocess.Popen([sys.executable, main_py, "--live"])

    def _trigger_calibrate(self):
        if self.on_calibrate:
            self.on_calibrate()
        else:
            calib_py = os.path.join(os.path.dirname(__file__), "..", "calibrate.py")
            subprocess.Popen([sys.executable, calib_py])

    def _trigger_dashboard(self):
        dash_py = os.path.join(os.path.dirname(__file__), "..", "dashboard.py")
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", dash_py])

    def _trigger_pause(self):
        self.is_paused = not self.is_paused
        if self.on_pause:
            self.on_pause(self.is_paused)
        if self.is_paused:
            self.update_status("paused")

    def update_status(self, state_name):
        """Thread-safe durum güncellemesi."""
        self.root.after(0, self._apply_status, state_name)

    def _apply_status(self, state_name):
        if self.is_paused and state_name != "paused":
            return

        self.current_state = state_name
        style = self.colors.get(state_name, self.colors["no_person"])
        
        # Kamburken dikkat çeken hafif yanıp sönme
        if state_name == "slouching":
            self.pulse_state = not self.pulse_state
            bg_color = "#bd2130" if self.pulse_state else "#dc3545"
            self.label.config(text=style["text"], bg=bg_color, fg=style["fg"])
        else:
            self.label.config(text=style["text"], bg=style["bg"], fg=style["fg"])

    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    widget = FloatingPostureWidget()
    # Test değişimi
    widget.root.after(2000, lambda: widget.update_status("good_posture"))
    widget.root.after(4000, lambda: widget.update_status("slouching"))
    widget.root.after(6000, lambda: widget.update_status("leaning"))
    widget.run()

