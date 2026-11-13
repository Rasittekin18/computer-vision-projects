"""
DeskPosture Guardian - Always-On-Top Floating Status Widget
Masaüstünde her zaman en üstte duran, konumu hatırlayan, sürüklenebilir mini durum rozeti.
Tüm güncellemeler Tkinter ana iş parçacığı üzerinden thread-safe olarak yürütülür.
"""

import json
import os
import subprocess
import sys
import tkinter as tk
from tkinter import font as tkfont

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE_PATH = os.path.join(BASE_DIR, "configs", "widget_state.json")


class FloatingPostureWidget:
    def __init__(
        self,
        on_calibrate_callback=None,
        on_pause_callback=None,
        on_live_callback=None,
        on_dashboard_callback=None,
        on_dnd_callback=None,
        on_exit_callback=None,
        opacity=0.93,
    ):
        self.root = tk.Tk()
        self.root.title("DeskPosture Status")

        self.width = 215
        self.height = 38
        start_x, start_y = self._load_position()
        self.root.geometry(f"{self.width}x{self.height}+{start_x}+{start_y}")

        self.root.overrideredirect(True)
        self.root.wm_attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", float(opacity))
        except Exception:
            pass

        self.on_calibrate = on_calibrate_callback
        self.on_pause = on_pause_callback
        self.on_live = on_live_callback
        self.on_dashboard = on_dashboard_callback
        self.on_dnd = on_dnd_callback
        self.on_exit = on_exit_callback

        self.is_paused = False
        self.is_dnd = False
        self.dnd_minutes = 0
        self.today_score = None
        self.current_state = "no_person"
        self.pulse_state = False

        self.colors = {
            "good_posture": {"bg": "#15803d", "fg": "#ffffff", "text": "● DİK & DENGELİ"},
            "slouching": {"bg": "#b91c1c", "fg": "#ffffff", "text": "⚠ KAMBUR!"},
            "leaning": {"bg": "#d97706", "fg": "#ffffff", "text": "⚠ YANA EĞİK!"},
            "no_person": {"bg": "#334155", "fg": "#cbd5e1", "text": "○ MASADA YOK"},
            "paused": {"bg": "#475569", "fg": "#f8fafc", "text": "⏸ DURAKLATILDI"},
            "calibrating": {"bg": "#0284c7", "fg": "#ffffff", "text": "◎ KALİBRE EDİLİYOR..."},
        }

        self.font = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self.label = tk.Label(
            self.root,
            text=self.colors["no_person"]["text"],
            bg=self.colors["no_person"]["bg"],
            fg=self.colors["no_person"]["fg"],
            font=self.font,
            cursor="fleur",
            relief="flat",
            bd=0,
            padx=10,
        )
        self.label.pack(fill="both", expand=True)

        self.start_x = 0
        self.start_y = 0
        self.label.bind("<Button-1>", self._start_drag)
        self.label.bind("<B1-Motion>", self._on_drag)
        self.label.bind("<ButtonRelease-1>", self._end_drag)
        self.label.bind("<Double-Button-1>", lambda e: self._trigger_live())
        self.label.bind("<Button-3>", self._show_context_menu)

        self.menu = tk.Menu(self.root, tearoff=0)
        self.menu.add_command(label="📷 Canlı Kamera (HUD)", command=self._trigger_live)
        self.menu.add_command(label="🎯 3 Saniyede Kalibre Et", command=self._trigger_calibrate)
        self.menu.add_command(label="📊 Ergonomi Paneli (Dashboard)", command=self._trigger_dashboard)
        self.menu.add_separator()
        self.menu.add_command(label="⏸ Duraklat / Devam Et", command=self._trigger_pause)
        self.menu.add_command(label="🔇 Toplantı Modu (30 dk Sessiz)", command=lambda: self._trigger_dnd(30))
        self.menu.add_command(label="🔔 Sessiz Modu Kapat", command=lambda: self._trigger_dnd(0))
        self.menu.add_separator()
        self.menu.add_command(label="👁 Rozeti Gizle (Tepside Çalış)", command=self._hide_widget)
        self.menu.add_command(label="❌ Uygulamadan Çık", command=self._trigger_exit)

    def _load_position(self):
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        default_x = max(10, screen_w - self.width - 28)
        default_y = 36
        if os.path.exists(STATE_PATH):
            try:
                with open(STATE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                x = int(data.get("x", default_x))
                y = int(data.get("y", default_y))
                x = max(0, min(x, max(0, screen_w - self.width)))
                y = max(0, min(y, max(0, screen_h - self.height)))
                return x, y
            except Exception:
                pass
        return default_x, default_y

    def _save_position(self):
        try:
            os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                json.dump({"x": self.root.winfo_x(), "y": self.root.winfo_y()}, f, indent=2)
        except Exception:
            pass

    def _start_drag(self, event):
        self.start_x = event.x
        self.start_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_x() + (event.x - self.start_x)
        y = self.root.winfo_y() + (event.y - self.start_y)
        self.root.geometry(f"+{x}+{y}")

    def _end_drag(self, event):
        self._save_position()

    def _show_context_menu(self, event):
        try:
            self.menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu.grab_release()

    def _trigger_live(self):
        if self.on_live:
            self.on_live()
        else:
            main_py = os.path.join(BASE_DIR, "main.py")
            subprocess.Popen([sys.executable, main_py, "--live"])

    def _trigger_calibrate(self):
        if self.on_calibrate:
            self.on_calibrate()
        else:
            calib_py = os.path.join(BASE_DIR, "calibrate.py")
            subprocess.Popen([sys.executable, calib_py])

    def _trigger_dashboard(self):
        if self.on_dashboard:
            self.on_dashboard()
        else:
            dash_py = os.path.join(BASE_DIR, "dashboard.py")
            subprocess.Popen([sys.executable, "-m", "streamlit", "run", dash_py])

    def _trigger_pause(self):
        self.is_paused = not self.is_paused
        if self.on_pause:
            self.on_pause(self.is_paused)
        self._apply_status("paused" if self.is_paused else self.current_state)

    def _trigger_dnd(self, minutes):
        if self.on_dnd:
            self.on_dnd(minutes)
        self.is_dnd = minutes > 0
        self.dnd_minutes = minutes
        self._apply_status("paused" if self.is_paused else self.current_state)

    def _hide_widget(self):
        self.root.withdraw()

    def _trigger_exit(self):
        if self.on_exit:
            self.on_exit()
        else:
            self.root.destroy()

    # --- Thread-safe dış API ---

    def update_status(self, state_name, today_score=None, dnd_minutes=0):
        try:
            self.root.after(0, self._apply_status, state_name, today_score, dnd_minutes)
        except Exception:
            pass

    def set_paused_state(self, is_paused):
        def _apply():
            self.is_paused = bool(is_paused)
            if self.is_paused:
                self._apply_status("paused")

        try:
            self.root.after(0, _apply)
        except Exception:
            pass

    def toggle_visibility(self):
        def _toggle():
            if self.root.winfo_viewable():
                self.root.withdraw()
            else:
                self.root.deiconify()
                self.root.wm_attributes("-topmost", True)

        try:
            self.root.after(0, _toggle)
        except Exception:
            pass

    def safe_destroy(self):
        try:
            self.root.after(0, self.root.quit)
        except Exception:
            pass

    def _apply_status(self, state_name, today_score=None, dnd_minutes=None):
        if today_score is not None:
            self.today_score = today_score
        if dnd_minutes is not None:
            self.is_dnd = dnd_minutes != 0
            self.dnd_minutes = dnd_minutes

        if self.is_paused and state_name not in ("paused", "calibrating"):
            state_name = "paused"

        self.current_state = state_name
        style = self.colors.get(state_name, self.colors["no_person"])
        text = style["text"]

        if state_name == "good_posture" and self.today_score is not None:
            text = f"{text}  • {self.today_score}p"
        if self.is_dnd and state_name not in ("paused", "calibrating"):
            text = f"🔇 {text}"

        if state_name == "slouching":
            self.pulse_state = not self.pulse_state
            bg_color = "#991b1b" if self.pulse_state else "#dc2626"
            self.label.config(text=text, bg=bg_color, fg=style["fg"])
        else:
            self.label.config(text=text, bg=style["bg"], fg=style["fg"])

    def run(self):
        self.root.mainloop()
        try:
            self.root.destroy()
        except Exception:
            pass
