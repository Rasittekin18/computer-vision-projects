"""Kalıcı kullanıcı ayarları deposu (JSON)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

from docsnap.config import get_user_data_dir
from docsnap.models import UserSettings


class SettingsStore:
    """Kullanıcı tercihlerini diskte kalıcı olarak okur ve günceller."""

    def __init__(self, settings_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._path = settings_path or (get_user_data_dir() / "settings.json")
        self._settings = self._load_from_disk()

    @property
    def settings_path(self) -> Path:
        return self._path

    def _load_from_disk(self) -> UserSettings:
        if not self._path.is_file():
            return UserSettings()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return UserSettings(**raw)
        except Exception:
            return UserSettings()

    def get(self) -> UserSettings:
        with self._lock:
            return self._settings.model_copy()

    def update(self, new_settings: UserSettings) -> UserSettings:
        with self._lock:
            self._settings = new_settings.model_copy()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                self._settings.model_dump_json(indent=2),
                encoding="utf-8",
            )
            return self._settings.model_copy()
