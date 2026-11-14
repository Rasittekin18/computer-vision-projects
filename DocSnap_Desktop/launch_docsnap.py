"""DocSnap Desktop başlatıcı: Yerel sunucuyu açar ve bağımsız uygulama penceresi başlatır."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

from docsnap.api.main import create_app


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_chromium_app_browser() -> Optional[str]:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    for cmd in ("msedge", "chrome", "google-chrome", "chromium"):
        resolved = shutil.which(cmd)
        if resolved:
            return resolved
    return None


def _wait_until_ready(url: str, timeout_s: float = 10.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="DocSnap Desktop Başlatıcı")
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek IP adresi")
    parser.add_argument("--port", type=int, default=0, help="Sunucu portu (0 = otomatik)")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcı penceresi açmadan sunucuyu çalıştır")
    args = parser.parse_args()

    port = args.port if args.port > 0 else _find_free_port(8765)
    url = f"http://{args.host}:{port}"

    app = create_app()
    config = uvicorn.Config(app, host=args.host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not _wait_until_ready(f"{url}/api/health", timeout_s=12.0):
        print("Sunucu başlatılamadı.", flush=True)
        server.should_exit = True
        return

    print(f"DocSnap Desktop çalışıyor: {url}", flush=True)

    if args.no_browser:
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
        return

    browser_exe = _find_chromium_app_browser()
    if browser_exe:
        profile_dir = Path(tempfile.gettempdir()) / "docsnap_app_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                browser_exe,
                f"--app={url}",
                "--window-size=1420,880",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
            ]
        )
        try:
            proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.should_exit = True
    else:
        webbrowser.open(url)
        print("Uygulamayı kapatmak için bu konsol penceresinde Ctrl+C yapın.")
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    main()
