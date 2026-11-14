"""DocSnap Desktop FastAPI uygulama fabrikası ve yaşam döngüsü yönetimi."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from docsnap import __app_name__, __version__
from docsnap.api.routes import WebcamManager, router
from docsnap.config import STATIC_DIR
from docsnap.services.batch_processor import BatchProcessor
from docsnap.services.session_store import SessionStore
from docsnap.services.settings_store import SettingsStore


def create_app() -> FastAPI:
    """FastAPI uygulamasını oturum, toplu işlem, ayar ve kamera yöneticisiyle başlatır."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        store = SessionStore()
        batch = BatchProcessor()
        webcam = WebcamManager()
        settings = SettingsStore()
        app_instance.state.session_store = store
        app_instance.state.batch_processor = batch
        app_instance.state.webcam_manager = webcam
        app_instance.state.settings_store = settings
        try:
            yield
        finally:
            webcam.stop()
            store.cleanup()

    app = FastAPI(
        title=__app_name__,
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
