"""DeskPosture Guardian sinir ağı mimarisi ve SQLite depolama birim testleri."""

import json
import time
from pathlib import Path

import torch

from model import PostureAutoencoder, PostureMLP, ResNetPostureClassifier
from storage import PostureStorage


def test_posture_mlp_forward_shape_and_determinism():
    """PostureMLP 6 boyutlu girişten 3 sınıflı deterministik çıktı üretmelidir."""
    model = PostureMLP(in_features=6, num_classes=3)
    model.eval()
    x = torch.randn(4, 6)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert y1.shape == (4, 3)
    assert torch.allclose(y1, y2)
    assert not torch.isnan(y1).any()


def test_posture_autoencoder_reconstruction_and_anomaly_score():
    """PostureAutoencoder rekonstrüksiyon boyutunu ve sıfırdan büyük anomali skorunu döndürmelidir."""
    ae = PostureAutoencoder(in_features=6, latent_dim=2)
    ae.eval()
    x = torch.tensor([[2.0, 0.35, 5.0, 0.01, 0.25, 0.45], [18.0, 0.10, 35.0, 0.25, 0.05, 0.20]])
    rec = ae(x)
    assert rec.shape == (2, 6)

    scores = ae.compute_anomaly_score(x)
    assert scores.shape == (2,)
    assert torch.all(scores >= 0.0)


def test_resnet_posture_classifier_unpretrained_forward():
    """ResNetPostureClassifier (pretrained=False) 3 sınıflı tensör üretmelidir."""
    net = ResNetPostureClassifier(num_classes=3, pretrained=False, freeze_backbone=True)
    net.eval()
    img = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = net(img)
    assert out.shape == (2, 3)


def test_storage_crud_legacy_migration_and_scoring(tmp_path: Path):
    """PostureStorage eski JSON göçü, kayıt ekleme, skor hesabı ve temizlemeyi doğru yapmalıdır."""
    db_path = tmp_path / "posture.db"
    legacy_json = tmp_path / "legacy.json"
    now = time.time()
    legacy_json.write_text(
        json.dumps([
            {"timestamp": now - 60, "class": "good_posture", "confidence": 0.95, "anomaly_score": 0.1, "is_bad": False, "duration_sec": 10.0}
        ]),
        encoding="utf-8",
    )

    storage = PostureStorage(db_path=str(db_path), legacy_json_path=str(legacy_json))
    df = storage.query_dataframe()
    assert len(df) == 1
    assert df.iloc[0]["class"] == "good_posture"

    storage.append_record("slouching", 0.88, 1.5, True, duration_sec=10.0, timestamp=now)
    df2 = storage.query_dataframe()
    assert len(df2) == 2

    score, active_min = storage.get_today_score()
    assert score is not None and 0 <= score <= 100
    assert active_min > 0.0

    summary = storage.get_daily_summary(days=7)
    assert len(summary) >= 1

    storage.clear_all()
    assert storage.query_dataframe().empty
