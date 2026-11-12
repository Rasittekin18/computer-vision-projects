"""
DeskPosture Guardian - Model Training Pipeline
1. PostureMLP Eğitim Pipeline (Gerçekçi Biyomekanik Sınıflandırıcı)
2. PostureAutoencoder Eğitim Pipeline (İdeal Duruş Anomali Tespiti)
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import PostureMLP, PostureAutoencoder

def generate_posture_dataset(samples_per_class=6000):
    """
    Fiziksel ve biyomekanik kurallara dayalı, gerçekçi çalışma alanı
    toleranslarını içeren ergonomik duruş veri seti.
    Öznitelikler: [tilt_deg, drop_ratio, neck_angle, head_offset_x, ear_dist_ratio, eye_dist_ratio]
    """
    np.random.seed(42)
    N = samples_per_class

    # 1. Sınıf: good_posture (Dik ve dengeli oturuş; klavye/fare kullanımından kaynaklı 0-11.5° doğal omuz toleransı)
    good_tilt = np.random.uniform(0.0, 11.5, N)
    good_drop = np.random.uniform(0.35, 0.60, N)
    good_neck = np.random.uniform(0.0, 14.0, N)
    good_offx = np.random.uniform(0.0, 0.08, N)  # Baş omuzların ortasında dengeli
    good_ear = np.random.uniform(0.28, 0.50, N)
    good_eye = np.random.uniform(0.33, 0.55, N)
    X_good = np.stack([good_tilt, good_drop, good_neck, good_offx, good_ear, good_eye], axis=1)
    y_good = np.zeros(N, dtype=np.int64)

    # 2. Sınıf: slouching (Kambur, baş aşağı ve öne çökmüş, boyun oranı belirgin düşmüş)
    slouch_tilt = np.random.uniform(0.0, 11.5, N)
    slouch_drop = np.random.uniform(-0.15, 0.28, N)
    slouch_neck = np.random.uniform(16.0, 50.0, N)
    slouch_offx = np.random.uniform(0.0, 0.09, N)
    slouch_ear = np.random.uniform(0.02, 0.24, N)
    slouch_eye = np.random.uniform(0.08, 0.28, N)
    X_slouch = np.stack([slouch_tilt, slouch_drop, slouch_neck, slouch_offx, slouch_ear, slouch_eye], axis=1)
    y_slouch = np.ones(N, dtype=np.int64)

    # 3. Sınıf: leaning (Belirgin yana eğilme; omuz ekseni > 13° VE baş yana kaymış)
    lean_tilt = np.random.uniform(13.0, 42.0, N)
    lean_drop = np.random.uniform(0.18, 0.50, N)
    lean_neck = np.random.uniform(12.0, 38.0, N)
    lean_offx = np.random.uniform(0.10, 0.40, N)  # Baş belirgin biçimde bir yana yatmış
    lean_ear = np.random.uniform(0.12, 0.42, N)
    lean_eye = np.random.uniform(0.18, 0.46, N)
    X_lean = np.stack([lean_tilt, lean_drop, lean_neck, lean_offx, lean_ear, lean_eye], axis=1)
    y_lean = np.ones(N, dtype=np.int64) * 2

    X = np.vstack([X_good, X_slouch, X_lean]).astype(np.float32)
    y = np.concatenate([y_good, y_slouch, y_lean])

    return X, y, X_good.astype(np.float32)

def train_all_models(models_dir=None):
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=" * 60)
    print("🚀 DeskPosture Guardian - Model Eğitimi (Gelişmiş Tolerans)")
    print("=" * 60)

    # 1. Veri Hazırlığı
    X, y, X_good = generate_posture_dataset(samples_per_class=6000)
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-6

    stats_path = os.path.join(models_dir, "feature_norm.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({"mean": feat_mean.tolist(), "std": feat_std.tolist()}, f, indent=2)
    print(f"[+] Normalizasyon istatistikleri kaydedildi: {stats_path}")

    # Train / Val Split (%85 - %15)
    split_idx = int(0.85 * len(X))
    X_train, y_train = torch.tensor(X[:split_idx]), torch.tensor(y[:split_idx])
    X_val, y_val = torch.tensor(X[split_idx:]), torch.tensor(y[split_idx:])

    # 2. PostureMLP Modelini Eğit
    print("\n[1/2] PostureMLP (Sınıflandırıcı) Eğitiliyor...")
    mlp_model = PostureMLP(in_features=6, num_classes=3)
    optimizer = optim.Adam(mlp_model.parameters(), lr=0.004, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    mlp_path = os.path.join(models_dir, "posture_mlp.pth")

    for epoch in range(1, 21):
        mlp_model.train()
        optimizer.zero_grad()
        outputs = mlp_model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == 20:
            mlp_model.eval()
            with torch.no_grad():
                val_preds = mlp_model(X_val).argmax(dim=1)
                val_acc = (val_preds == y_val).float().mean().item()
            print(f"  Epoch {epoch:02d}/20 | Loss: {loss.item():.4f} | Val Accuracy: %{val_acc * 100:.2f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(mlp_model.state_dict(), mlp_path)

    print(f"[+] PostureMLP başarıyla kaydedildi! En iyi Doğruluk: %{best_val_acc * 100:.2f}")

    # 3. PostureAutoencoder (Anomali Tespiti) Eğitimi
    print("\n[2/2] PostureAutoencoder (İdeal Duruş Anomali Tespiti) Eğitiliyor...")
    X_good_norm = (X_good - feat_mean) / feat_std
    X_good_tensor = torch.tensor(X_good_norm, dtype=torch.float32)

    ae_model = PostureAutoencoder(in_features=6, latent_dim=2)
    ae_optimizer = optim.Adam(ae_model.parameters(), lr=0.008)
    ae_criterion = nn.MSELoss()

    for epoch in range(1, 26):
        ae_model.train()
        ae_optimizer.zero_grad()
        recon = ae_model(X_good_tensor)
        loss = ae_criterion(recon, X_good_tensor)
        loss.backward()
        ae_optimizer.step()

        if epoch % 5 == 0 or epoch == 25:
            print(f"  AE Epoch {epoch:02d}/25 | Rekonstrüksiyon MSE: {loss.item():.5f}")

    ae_path = os.path.join(models_dir, "posture_autoencoder.pth")
    torch.save(ae_model.state_dict(), ae_path)
    print(f"[+] PostureAutoencoder başarıyla kaydedildi: {ae_path}")

    print("\n" + "=" * 60)
    print("✅ MODELLER BAŞARIYLA EĞİTİLDİ VE GÜNCELLENDİ!")
    print("=" * 60)

if __name__ == "__main__":
    train_all_models()
