"""
DeskPosture Guardian - Neural Network Architectures
1. PostureMLP: Mesafe-bağımsız açı ve oran vektörlerini sınıflandıran Çok Katmanlı Yapay Sinir Ağı (MLP).
2. PostureAutoencoder: İdeal dik oturuşu öğrenen ve duruş bozulmalarını MSE ile tespit eden Oto-Kodlayıcı (Kurs Bölüm 7).
3. ResNetPostureClassifier: Görsel transfer learning sınıflandırıcısı (Kurs Bölüm 6).
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class PostureMLP(nn.Module):
    """
    Ölçek ve mesafeden tamamen bağımsız 6 boyutlu biyomekanik duruş vektörünü
    [good_posture, slouching, leaning] sınıflarına ayıran derin YSA mimarisi.
    Girdiler:
    - Omuz eğim açısı (derece)
    - Baş/Omuz düşey düşüş oranı (dimensionless)
    - Boyun öne eğilme açısı (derece)
    - Baş yatay merkez sapma oranı (dimensionless)
    - Kulak-Omuz düşey mesafe oranı (dimensionless)
    - Göz-Omuz düşey mesafe oranı (dimensionless)
    """
    def __init__(self, in_features=6, num_classes=3):
        super(PostureMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)

class PostureAutoencoder(nn.Module):
    """
    Kullanıcının 'ideal dik oturuş' profilini öğrenen Oto-Kodlayıcı.
    DATAI Team Kursu Bölüm 7'ye (Autoencoders & Anomaly Detection) birebir uygun mimari:
    Girdi (6 feature) -> Encoder (16 -> 2 Latent Bottleneck) -> Decoder (16 -> 6 Rekonstrüksiyon).
    Duruş bozulduğunda rekonstrüksiyon hatası (MSE) anomali skoru olarak yükselir.
    """
    def __init__(self, in_features=6, latent_dim=2):
        super(PostureAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, latent_dim),
            nn.ReLU(inplace=True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, in_features)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def compute_anomaly_score(self, x):
        """Girdi ile rekonstrüksiyon arasındaki ortalama kare hatayı (MSE) hesaplar."""
        with torch.no_grad():
            reconstructed = self.forward(x)
            mse = torch.mean((x - reconstructed) ** 2, dim=1)
            return mse

class ResNetPostureClassifier(nn.Module):
    """
    ResNet-18 Görsel Transfer Learning sınıflandırıcı (Opsiyonel / Kurs Bölüm 6).
    """
    def __init__(self, num_classes=3, pretrained=True, freeze_backbone=False):
        super(ResNetPostureClassifier, self).__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)
