"""
DeskPosture Guardian - PyTorch Dataset & Data Augmentation Module
ImageFolder tabanlı veri yükleme ve gerçekçi veri artırma (Data Augmentation) boru hattı.
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_transforms(img_size=(224, 224)):
    """Eğitim ve doğrulama için dönüşüm boru hatlarını oluşturur."""
    # ImageNet standart ortalama ve standart sapma değerleri
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    return train_transform, val_transform

def get_dataloaders(data_dir=None, batch_size=16, num_workers=0):
    """Train ve validation DataLoader nesnelerini döner."""
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_tf, val_tf = get_transforms()

    train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_tf)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, train_dataset.classes

