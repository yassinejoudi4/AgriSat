"""Simple PyTorch data pipeline for satellite images."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms as T

DATA_DIR = Path(__file__).resolve().parents[3] / "data/raw/images-dataSAT_extracted/images_dataSAT"

# Preprocessing, and augmentation for training only
base_tf = T.Compose([T.Resize((64, 64)), T.ToTensor()])
train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(72),
    T.RandomAffine(0, scale=(0.9, 1.1)),  # zoom
    base_tf,
])


def split(transform):
    """Return the same 80/20 split (seed 42) with the given transform."""
    data = datasets.ImageFolder(DATA_DIR, transform=transform)
    return random_split(data, [0.8, 0.2], generator=torch.Generator().manual_seed(42))


train_data, _ = split(train_tf)  # augmented
_, val_data = split(base_tf)     # not augmented

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)

# Quick check: dataset sizes and first batch shape
print(len(train_data), len(val_data))        # expected: 4800 1200
print(next(iter(train_loader))[0].shape)     # expected: torch.Size([32, 3, 64, 64])