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


def load_datasets(batch_size=32, seed=42):
    """Return train, validation and test loaders (70/15/15)."""
    parts = []
    for i, tf in enumerate([train_tf, base_tf, base_tf]):  # augment train only
        data = datasets.ImageFolder(DATA_DIR, transform=tf)
        g = torch.Generator().manual_seed(seed)  # same split each time
        parts.append(random_split(data, [0.7, 0.15, 0.15], generator=g)[i])
    return tuple(DataLoader(p, batch_size=batch_size, shuffle=(i == 0), num_workers=2)
                 for i, p in enumerate(parts))


train_loader, val_loader, test_loader = load_datasets()  # used by the benchmark