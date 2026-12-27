"""Simple custom PyTorch Dataset for satellite images."""
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as T

DATA_DIR = Path(__file__).resolve().parents[3] / "data/raw/images-dataSAT_extracted/images_dataSAT"


class SatelliteDataset(Dataset):
    def __init__(self, transform):
        # Store (path, label) pairs: 0 = non-agri, 1 = agri
        self.samples = []
        for label, name in enumerate(["class_0_non_agri", "class_1_agri"]):
            for file in sorted(os.listdir(DATA_DIR / name)):
                self.samples.append((DATA_DIR / name / file, label))
        self.transform = transform

    def __len__(self):  # number of images
        return len(self.samples)

    def __getitem__(self, i):  # load one image on demand
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), label


# Preprocessing, and augmentation for training only
base_tf = T.Compose([T.Resize((64, 64)), T.ToTensor()])
train_tf = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(72), T.RandomAffine(0, scale=(0.9, 1.1)), base_tf])


def split(transform):
    """Same 80/20 split (seed 42) as the built-in loader."""
    return random_split(SatelliteDataset(transform), [0.8, 0.2],
                        generator=torch.Generator().manual_seed(42))


train_data, _ = split(train_tf)
_, val_data = split(base_tf)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)

# Quick check
print(len(train_data), len(val_data))
print(next(iter(train_loader))[0].shape)