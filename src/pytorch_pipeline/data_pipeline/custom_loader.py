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


def load_datasets(batch_size=32, seed=42):
    """Return train, validation and test loaders (70/15/15)."""
    parts = []
    for i, tf in enumerate([train_tf, base_tf, base_tf]):  # augment train only
        g = torch.Generator().manual_seed(seed)            # same split each time
        parts.append(random_split(SatelliteDataset(tf), [0.7, 0.15, 0.15], generator=g)[i])
    return tuple(DataLoader(p, batch_size=batch_size, shuffle=(i == 0), num_workers=2)
                 for i, p in enumerate(parts))


train_loader, val_loader, test_loader = load_datasets()  # used by the benchmark

if __name__ == "__main__":
    print([len(dl.dataset) for dl in (train_loader, val_loader, test_loader)])  # 4200, 900, 900