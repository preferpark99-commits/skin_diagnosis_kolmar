from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import TARGET_COLUMNS


def build_transforms(image_size: int, train: bool):
    ops = [
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(ops)


class SkinDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        target_columns: list[str] | None = None,
        image_size: int = 224,
        train: bool = False,
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
    ):
        self.frame = frame.reset_index(drop=True)
        self.target_columns = target_columns or TARGET_COLUMNS
        self.transform = build_transforms(image_size, train)
        self.target_mean = target_mean
        self.target_std = target_std

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        image = Image.open(Path(row["image_path"])).convert("RGB")
        image_tensor = self.transform(image)

        gender = 1.0 if str(row.get("gender", "")).upper().startswith("M") or row.get("gender") == "남성" else 0.0
        age = float(row.get("age", 0.0)) / 100.0
        angle = {"front": 0.0, "left": -1.0, "right": 1.0}.get(str(row.get("angle_name", "front")), 0.0)
        tabular = torch.tensor([age, gender, angle], dtype=torch.float32)

        target = row[self.target_columns].astype(float).to_numpy(dtype=np.float32)
        if self.target_mean is not None and self.target_std is not None:
            target = (target - self.target_mean) / self.target_std
        return image_tensor, tabular, torch.tensor(target, dtype=torch.float32)
