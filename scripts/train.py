from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skin_ai.config import DEFAULT_CHECKPOINT, TARGET_COLUMNS
from skin_ai.dataset import SkinDataset
from skin_ai.model import SkinMultiTaskModel


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("outputs/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", action="store_true", help="torchvision EfficientNet 사전학습 가중치 사용")
    parser.add_argument("--limit", type=int, default=0, help="디버그용 샘플 수 제한")
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest, encoding="utf-8-sig")
    frame = frame.dropna(subset=TARGET_COLUMNS + ["image_path", "age", "gender"])
    frame = frame[frame["angle_name"].isin(["front", "left", "right"])]
    if args.limit:
        frame = frame.sample(min(args.limit, len(frame)), random_state=42)

    train_df = frame[frame["split"] == "train"].copy()
    val_df = frame[frame["split"] != "train"].copy()
    target_mean = train_df[TARGET_COLUMNS].astype(float).mean().to_numpy(dtype=np.float32)
    target_std = train_df[TARGET_COLUMNS].astype(float).std(ddof=0).replace(0, 1).to_numpy(dtype=np.float32)

    train_ds = SkinDataset(train_df, image_size=args.image_size, train=True, target_mean=target_mean, target_std=target_std)
    val_ds = SkinDataset(val_df, image_size=args.image_size, train=False, target_mean=target_mean, target_std=target_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = resolve_device(args.device)
    model = SkinMultiTaskModel(num_targets=len(TARGET_COLUMNS), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    best_mae = float("inf")
    history = []

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for image, tabular, target in tqdm(train_loader, desc=f"epoch {epoch} train"):
            image, tabular, target = image.to(device), tabular.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(image, tabular), target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * image.size(0)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for image, tabular, target in tqdm(val_loader, desc=f"epoch {epoch} val"):
                image, tabular = image.to(device), tabular.to(device)
                pred = model(image, tabular).cpu().numpy()
                preds.append(pred)
                trues.append(target.numpy())
        pred = np.concatenate(preds) * target_std + target_mean
        true = np.concatenate(trues) * target_std + target_mean
        mae = mean_absolute_error(true, pred)
        row = {"epoch": epoch, "train_loss": train_loss / len(train_ds), "val_mae": float(mae)}
        history.append(row)
        print(row)

        if mae < best_mae:
            best_mae = mae
            torch.save(
                {
                    "model": model.state_dict(),
                    "target_columns": TARGET_COLUMNS,
                    "target_mean": target_mean.tolist(),
                    "target_std": target_std.tolist(),
                    "image_size": args.image_size,
                    "val_mae": float(mae),
                },
                args.checkpoint,
            )

    pd.DataFrame(history).to_csv("outputs/train_history.csv", index=False)
    print(f"Best validation MAE: {best_mae:.4f}")


if __name__ == "__main__":
    main()
