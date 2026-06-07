from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skin_ai.config import DEFAULT_CHECKPOINT
from skin_ai.dataset import SkinDataset
from skin_ai.model import SkinMultiTaskModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("outputs/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    target_columns = payload["target_columns"]
    target_mean = np.array(payload["target_mean"], dtype=np.float32)
    target_std = np.array(payload["target_std"], dtype=np.float32)

    frame = pd.read_csv(args.manifest, encoding="utf-8-sig")
    val_df = frame[frame["split"] != "train"].dropna(subset=target_columns)
    ds = SkinDataset(val_df, target_columns=target_columns, train=False, target_mean=target_mean, target_std=target_std)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = SkinMultiTaskModel(num_targets=len(target_columns), pretrained=False)
    model.load_state_dict(payload["model"])
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for image, tabular, target in loader:
            preds.append(model(image, tabular).numpy())
            trues.append(target.numpy())
    pred = np.concatenate(preds) * target_std + target_mean
    true = np.concatenate(trues) * target_std + target_mean

    rows = []
    for idx, col in enumerate(target_columns):
        rows.append({"target": col, "mae": mean_absolute_error(true[:, idx], pred[:, idx])})
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
