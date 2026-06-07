from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .config import DEFAULT_CHECKPOINT, DEFAULT_STATS, TARGET_COLUMNS
from .dataset import build_transforms
from .image_analysis import analyze_image
from .model import SkinMultiTaskModel
from .scoring import questionnaire_adjustments


def load_stats(path: Path = DEFAULT_STATS) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _tabular(age: float, gender: str, angle_name: str = "front") -> torch.Tensor:
    gender_value = 1.0 if gender in {"남성", "M", "male", "Male"} else 0.0
    angle = {"front": 0.0, "left": -1.0, "right": 1.0}.get(angle_name, 0.0)
    return torch.tensor([[age / 100.0, gender_value, angle]], dtype=torch.float32)


class SkinPredictor:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, stats_path: Path = DEFAULT_STATS, device: str = "auto"):
        self.stats = load_stats(stats_path)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu")
        self.model = None
        self.target_columns = TARGET_COLUMNS
        self.target_mean = None
        self.target_std = None
        self.transform = build_transforms(224, train=False)

        if checkpoint.exists():
            payload = torch.load(checkpoint, map_location=self.device)
            self.target_columns = payload.get("target_columns", TARGET_COLUMNS)
            self.target_mean = np.array(payload["target_mean"], dtype=np.float32)
            self.target_std = np.array(payload["target_std"], dtype=np.float32)
            self.model = SkinMultiTaskModel(num_targets=len(self.target_columns), pretrained=False).to(self.device)
            self.model.load_state_dict(payload["model"])
            self.model.eval()

    @property
    def has_model(self) -> bool:
        return self.model is not None

    def predict(self, image: Image.Image, age: float, gender: str, answers: dict[str, Any]) -> dict[str, Any]:
        analysis = analyze_image(image)
        pred = self._fallback_prediction(analysis)

        if self.model is not None:
            with torch.no_grad():
                x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
                t = _tabular(age, gender).to(self.device)
                y = self.model(x, t).cpu().numpy()[0]
                y = y * self.target_std + self.target_mean
                pred.update({key: float(value) for key, value in zip(self.target_columns, y)})

        for key, delta in questionnaire_adjustments(answers).items():
            pred[key] = float(pred.get(key, 0.0) + delta)

        pred["oiliness"] = float(np.clip(pred.get("oiliness", 0.0), 0, 100))
        pred["moisture_mean"] = float(np.clip(pred.get("moisture_mean", 0.0), 0, 100))
        pred["pore_count"] = max(0.0, pred.get("pore_count", 0.0))
        pred["pigmentation_count"] = max(0.0, pred.get("pigmentation_count", 0.0))
        pred["wrinkle_mean"] = max(0.0, pred.get("wrinkle_mean", 0.0))
        return {"predictions": pred, "analysis": analysis}

    def _fallback_prediction(self, analysis: dict[str, Any]) -> dict[str, float]:
        pores = analysis["pores"]
        red = analysis["red_spots"]
        black = analysis["black_spots"]
        wrinkles = analysis["wrinkles"]
        oiliness = float(analysis["oiliness"])
        moisture = float(np.clip(72.0 - oiliness * 0.22 - wrinkles.area_ratio * 320.0, 20, 95))
        return {
            "moisture_mean": moisture,
            "oiliness": oiliness,
            "pore_count": float(pores.count),
            "pigmentation_count": float(red.count + black.count),
            "wrinkle_mean": float(wrinkles.intensity / 4.0 + wrinkles.area_ratio * 160.0),
            "acne_grade": min(6.0, red.count / 25.0),
            "forehead_wrinkle_grade": min(6.0, wrinkles.intensity / 18.0),
            "glabellus_wrinkle_grade": min(6.0, wrinkles.intensity / 20.0),
            "l_perocular_wrinkle_grade": min(6.0, wrinkles.intensity / 18.0),
            "r_perocular_wrinkle_grade": min(6.0, wrinkles.intensity / 18.0),
        }
