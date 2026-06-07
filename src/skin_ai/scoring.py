from __future__ import annotations

import math
from typing import Any

import numpy as np


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def percentile(value: float, mean: float, std: float, lower_is_better: bool) -> float:
    if std <= 1e-6 or math.isnan(std):
        return 50.0
    z = (value - mean) / std
    score = 50.0 - 18.0 * z if lower_is_better else 50.0 + 18.0 * z
    return clamp(score)


def skin_score(pred: dict[str, float], stats: dict[str, Any] | None = None) -> dict[str, float]:
    global_stats = (stats or {}).get("global", {})

    moisture = pred.get("moisture_mean", 50.0)
    pore = pred.get("pore_count", 500.0)
    spot = pred.get("pigmentation_count", 100.0)
    wrinkle = pred.get("wrinkle_mean", 18.0)
    oil = pred.get("oiliness", 50.0)

    def stat_score(key: str, value: float, lower_is_better: bool) -> float:
        s = global_stats.get(key, {})
        return percentile(value, float(s.get("mean", value)), float(s.get("std", 1.0)), lower_is_better)

    moisture_score = stat_score("moisture_mean", moisture, lower_is_better=False)
    pore_score = stat_score("pore_count", pore, lower_is_better=True)
    spot_score = stat_score("pigmentation_count", spot, lower_is_better=True)
    wrinkle_score = stat_score("wrinkle_mean", wrinkle, lower_is_better=True)
    oil_score = clamp(100.0 - abs(oil - 45.0) * 1.4)

    total = np.average(
        [moisture_score, oil_score, pore_score, spot_score, wrinkle_score],
        weights=[0.22, 0.14, 0.22, 0.20, 0.22],
    )
    return {
        "total_score": round(float(total), 1),
        "moisture_score": round(moisture_score, 1),
        "oil_score": round(oil_score, 1),
        "pore_score": round(pore_score, 1),
        "spot_score": round(spot_score, 1),
        "wrinkle_score": round(wrinkle_score, 1),
    }


def estimate_skin_age(real_age: float, total_score: float, wrinkle_score: float, spot_score: float) -> float:
    penalty = (70.0 - total_score) * 0.18 + (65.0 - wrinkle_score) * 0.10 + (65.0 - spot_score) * 0.06
    return round(max(12.0, real_age + penalty), 1)


def questionnaire_adjustments(answers: dict[str, Any]) -> dict[str, float]:
    sleep = float(answers.get("sleep_hours", 7.0))
    water = float(answers.get("water_cups", 6.0))
    sunscreen = float(answers.get("sunscreen", 2.0))
    makeup = float(answers.get("makeup_days", 2.0))
    stress = float(answers.get("stress", 3.0))

    return {
        "moisture_mean": (sleep - 7.0) * 0.8 + (water - 6.0) * 0.9,
        "oiliness": makeup * 1.2 + stress * 1.6 - sunscreen * 0.5,
        "pigmentation_count": max(0.0, 5.0 - sunscreen) * 2.0,
        "wrinkle_mean": max(0.0, 7.0 - sleep) * 0.35 + stress * 0.12,
    }
