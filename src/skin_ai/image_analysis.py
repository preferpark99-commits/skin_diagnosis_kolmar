from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class OverlayResult:
    image: Image.Image
    count: int
    area_ratio: float
    intensity: float


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _clean_mask(mask: np.ndarray, min_area: int, max_area: int | None = None) -> tuple[np.ndarray, int]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    clean = np.zeros(mask.shape, dtype=np.uint8)
    count = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        clean[labels == idx] = 255
        count += 1
    return clean, count


def _blend_mask(bgr: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    overlay = bgr.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, alpha, bgr, 1.0 - alpha, 0)


def detect_red_spots(image: Image.Image) -> OverlayResult:
    bgr = pil_to_bgr(image)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1]
    blur = cv2.GaussianBlur(a, (0, 0), 5)
    diff = cv2.subtract(a, blur)
    threshold = max(8, float(diff.mean() + diff.std() * 1.6))
    mask = (diff > threshold).astype(np.uint8) * 255
    mask, count = _clean_mask(mask, min_area=14, max_area=max(1200, image.width * image.height // 120))
    out = _blend_mask(bgr, mask, (30, 30, 255), 0.55)
    return OverlayResult(bgr_to_pil(out), count, float(mask.mean() / 255.0), float(diff[mask > 0].mean() if np.any(mask) else 0.0))


def detect_black_spots(image: Image.Image) -> OverlayResult:
    bgr = pil_to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 9)
    diff = cv2.subtract(blur, gray)
    threshold = max(10, float(diff.mean() + diff.std() * 1.8))
    mask = (diff > threshold).astype(np.uint8) * 255
    mask, count = _clean_mask(mask, min_area=10, max_area=max(900, image.width * image.height // 160))
    out = _blend_mask(bgr, mask, (50, 20, 20), 0.65)
    return OverlayResult(bgr_to_pil(out), count, float(mask.mean() / 255.0), float(diff[mask > 0].mean() if np.any(mask) else 0.0))


def detect_pores(image: Image.Image) -> OverlayResult:
    bgr = pil_to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blackhat = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    threshold = max(9, float(blackhat.mean() + blackhat.std() * 1.45))
    mask = (blackhat > threshold).astype(np.uint8) * 255
    mask, count = _clean_mask(mask, min_area=4, max_area=max(180, image.width * image.height // 900))
    out = _blend_mask(bgr, mask, (255, 160, 0), 0.58)
    return OverlayResult(bgr_to_pil(out), count, float(mask.mean() / 255.0), float(blackhat[mask > 0].mean() if np.any(mask) else 0.0))


def detect_wrinkles(image: Image.Image) -> OverlayResult:
    bgr = pil_to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 45, 45)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.GaussianBlur(mag, (0, 0), 1.2)
    threshold = float(np.percentile(mag, 92))
    mask = (mag > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    mask, count = _clean_mask(mask, min_area=25, max_area=None)

    heat = np.zeros_like(bgr)
    norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    heat[mask > 0] = heatmap[mask > 0]
    out = cv2.addWeighted(heat, 0.55, bgr, 0.75, 0)
    out[mask == 0] = bgr[mask == 0]
    return OverlayResult(bgr_to_pil(out), count, float(mask.mean() / 255.0), float(mag[mask > 0].mean() if np.any(mask) else 0.0))


def estimate_oiliness(image: Image.Image) -> float:
    bgr = pil_to_bgr(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    highlights = (v > np.percentile(v, 92)) & (s < np.percentile(s, 45))
    return float(np.clip(highlights.mean() * 950.0 + v.std() * 0.25, 0, 100))


def analyze_image(image: Image.Image) -> dict[str, OverlayResult | float]:
    return {
        "pores": detect_pores(image),
        "red_spots": detect_red_spots(image),
        "black_spots": detect_black_spots(image),
        "wrinkles": detect_wrinkles(image),
        "oiliness": estimate_oiliness(image),
    }
