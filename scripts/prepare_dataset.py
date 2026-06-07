from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skin_ai.config import DEFAULT_OUTPUT_DIR, TARGET_COLUMNS


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def angle_name(filename: str) -> str:
    if "_F" in filename:
        return "front"
    if "_L" in filename:
        return "left"
    if "_R" in filename:
        return "right"
    return "unknown"


def build_image_index(data_root: Path) -> dict[tuple[str, str, str], Path]:
    index: dict[tuple[str, str, str], Path] = {}
    for path in data_root.glob("**/01.원천데이터/**/*.[jJ][pP][gG]"):
        subject = path.parent.name
        device = path.parts[-3]
        index[(subject, device, path.name)] = path.resolve()
    return index


def parse_label(path: Path, image_index: dict[tuple[str, str, str], Path]) -> dict | None:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    info = data.get("info", {})
    images = data.get("images", {})
    annotations = data.get("annotations", {})
    equipment = data.get("equipment", {})
    filename = info.get("filename") or path.name.replace(".json", ".jpg")
    subject = str(info.get("id", "")).zfill(4)
    device_dir = path.parts[-3]
    image_path = image_index.get((subject, device_dir, filename))
    if image_path is None:
        return None

    moisture_values = [
        equipment.get("forehead_moisture"),
        equipment.get("r_cheek_moisture"),
        equipment.get("l_cheek_moisture"),
        equipment.get("chin_moisture"),
    ]
    wrinkle_values = [
        equipment.get("l_perocular_wrinkle_Ra"),
        equipment.get("r_perocular_wrinkle_Ra"),
        equipment.get("forehead_wrinkle_Ra"),
    ]
    moisture_values = [float(v) for v in moisture_values if v is not None]
    wrinkle_values = [float(v) for v in wrinkle_values if v is not None]

    return {
        "split": "train" if "Training" in path.parts else "validation",
        "subject_no": int(subject),
        "image_path": str(image_path),
        "label_path": str(path.resolve()),
        "filename": filename,
        "device": device_dir,
        "angle_name": angle_name(filename),
        "gender": info.get("gender"),
        "age": info.get("age"),
        "skin_type": info.get("skin_type"),
        "sensitive": info.get("sensitive"),
        "facepart": images.get("facepart"),
        "moisture_mean": sum(moisture_values) / len(moisture_values) if moisture_values else None,
        "pore_count": equipment.get("l_cheek_pore") or equipment.get("r_cheek_pore"),
        "pigmentation_count": equipment.get("pigmentation_count"),
        "wrinkle_mean": sum(wrinkle_values) / len(wrinkle_values) if wrinkle_values else None,
        "acne_grade": annotations.get("acne"),
        "forehead_wrinkle_grade": annotations.get("forehead_wrinkle"),
        "glabellus_wrinkle_grade": annotations.get("glabellus_wrinkle"),
        "l_perocular_wrinkle_grade": annotations.get("l_perocular_wrinkle"),
        "r_perocular_wrinkle_grade": annotations.get("r_perocular_wrinkle"),
    }


def add_csv_metadata(frame: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    meta_dir = data_root / "Other" / "Other" / "메타데이터"
    meta_path = meta_dir / "meta_data.csv"
    measure_path = meta_dir / "measurement_data.csv"
    if meta_path.exists():
        meta = read_csv(meta_path).rename(columns={"나이": "meta_age", "성별": "meta_gender"})
        frame = frame.merge(meta[["subject_no", "meta_age", "meta_gender", "얼굴피부타입", "자가민감여부"]], on="subject_no", how="left")
        frame["age"] = frame["age"].fillna(frame["meta_age"])
        frame["gender"] = frame["gender"].fillna(frame["meta_gender"])
    if measure_path.exists():
        measure = read_csv(measure_path)
        rename = {
            "스팟개수_정면": "csv_pigmentation_count",
            "모공개수_오른쪽볼": "csv_r_pore_count",
            "모공개수_왼쪽볼": "csv_l_pore_count",
        }
        measure = measure.rename(columns=rename)
        keep = ["subject_no"] + [c for c in rename.values() if c in measure.columns]
        frame = frame.merge(measure[keep], on="subject_no", how="left")
        frame["pigmentation_count"] = frame["pigmentation_count"].fillna(frame.get("csv_pigmentation_count"))
        if "csv_l_pore_count" in frame and "csv_r_pore_count" in frame:
            frame["pore_count"] = frame["pore_count"].fillna(frame[["csv_l_pore_count", "csv_r_pore_count"]].mean(axis=1))
    return frame


def build_statistics(frame: pd.DataFrame) -> dict:
    stats = {"global": {}, "by_age_gender": {}}
    for col in TARGET_COLUMNS + ["age"]:
        if col in frame:
            values = pd.to_numeric(frame[col], errors="coerce").dropna()
            if len(values):
                stats["global"][col] = {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "count": int(len(values))}

    tmp = frame.copy()
    tmp["age_band"] = (pd.to_numeric(tmp["age"], errors="coerce") // 10 * 10).astype("Int64")
    for (age_band, gender), group in tmp.groupby(["age_band", "gender"], dropna=True):
        key = f"{age_band}_{gender}"
        stats["by_age_gender"][key] = {}
        for col in TARGET_COLUMNS:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            if len(values):
                stats["by_age_gender"][key][col] = {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "count": int(len(values))}
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path(".."))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smartphone-only", action="store_true", help="3. 스마트폰 이미지만 사용")
    args = parser.parse_args()

    data_root = args.dataset_root.resolve() / "3.개방데이터" / "1.데이터"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_index = build_image_index(data_root)
    labels = list(data_root.glob("**/02.라벨링데이터/**/*.json"))
    rows = []
    for path in tqdm(labels, desc="Parsing labels"):
        if args.smartphone_only and "3. 스마트폰" not in path.parts:
            continue
        row = parse_label(path, image_index)
        if row is not None:
            rows.append(row)

    frame = pd.DataFrame(rows)
    frame = add_csv_metadata(frame, data_root)
    frame = frame.dropna(subset=["image_path", "age", "moisture_mean", "pore_count", "pigmentation_count", "wrinkle_mean"])
    frame.to_csv(args.output_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "statistics.json").write_text(json.dumps(build_statistics(frame), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(frame):,} rows to {args.output_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
