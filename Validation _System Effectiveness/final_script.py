import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models as models
from PIL import Image
from sklearn.covariance import LedoitWolf


CLEAN_FEATURE_PATH = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\features_clean.npy")
EXPERIMENT_IMG_DIR = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\test_image")
OUTPUT_ROOT = Path(r"D:\CE5001\ultralytics-main\ablation_test_300")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

EXP_FEATURE_PATH = OUTPUT_ROOT / "features_experiment.npy"
EXP_NAME_PATH = OUTPUT_ROOT / "filenames_experiment.npy"
ROUTE_CSV_PATH = OUTPUT_ROOT / "route_results.csv"
ROUTE_XLSX_PATH = OUTPUT_ROOT / "route_results.xlsx"
ROUTE_JSON_PATH = OUTPUT_ROOT / "route_summary.json"

IMG_SIZE = 224
BATCH_SIZE = 32
FORCE_REBUILD = True

T_DIRTY = 33.0
T_OOD = 85.0
S_BLUR_THRESHOLD = 20.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_resnet50():
    try:
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"Failed to load ResNet-50: {e}")
        sys.exit(1)


MODEL = load_resnet50()


def collect_images(image_dir):
    return sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )


def preprocess_batch(paths):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    tensors, valid_paths = [], []

    for path in paths:
        try:
            image = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
            tensors.append(tensor)
            valid_paths.append(path)
        except Exception as e:
            print(f"Skipped image: {path}, error={e}")

    if not tensors:
        return None, []

    batch = torch.stack(tensors).float().to(DEVICE, non_blocking=True)
    return (batch - mean) / std, valid_paths


def extract_features(batch):
    with torch.no_grad():
        return MODEL(batch).cpu().numpy()


def build_feature_library(image_dir, feature_path, name_path):
    if not FORCE_REBUILD and feature_path.exists() and name_path.exists():
        return (
            np.load(feature_path, allow_pickle=True),
            np.load(name_path, allow_pickle=True),
        )

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    image_paths = collect_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {image_dir}")

    features, names = [], []

    for i in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[i:i + BATCH_SIZE]
        batch, valid_paths = preprocess_batch(batch_paths)

        if batch is None:
            continue

        try:
            features.append(extract_features(batch))
            names.extend(path.name for path in valid_paths)
        except Exception as e:
            print(f"Failed batch {i // BATCH_SIZE}: {e}")

    if not features:
        raise RuntimeError("No feature vectors were generated.")

    features = np.concatenate(features, axis=0)
    names = np.array(names, dtype=object)

    np.save(feature_path, features)
    np.save(name_path, names)

    return features, names


def mahalanobis_distance(features, mean, precision):
    delta = features - mean
    md2 = np.einsum("ij,jk,ik->i", delta, precision, delta)
    return np.sqrt(np.clip(md2, 0, None))


def laplacian_score(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return float("nan")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def infer_scene(filename):
    name = filename.lower()

    if name.startswith("normal_"):
        return "normal"
    if name.startswith("blur_"):
        return "blur"
    if name.startswith("dirty_"):
        return "dirty"
    if name.startswith(("asphalt_", "non-concrete_")):
        return "asphalt"

    return "unknown"


def route_image(distance, lap_score):
    if distance > T_OOD:
        return "Reject_OOD"
    if distance > T_DIRTY:
        return "Review_Dirty"
    if lap_score is None or np.isnan(lap_score):
        return "Detect_Normal_UnknownBlur"
    if lap_score < S_BLUR_THRESHOLD:
        return "Detect_BlurComp"

    return "Detect_Normal"


def stage_results(distance, lap_score):
    if distance > T_OOD:
        return "OOD", "NotApplicable", "NotApplicable"

    if distance > T_DIRTY:
        return "Retained", "DirtyReview", "NotApplicable"

    if lap_score is None or np.isnan(lap_score):
        blur_flag = "Unknown"
    else:
        blur_flag = "Blur" if lap_score < S_BLUR_THRESHOLD else "Clear"

    return "Retained", "HighSimilarity", blur_flag


def main():
    if not CLEAN_FEATURE_PATH.exists():
        raise FileNotFoundError(f"Clean feature file not found: {CLEAN_FEATURE_PATH}")

    clean_features = np.load(CLEAN_FEATURE_PATH, allow_pickle=True)
    exp_features, exp_names = build_feature_library(
        EXPERIMENT_IMG_DIR,
        EXP_FEATURE_PATH,
        EXP_NAME_PATH,
    )

    model = LedoitWolf().fit(clean_features)
    distances = mahalanobis_distance(exp_features, model.location_, model.precision_)

    image_map = {path.name: path for path in collect_images(EXPERIMENT_IMG_DIR)}
    rows = []

    for filename, distance in zip(exp_names, distances):
        filename = str(filename)
        distance = float(distance)

        if distance <= T_DIRTY:
            image_path = image_map.get(filename)
            lap_score = laplacian_score(image_path) if image_path else None
        else:
            lap_score = None

        stage1, stage2, blur_flag = stage_results(distance, lap_score)

        rows.append({
            "ImageName": filename,
            "SceneTypeFromName": infer_scene(filename),
            "MahalanobisDistance": round(distance, 6),
            "LaplacianScore": None if lap_score is None or np.isnan(lap_score) else round(float(lap_score), 6),
            "Stage1Result": stage1,
            "Stage2Result": stage2,
            "BlurFlag": blur_flag,
            "FinalRoute": route_image(distance, lap_score),
        })

    df = pd.DataFrame(rows).sort_values("ImageName").reset_index(drop=True)
    df.to_csv(ROUTE_CSV_PATH, index=False, encoding="utf-8-sig")

    try:
        df.to_excel(ROUTE_XLSX_PATH, index=False)
    except Exception as e:
        print(f"Skipped Excel export: {e}")

    summary = {
        "clean_feature_shape": list(clean_features.shape),
        "experiment_feature_shape": list(exp_features.shape),
        "thresholds": {
            "T_DIRTY": T_DIRTY,
            "T_OOD": T_OOD,
            "S_BLUR_THRESHOLD": S_BLUR_THRESHOLD,
        },
        "distance_summary": {
            "mean": float(np.mean(distances)),
            "min": float(np.min(distances)),
            "max": float(np.max(distances)),
            "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, 95)),
        },
        "laplacian_computed_count": int(df["LaplacianScore"].notna().sum()),
        "route_counts": df["FinalRoute"].value_counts().to_dict(),
    }

    with open(ROUTE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("Routing completed.")
    print(f"CSV: {ROUTE_CSV_PATH}")
    print(f"JSON: {ROUTE_JSON_PATH}")
    print(df["FinalRoute"].value_counts())


if __name__ == "__main__":
    main()