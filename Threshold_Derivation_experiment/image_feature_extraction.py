import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.models as models
from PIL import Image
from tqdm import tqdm


IMG_SIZE = 224
BATCH_SIZE = 32
FORCE_REBUILD = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_ROOT = Path("feature_outputs")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

DATASET_CONFIGS = {
    "clean": "docs/en/datasets/bvn/images/train",
    "normal": "docs/en/datasets/bvn/images/images_detect",
    "blur": "docs/en/datasets/bvn/images/blur_image",
    "dirty": "docs/en/datasets/bvn/images/sticker_images",
    "asphalt": "docs/en/datasets/bvn/images/road_image",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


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
        p for p in Path(image_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def preprocess_batch(paths):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    tensors, valid_paths = [], []

    for path in paths:
        try:
            image = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            tensors.append(tensor)
            valid_paths.append(path)
        except Exception as e:
            print(f"Skipped damaged image: {path}, error={e}")

    if not tensors:
        return None, []

    batch = torch.stack(tensors).to(DEVICE)
    return (batch - mean) / std, valid_paths


def extract_features(batch):
    with torch.no_grad():
        return MODEL(batch).cpu().numpy()


def build_feature_library(dataset_name, image_dir):
    image_dir = Path(image_dir)
    feature_path = OUTPUT_ROOT / f"features_{dataset_name}.npy"
    filename_path = OUTPUT_ROOT / f"filenames_{dataset_name}.npy"

    if not FORCE_REBUILD and feature_path.exists() and filename_path.exists():
        return np.load(feature_path, allow_pickle=True), np.load(filename_path, allow_pickle=True)

    if not image_dir.exists():
        print(f"[{dataset_name}] Directory not found: {image_dir}")
        return np.array([]), np.array([])

    image_paths = collect_images(image_dir)
    if not image_paths:
        print(f"[{dataset_name}] No images found: {image_dir}")
        return np.array([]), np.array([])

    features, names = [], []

    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc=dataset_name):
        batch_paths = image_paths[i:i + BATCH_SIZE]
        batch, valid_paths = preprocess_batch(batch_paths)

        if batch is None:
            continue

        try:
            features.append(extract_features(batch))
            names.extend(str(p.relative_to(image_dir)) for p in valid_paths)
        except Exception as e:
            print(f"[{dataset_name}] Failed batch {i // BATCH_SIZE}: {e}")

    if not features:
        return np.array([]), np.array([])

    features = np.concatenate(features, axis=0)
    names = np.array(names, dtype=object)

    np.save(feature_path, features)
    np.save(filename_path, names)

    return features, names


def main():
    summary = []

    for name, image_dir in DATASET_CONFIGS.items():
        features, filenames = build_feature_library(name, image_dir)

        summary.append({
            "dataset": name,
            "num_images": len(filenames),
            "feature_shape": None if features.size == 0 else features.shape,
            "feature_path": str(OUTPUT_ROOT / f"features_{name}.npy"),
            "filename_path": str(OUTPUT_ROOT / f"filenames_{name}.npy"),
        })

    print("\nSummary:")
    for item in summary:
        print(item)

    print(f"\nOutput directory: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()