import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models as models
from PIL import Image
from sklearn.covariance import LedoitWolf
from ultralytics import YOLO


INPUT_PATH = Path("input_images")
CLEAN_FEATURE_PATH = Path("features_clean.npy")
YOLO_MODEL_PATH = Path("trained_yolo/weights/best.pt")

OUTPUT_DIR = Path("system_outputs")
REVIEW_DIR = OUTPUT_DIR / "review_by_hand"
REJECT_DIR = OUTPUT_DIR / "reject_ood"
DETECTED_DIR = OUTPUT_DIR / "detected_crack"
NO_CRACK_DIR = OUTPUT_DIR / "no_crack"

for folder in [OUTPUT_DIR, REVIEW_DIR, REJECT_DIR, DETECTED_DIR, NO_CRACK_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RESULT_CSV = OUTPUT_DIR / "system_results.csv"
RESULT_XLSX = OUTPUT_DIR / "system_results.xlsx"
SUMMARY_JSON = OUTPUT_DIR / "system_summary.json"

IMG_SIZE = 224
BATCH_SIZE = 32

T_DIRTY = 33.0
T_OOD = 85.0
S_BLUR_THRESHOLD = 20.0

C_BASE = 0.452
LOW_CONF = 0.10
GAMMA_BLUR = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_resnet50():
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
    except Exception:
        model = models.resnet50(pretrained=True)

    model.fc = torch.nn.Identity()
    return model.to(DEVICE).eval()


def collect_images(path):
    if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
        return [path]

    if path.is_dir():
        return sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )

    raise FileNotFoundError(f"Input path not found: {path}")


def output_name(image_path):
    if INPUT_PATH.is_dir():
        return "__".join(image_path.relative_to(INPUT_PATH).parts)
    return image_path.name


def read_image_bgr(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, image):
    ext = path.suffix.lower() or ".jpg"
    ok, buffer = cv2.imencode(ext, image)

    if not ok:
        path = path.with_suffix(".jpg")
        ok, buffer = cv2.imencode(".jpg", image)

    if ok:
        buffer.tofile(path)

    return path


def copy_image(src, dst_dir):
    dst = dst_dir / output_name(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def preprocess_batch(paths):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    tensors, valid_paths = [], []

    for path in paths:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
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


def extract_features(model, image_paths):
    features, valid_paths = [], []

    for i in range(0, len(image_paths), BATCH_SIZE):
        batch, paths = preprocess_batch(image_paths[i:i + BATCH_SIZE])

        if batch is None:
            continue

        with torch.no_grad():
            vectors = model(batch).detach().cpu().numpy()

        features.append(vectors)
        valid_paths.extend(paths)

    if not features:
        raise RuntimeError("No feature vectors were generated.")

    return np.concatenate(features, axis=0), valid_paths


def mahalanobis_distance(features, mean, precision):
    delta = features - mean
    md2 = np.einsum("ij,jk,ik->i", delta, precision, delta)
    return np.sqrt(np.clip(md2, 0, None))


def laplacian_score(image_path):
    image = read_image_bgr(image_path)

    if image is None:
        return float("nan")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def adjust_confidence(conf_raw, s_score):
    if np.isnan(s_score) or s_score >= S_BLUR_THRESHOLD:
        return conf_raw

    blur_severity = (S_BLUR_THRESHOLD - s_score) / S_BLUR_THRESHOLD
    blur_severity = np.clip(blur_severity, 0.0, 1.0)

    return conf_raw + GAMMA_BLUR * blur_severity * (1 - conf_raw)


def route_image(distance, s_score):
    if distance > T_OOD:
        return "Reject_OOD"

    if distance > T_DIRTY:
        return "Review_Dirty"

    if np.isnan(s_score):
        return "Detect_Normal_UnknownBlur"

    if s_score < S_BLUR_THRESHOLD:
        return "Detect_BlurComp"

    return "Detect_Normal"


def get_class_name(model, cls_id):
    names = model.names

    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))

    if isinstance(names, list) and cls_id < len(names):
        return names[cls_id]

    return str(cls_id)


def parse_boxes(result, model, use_adjustment=False, s_score=float("nan")):
    boxes = []

    if result.boxes is None:
        return boxes

    for box in result.boxes:
        cls_id = int(box.cls[0].cpu().numpy())
        raw_conf = float(box.conf[0].cpu().numpy())
        final_conf = adjust_confidence(raw_conf, s_score) if use_adjustment else raw_conf

        if final_conf < C_BASE:
            continue

        boxes.append({
            "xyxy": box.xyxy[0].cpu().numpy().tolist(),
            "class_id": cls_id,
            "class_name": get_class_name(model, cls_id),
            "raw_confidence": raw_conf,
            "final_confidence": final_conf,
        })

    return boxes


def draw_boxes(image_path, boxes, save_path):
    image = read_image_bgr(image_path)

    if image is None:
        return None

    for box in boxes:
        x1, y1, x2, y2 = map(int, box["xyxy"])
        label = f"{box['class_name']} {box['final_confidence']:.3f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    return save_image(save_path, image)


def run_yolo_normal(model, image_path):
    result = model(str(image_path), conf=C_BASE, verbose=False)[0]
    boxes = parse_boxes(result, model, use_adjustment=False)

    if boxes:
        output_path = DETECTED_DIR / output_name(image_path)
        annotated = result.plot()
        save_image(output_path, annotated)
    else:
        output_path = copy_image(image_path, NO_CRACK_DIR)

    return boxes, output_path


def run_yolo_blur_comp(model, image_path, s_score):
    result = model(str(image_path), conf=LOW_CONF, verbose=False)[0]
    boxes = parse_boxes(result, model, use_adjustment=True, s_score=s_score)

    if boxes:
        output_path = DETECTED_DIR / output_name(image_path)
        draw_boxes(image_path, boxes, output_path)
    else:
        output_path = copy_image(image_path, NO_CRACK_DIR)

    return boxes, output_path


def save_results(df, summary):
    df.to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")

    try:
        df.to_excel(RESULT_XLSX, index=False)
    except Exception as e:
        print(f"Skipped Excel export: {e}")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)


def main():
    if not CLEAN_FEATURE_PATH.exists():
        raise FileNotFoundError(f"Clean feature file not found: {CLEAN_FEATURE_PATH}")

    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL_PATH}")

    image_paths = collect_images(INPUT_PATH)

    if not image_paths:
        raise FileNotFoundError(f"No input images found: {INPUT_PATH}")

    print(f"Input images: {len(image_paths)}")
    print("Loading ResNet-50...")
    resnet = load_resnet50()

    print("Extracting input features...")
    input_features, valid_paths = extract_features(resnet, image_paths)

    print("Loading clean feature library...")
    clean_features = np.load(CLEAN_FEATURE_PATH, allow_pickle=True)

    if clean_features.ndim == 1:
        clean_features = clean_features.reshape(1, -1)

    if clean_features.shape[1] != input_features.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: clean={clean_features.shape[1]}, input={input_features.shape[1]}"
        )

    print("Fitting clean reference distribution...")
    ref_model = LedoitWolf().fit(clean_features)

    print("Computing Mahalanobis distances...")
    distances = mahalanobis_distance(input_features, ref_model.location_, ref_model.precision_)

    print("Loading YOLO model...")
    yolo = YOLO(str(YOLO_MODEL_PATH))

    rows = []
    yolo_calls = 0
    total_start = time.perf_counter()

    for image_path, distance in zip(valid_paths, distances):
        start = time.perf_counter()

        distance = float(distance)
        s_score = laplacian_score(image_path) if distance <= T_DIRTY else float("nan")
        route = route_image(distance, s_score)

        boxes = []
        output_path = ""
        sent_to_yolo = "No"
        compensation_triggered = "No"

        if route == "Reject_OOD":
            output_path = copy_image(image_path, REJECT_DIR)
            detection_result = "Rejected"

        elif route == "Review_Dirty":
            output_path = copy_image(image_path, REVIEW_DIR)
            detection_result = "Review"

        elif route in {"Detect_Normal", "Detect_Normal_UnknownBlur"}:
            sent_to_yolo = "Yes"
            yolo_calls += 1
            boxes, output_path = run_yolo_normal(yolo, image_path)
            detection_result = "CrackDetected" if boxes else "NotDetected"

        elif route == "Detect_BlurComp":
            sent_to_yolo = "Yes"
            compensation_triggered = "Yes"
            yolo_calls += 1
            boxes, output_path = run_yolo_blur_comp(yolo, image_path, s_score)
            detection_result = "CrackDetected" if boxes else "NotDetected"

        else:
            detection_result = "UnknownRoute"

        runtime_ms = (time.perf_counter() - start) * 1000

        rows.append({
            "ImageName": image_path.name,
            "InputPath": str(image_path),
            "MahalanobisDistance": round(distance, 6),
            "LaplacianScore": None if np.isnan(s_score) else round(float(s_score), 6),
            "Route": route,
            "SentToYOLO": sent_to_yolo,
            "CompensationTriggered": compensation_triggered,
            "DetectionCount": len(boxes),
            "DetectionResult": detection_result,
            "RawConfidences": json.dumps(
                [round(float(b["raw_confidence"]), 6) for b in boxes],
                ensure_ascii=False,
            ),
            "FinalConfidences": json.dumps(
                [round(float(b["final_confidence"]), 6) for b in boxes],
                ensure_ascii=False,
            ),
            "OutputPath": str(output_path),
            "Runtime_ms": round(runtime_ms, 3),
        })

    df = pd.DataFrame(rows)

    summary = {
        "input_path": str(INPUT_PATH),
        "clean_feature_path": str(CLEAN_FEATURE_PATH),
        "yolo_model_path": str(YOLO_MODEL_PATH),
        "n_images": int(len(df)),
        "yolo_invocations": int(yolo_calls),
        "thresholds": {
            "T_DIRTY": T_DIRTY,
            "T_OOD": T_OOD,
            "S_BLUR_THRESHOLD": S_BLUR_THRESHOLD,
            "C_BASE": C_BASE,
            "LOW_CONF": LOW_CONF,
            "GAMMA_BLUR": GAMMA_BLUR,
        },
        "route_counts": df["Route"].value_counts().to_dict(),
        "detection_counts": df["DetectionResult"].value_counts().to_dict(),
        "compensation_count": int((df["CompensationTriggered"] == "Yes").sum()),
        "total_runtime_ms": round((time.perf_counter() - total_start) * 1000, 3),
        "review_by_hand_dir": str(REVIEW_DIR),
        "reject_ood_dir": str(REJECT_DIR),
        "detected_crack_dir": str(DETECTED_DIR),
        "no_crack_dir": str(NO_CRACK_DIR),
    }

    save_results(df, summary)

    print("System pipeline completed.")
    print(f"Results CSV: {RESULT_CSV}")
    print(f"Review images: {REVIEW_DIR}")
    print(f"Summary JSON: {SUMMARY_JSON}")


if __name__ == "__main__":
    main()