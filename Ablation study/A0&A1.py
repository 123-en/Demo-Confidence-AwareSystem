import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


IMAGE_DIR = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\test_image")
METADATA_PATH = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\meta\ablation_metadata.xlsx")
ROUTE_RESULTS_PATH = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\route_results.xlsx")
MODEL_PATH = r"D:\CE5001\ultralytics-main\runs\detect\train19\weights\best.pt"

OUTPUT_DIR = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\ablation_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

A0_CSV_PATH = OUTPUT_DIR / "results_A0_direct_yolo.csv"
A4_CSV_PATH = OUTPUT_DIR / "results_A4_full_system.csv"
A0_XLSX_PATH = OUTPUT_DIR / "results_A0_direct_yolo.xlsx"
A4_XLSX_PATH = OUTPUT_DIR / "results_A4_full_system.xlsx"
SUMMARY_JSON_PATH = OUTPUT_DIR / "run_summary_A0_A4.json"

C_BASE = 0.452
LOW_CONF = 0.10
S_BLUR_THRESHOLD = 20.0
GAMMA_BLUR = 0.3

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_table(path):
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    raise ValueError(f"Unsupported file format: {path.suffix}")


def get_image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )


def compute_laplacian_score(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return float("nan")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def adjust_confidence(conf_raw, lap_score):
    if np.isnan(lap_score) or lap_score >= S_BLUR_THRESHOLD:
        return conf_raw

    blur_severity = (S_BLUR_THRESHOLD - lap_score) / S_BLUR_THRESHOLD
    blur_severity = np.clip(blur_severity, 0.0, 1.0)

    return conf_raw + GAMMA_BLUR * blur_severity * (1 - conf_raw)


def round_list(values, ndigits=3):
    return [round(float(v), ndigits) for v in values]


def save_outputs(df, csv_path, xlsx_path, name):
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        df.to_excel(xlsx_path, index=False)
    except Exception as e:
        print(f"Skipped {name} Excel export: {e}")


def get_yolo_confidences(model, image_path, conf):
    result = model(str(image_path), conf=conf, verbose=False)[0]

    if result.boxes is None:
        return []

    return result.boxes.conf.cpu().numpy().tolist()


def run_a0(model, df_all, image_paths):
    rows = []
    total_runtime = 0.0
    yolo_count = 0

    for _, row in df_all.iterrows():
        image_name = row["ImageName"]
        image_path = image_paths.get(image_name)

        if image_path is None:
            print(f"Image not found, skipped: {image_name}")
            continue

        start = time.perf_counter()

        confs = round_list(get_yolo_confidences(model, image_path, C_BASE))
        yolo_count += 1

        runtime_ms = (time.perf_counter() - start) * 1000
        total_runtime += runtime_ms

        rows.append({
            "ImageName": image_name,
            "SceneType": row["SceneType"],
            "HasConcreteCrack": row["HasConcreteCrack"],
            "ExpectedRoute": row["ExpectedRoute"],
            "Method": "A0_DirectYOLO",
            "PredictedRoute": "NoRouting",
            "SentToYOLO": "Yes",
            "LaplacianScore": "",
            "CompensationTriggered": "No",
            "DetectionCount": len(confs),
            "FinalConfidences": str(confs),
            "DetectionResult": "CrackDetected" if confs else "NotDetected",
            "Runtime_ms": round(runtime_ms, 3),
            "ManualJudgement": "",
            "Notes": "",
        })

    return pd.DataFrame(rows), total_runtime, yolo_count


def run_a4(model, df_all, image_paths):
    rows = []
    total_runtime = 0.0
    yolo_count = 0

    for _, row in df_all.iterrows():
        image_name = row["ImageName"]
        image_path = image_paths.get(image_name)

        if image_path is None:
            print(f"Image not found, skipped: {image_name}")
            continue

        start = time.perf_counter()

        final_route = row["FinalRoute"]
        sent_to_yolo = "No"
        lap_score = ""
        compensation_triggered = "No"
        final_confs = []

        if final_route == "Reject_OOD":
            detection_result = "Rejected"

        elif final_route == "Review_Dirty":
            detection_result = "Review"

        elif final_route == "Detect_Normal":
            sent_to_yolo = "Yes"
            yolo_count += 1

            final_confs = round_list(get_yolo_confidences(model, image_path, C_BASE))
            detection_result = "CrackDetected" if final_confs else "NotDetected"

        elif final_route == "Detect_BlurComp":
            sent_to_yolo = "Yes"
            compensation_triggered = "Yes"
            yolo_count += 1

            lap_value = compute_laplacian_score(image_path)
            lap_score = "" if np.isnan(lap_value) else round(lap_value, 3)

            result = model(str(image_path), conf=LOW_CONF, verbose=False)[0]
            adjusted_confs = []

            if result.boxes is not None:
                for box in result.boxes:
                    conf_raw = float(box.conf[0].cpu().numpy())
                    conf_adj = adjust_confidence(conf_raw, lap_value)

                    if conf_adj >= C_BASE:
                        adjusted_confs.append(conf_adj)

            final_confs = round_list(adjusted_confs)
            detection_result = "CrackDetected" if final_confs else "NotDetected"

        else:
            detection_result = "UnknownRoute"

        runtime_ms = (time.perf_counter() - start) * 1000
        total_runtime += runtime_ms

        rows.append({
            "ImageName": image_name,
            "SceneType": row["SceneType"],
            "HasConcreteCrack": row["HasConcreteCrack"],
            "ExpectedRoute": row["ExpectedRoute"],
            "Method": "A4_FullSystem",
            "PredictedRoute": final_route,
            "SentToYOLO": sent_to_yolo,
            "LaplacianScore": lap_score,
            "CompensationTriggered": compensation_triggered,
            "DetectionCount": len(final_confs),
            "FinalConfidences": str(final_confs),
            "DetectionResult": detection_result,
            "Runtime_ms": round(runtime_ms, 3),
            "ManualJudgement": "",
            "Notes": "",
        })

    return pd.DataFrame(rows), total_runtime, yolo_count


def validate_inputs():
    for path, label in [
        (IMAGE_DIR, "image directory"),
        (METADATA_PATH, "metadata file"),
        (ROUTE_RESULTS_PATH, "route results file"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")


def prepare_data():
    df_meta = read_table(METADATA_PATH)
    df_route = read_table(ROUTE_RESULTS_PATH)

    meta_required = {"ImageName", "SceneType", "HasConcreteCrack", "ExpectedRoute"}
    route_required = {"ImageName", "FinalRoute"}

    missing_meta = meta_required - set(df_meta.columns)
    missing_route = route_required - set(df_route.columns)

    if missing_meta:
        raise ValueError(f"Missing metadata columns: {missing_meta}")
    if missing_route:
        raise ValueError(f"Missing route columns: {missing_route}")

    df_meta["ImageName"] = df_meta["ImageName"].astype(str).str.strip()
    df_route["ImageName"] = df_route["ImageName"].astype(str).str.strip()
    df_route["FinalRoute"] = df_route["FinalRoute"].astype(str).str.strip()

    df_all = pd.merge(
        df_meta,
        df_route[["ImageName", "FinalRoute"]],
        on="ImageName",
        how="left",
    )

    if df_all.empty:
        raise ValueError("Merged table is empty. Check ImageName consistency.")

    return df_all


def main():
    validate_inputs()

    df_all = prepare_data()
    image_paths = {p.name: p for p in get_image_files(IMAGE_DIR)}

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    print("Running A0: Direct YOLO...")
    df_a0, a0_runtime, a0_yolo_count = run_a0(model, df_all, image_paths)
    save_outputs(df_a0, A0_CSV_PATH, A0_XLSX_PATH, "A0")

    print("Running A4: Full System...")
    df_a4, a4_runtime, a4_yolo_count = run_a4(model, df_all, image_paths)
    save_outputs(df_a4, A4_CSV_PATH, A4_XLSX_PATH, "A4")

    summary = {
        "n_images": int(len(df_all)),
        "A0": {
            "yolo_invocations": int(a0_yolo_count),
            "total_runtime_ms": round(a0_runtime, 3),
            "avg_runtime_ms_per_image": round(a0_runtime / max(len(df_a0), 1), 3),
        },
        "A4": {
            "yolo_invocations": int(a4_yolo_count),
            "total_runtime_ms": round(a4_runtime, 3),
            "avg_runtime_ms_per_image": round(a4_runtime / max(len(df_a4), 1), 3),
        },
    }

    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    print("A0 and A4 results generated.")
    print(f"A0 CSV: {A0_CSV_PATH}")
    print(f"A4 CSV: {A4_CSV_PATH}")
    print(f"Summary: {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()