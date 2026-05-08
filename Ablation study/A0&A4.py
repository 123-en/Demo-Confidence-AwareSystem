import json
from pathlib import Path

import pandas as pd


A0_PATH = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\ablation_outputs\results_A0_direct_yolo_reviewed.xlsx")
A4_PATH = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\ablation_outputs\results_A4_full_system_reviewed.xlsx")

OUTPUT_DIR = Path(r"D:\CE5001\ultralytics-main\ablation_test_300\ablation_metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUTPUT_DIR / "ablation_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "ablation_summary.json"

REQUIRED_COLUMNS = [
    "SceneType",
    "HasConcreteCrack",
    "DetectionResult",
    "SentToYOLO",
    "ManualJudgement",
    "Runtime_ms",
]


def read_table(path):
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path, encoding="utf-8-sig")


def safe_div(a, b):
    return a / b if b else 0.0


def normalize_columns(df, columns):
    for col in columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def detection_metrics(df):
    tp = ((df["HasConcreteCrack"] == "Yes") & (df["DetectionResult"] == "CrackDetected")).sum()
    fn = ((df["HasConcreteCrack"] == "Yes") & (df["DetectionResult"] != "CrackDetected")).sum()
    fp = ((df["HasConcreteCrack"] == "No") & (df["DetectionResult"] == "CrackDetected")).sum()

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    return precision, recall, f1


def compute_metrics(df, method):
    df = normalize_columns(df.copy(), REQUIRED_COLUMNS[:-1])

    workflow_success = safe_div((df["ManualJudgement"] == "Correct").sum(), len(df))

    df_normal_blur = df[df["SceneType"].isin(["normal", "blur"])]
    precision, recall, f1 = detection_metrics(df_normal_blur)

    df_blur = df[df["SceneType"] == "blur"]
    _, blur_recall, _ = detection_metrics(df_blur)

    runtime = pd.to_numeric(df["Runtime_ms"], errors="coerce").fillna(0)

    return {
        "Method": method,
        "WorkflowSuccess": round(workflow_success, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "BlurRecall": round(blur_recall, 4),
        "YOLO_Calls": int((df["SentToYOLO"] == "Yes").sum()),
        "TotalRuntime_ms": round(runtime.sum(), 2),
        "AvgRuntime_ms": round(runtime.mean(), 2),
    }


def main():
    results = [
        compute_metrics(read_table(A0_PATH), "A0_DirectYOLO"),
        compute_metrics(read_table(A4_PATH), "A4_FullSystem"),
    ]

    df_summary = pd.DataFrame(results)
    df_summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("Metrics completed.")
    print(df_summary.to_string(index=False))
    print(f"Saved to: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()