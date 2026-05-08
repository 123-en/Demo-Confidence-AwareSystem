import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ================= 1. Configuration =================
# Clear image folder
CLEAR_IMG_DIR = r"D:\桌面\CE5001\ultralytics-main\docs\en\datasets\bvn\images\images_detect"

# Blurred image folder
BLURRED_IMG_DIR = r"D:\桌面\CE5001\ultralytics-main\docs\en\datasets\bvn\images\blur_detect_image"

# Output folders
OUTPUT_IMG_DIR = r"D:\桌面\CE5001\ultralytics-main\experiment_1\compare_results\blur_compensation"
OUTPUT_CSV_PATH = r"D:\桌面\CE5001\ultralytics-main\experiment_1\blur_results.csv"
OUTPUT_EXCEL_PATH = r"D:\桌面\CE5001\ultralytics-main\experiment_1\blur_results.xlsx"

# Laplacian score outputs
OUTPUT_SCORE_CSV_PATH = r"D:\桌面\CE5001\ultralytics-main\experiment_1\laplacian_scores.csv"
OUTPUT_SCORE_EXCEL_PATH = r"D:\桌面\CE5001\ultralytics-main\experiment_1\laplacian_scores.xlsx"
OUTPUT_SCORE_DIST_FIG = r"D:\桌面\CE5001\ultralytics-main\experiment_1\laplacian_score_distribution.png"
OUTPUT_SCORE_SCATTER_FIG = r"D:\桌面\CE5001\ultralytics-main\experiment_1\laplacian_score_scatter.png"
OUTPUT_SCORE_PAIR_FIG = r"D:\桌面\CE5001\ultralytics-main\experiment_1\laplacian_score_pairwise.png"

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

# Core parameters
C_BASE = 0.452
S_BLUR_THRESHOLD = 20.0
GAMMA_BLUR = 0.3

# Model path
MODEL_PATH = r"D:\桌面\CE5001\ultralytics-main\runs\detect\train19\weights\best.pt"

valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')


# ================= 2. Helper Functions =================
def get_blur_score(img_bgr):
    """Compute Laplacian variance score S."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def adjust_confidence(conf_raw, s_score):
    """Blur compensation mapping function."""
    if s_score < S_BLUR_THRESHOLD:
        blur_severity = (S_BLUR_THRESHOLD - s_score) / S_BLUR_THRESHOLD
        blur_severity = max(0.0, min(blur_severity, 1.0))
        conf_adj = conf_raw + GAMMA_BLUR * blur_severity * (1 - conf_raw)
        return conf_adj
    return conf_raw


def get_image_files(folder):
    """Get valid image files from folder."""
    if not os.path.exists(folder):
        return []
    return [f for f in os.listdir(folder) if f.lower().endswith(valid_extensions)]


def extract_blur_level(filename):
    """Extract blur tag such as k41 from xxx_k41.jpg."""
    name_without_ext = os.path.splitext(filename)[0]
    return name_without_ext.split('_')[-1] if '_' in name_without_ext else "unknown"


def get_pair_id(filename):
    """
    Convert blurred name to its base pair id.
    Example:
        crack_001_k41.jpg -> crack_001
        crack_001.jpg     -> crack_001
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.split('_')
    if len(parts) >= 2 and re.fullmatch(r'k\d+', parts[-1].lower()):
        return '_'.join(parts[:-1])
    return stem


def compute_scores_for_folder(folder, image_type):
    """Compute Laplacian scores for all images in a folder."""
    rows = []
    image_files = get_image_files(folder)

    for filename in image_files:
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue

        s_score = get_blur_score(img)
        rows.append({
            "FileName": filename,
            "ImageType": image_type,
            "PairID": get_pair_id(filename),
            "BlurTag": extract_blur_level(filename) if image_type == "Blurred" else "clear",
            "LaplacianScore": round(float(s_score), 4),
            "TriggerCompensation": "Yes" if s_score < S_BLUR_THRESHOLD else "No"
        })
    return rows


def plot_score_distribution(df_scores):
    """Plot score distribution comparison."""
    df_clear = df_scores[df_scores["ImageType"] == "Clear"]
    df_blur = df_scores[df_scores["ImageType"] == "Blurred"]

    plt.figure(figsize=(10, 6))
    plt.hist(df_clear["LaplacianScore"], bins=30, alpha=0.65, label="Clear Images", density=True)
    plt.hist(df_blur["LaplacianScore"], bins=30, alpha=0.65, label="Blurred Images", density=True)
    plt.axvline(S_BLUR_THRESHOLD, linestyle='--', linewidth=2, label=f"Blur Threshold = {S_BLUR_THRESHOLD:.1f}")

    clear_mean = df_clear["LaplacianScore"].mean() if not df_clear.empty else 0
    blur_mean = df_blur["LaplacianScore"].mean() if not df_blur.empty else 0
    plt.axvline(clear_mean, linestyle='-.', linewidth=2, label=f"Clear Mean = {clear_mean:.2f}")
    plt.axvline(blur_mean, linestyle='-.', linewidth=2, label=f"Blurred Mean = {blur_mean:.2f}")

    plt.title("Distribution of Laplacian Scores: Clear vs Blurred Images")
    plt.xlabel("Laplacian Score (Variance of Laplacian)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_SCORE_DIST_FIG, dpi=300)
    plt.close()


def plot_score_scatter(df_scores):
    """Plot scatter chart of Laplacian scores."""
    df_clear = df_scores[df_scores["ImageType"] == "Clear"].reset_index(drop=True)
    df_blur = df_scores[df_scores["ImageType"] == "Blurred"].reset_index(drop=True)

    plt.figure(figsize=(12, 6))
    if not df_clear.empty:
        plt.scatter(range(len(df_clear)), df_clear["LaplacianScore"], label="Clear Images", alpha=0.8, marker='o')
    if not df_blur.empty:
        plt.scatter(range(len(df_blur)), df_blur["LaplacianScore"], label="Blurred Images", alpha=0.8, marker='x')

    plt.axhline(S_BLUR_THRESHOLD, linestyle='--', linewidth=2, label=f"Blur Threshold = {S_BLUR_THRESHOLD:.1f}")

    plt.title("Per-Image Laplacian Scores")
    plt.xlabel("Image Index")
    plt.ylabel("Laplacian Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_SCORE_SCATTER_FIG, dpi=300)
    plt.close()


def plot_pairwise_scores(df_scores):
    """
    Plot paired clear vs blurred scores if PairID matches.
    """
    df_clear = df_scores[df_scores["ImageType"] == "Clear"][["PairID", "LaplacianScore"]].rename(
        columns={"LaplacianScore": "ClearScore"}
    )
    df_blur = df_scores[df_scores["ImageType"] == "Blurred"][["PairID", "FileName", "LaplacianScore"]].rename(
        columns={"LaplacianScore": "BlurredScore"}
    )

    df_pair = pd.merge(df_blur, df_clear, on="PairID", how="inner")
    if df_pair.empty:
        print("No matched clear-blurred pairs were found. Pairwise plot skipped.")
        return

    df_pair = df_pair.sort_values(by="BlurredScore", ascending=False).reset_index(drop=True)
    max_show = min(len(df_pair), 50)  # Avoid overly crowded figure
    df_show = df_pair.iloc[:max_show]

    plt.figure(figsize=(14, 7))
    x = np.arange(len(df_show))
    plt.plot(x, df_show["ClearScore"], marker='o', label="Clear Score")
    plt.plot(x, df_show["BlurredScore"], marker='x', label="Blurred Score")
    plt.axhline(S_BLUR_THRESHOLD, linestyle='--', linewidth=2, label=f"Blur Threshold = {S_BLUR_THRESHOLD:.1f}")

    plt.title("Pairwise Laplacian Score Comparison (Clear vs Blurred)")
    plt.xlabel("Paired Image Index")
    plt.ylabel("Laplacian Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_SCORE_PAIR_FIG, dpi=300)
    plt.close()

    print(f"Pairwise score plot saved to: {OUTPUT_SCORE_PAIR_FIG}")


# ================= 3. Step A: Compute and plot Laplacian scores =================
print("Computing Laplacian scores for clear and blurred images...")

score_rows = []
score_rows.extend(compute_scores_for_folder(CLEAR_IMG_DIR, "Clear"))
score_rows.extend(compute_scores_for_folder(BLURRED_IMG_DIR, "Blurred"))

if score_rows:
    df_scores = pd.DataFrame(score_rows)
    df_scores.to_csv(OUTPUT_SCORE_CSV_PATH, index=False, encoding='utf-8-sig')
    df_scores.to_excel(OUTPUT_SCORE_EXCEL_PATH, index=False)

    plot_score_distribution(df_scores)
    plot_score_scatter(df_scores)
    plot_pairwise_scores(df_scores)

    df_clear = df_scores[df_scores["ImageType"] == "Clear"]
    df_blur = df_scores[df_scores["ImageType"] == "Blurred"]

    print("\nLaplacian score statistics:")
    if not df_clear.empty:
        print(f"Clear images   | Count: {len(df_clear)} | Mean: {df_clear['LaplacianScore'].mean():.2f} | "
              f"Min: {df_clear['LaplacianScore'].min():.2f} | Max: {df_clear['LaplacianScore'].max():.2f}")
    if not df_blur.empty:
        print(f"Blurred images | Count: {len(df_blur)} | Mean: {df_blur['LaplacianScore'].mean():.2f} | "
              f"Min: {df_blur['LaplacianScore'].min():.2f} | Max: {df_blur['LaplacianScore'].max():.2f}")

    triggered = (df_blur["LaplacianScore"] < S_BLUR_THRESHOLD).sum() if not df_blur.empty else 0
    total_blur = len(df_blur)
    print(f"Blurred images triggering compensation: {triggered}/{total_blur}")

    print(f"\nLaplacian score table saved to: {OUTPUT_SCORE_EXCEL_PATH}")
    print(f"Distribution plot saved to: {OUTPUT_SCORE_DIST_FIG}")
    print(f"Scatter plot saved to: {OUTPUT_SCORE_SCATTER_FIG}")
else:
    print("No valid images found for Laplacian score analysis.")


# ================= 4. Step B: YOLO detection + compensation =================
print("\nLoading YOLO model...")
model = YOLO(MODEL_PATH)

results_data = []
image_files = get_image_files(BLURRED_IMG_DIR)

print(f"Found {len(image_files)} blurred images. Starting detection and compensation analysis...")

for filename in image_files:
    img_path = os.path.join(BLURRED_IMG_DIR, filename)

    name_without_ext = os.path.splitext(filename)[0]
    blur_level = name_without_ext.split('_')[-1] if '_' in name_without_ext else "unknown"

    img = cv2.imread(img_path)
    if img is None:
        continue

    s_score = get_blur_score(img)

    # Low initial conf to preserve weak detections
    res = model(img_path, conf=0.1, verbose=False)[0]

    img_raw = img.copy()
    img_adj = img.copy()

    cv2.putText(img_raw, f"NO COMP | S={s_score:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(img_adj, f"WITH COMP | S={s_score:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    raw_kept_confs = []
    adj_kept_confs = []

    for box in res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf_raw = float(box.conf[0].cpu().numpy())
        conf_adj = adjust_confidence(conf_raw, s_score)

        # No compensation
        if conf_raw >= C_BASE:
            raw_kept_confs.append(round(conf_raw, 3))
            cv2.rectangle(img_raw, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_raw, f"{conf_raw:.2f}", (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # With compensation
        if conf_adj >= C_BASE:
            adj_kept_confs.append(round(conf_adj, 3))
            cv2.rectangle(img_adj, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"+{conf_adj:.2f}" if (conf_adj >= C_BASE and conf_raw < C_BASE) else f"{conf_adj:.2f}"
            cv2.putText(img_adj, label, (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    concat_img = cv2.hconcat([img_raw, img_adj])
    save_img_path = os.path.join(OUTPUT_IMG_DIR, filename)
    cv2.imwrite(save_img_path, concat_img)

    results_data.append({
        "ImageName": filename,
        "BlurTag": blur_level,
        "LaplacianScore_S": round(s_score, 2),
        "NoComp_DetectionCount": len(raw_kept_confs),
        "NoComp_Confidences": str(raw_kept_confs),
        "WithComp_DetectionCount": len(adj_kept_confs),
        "WithComp_Confidences": str(adj_kept_confs),
        "RecoveredCrackCount": len(adj_kept_confs) - len(raw_kept_confs)
    })

    print(f"Processed: {filename} | S score: {s_score:.1f} | Recovered cracks: {len(adj_kept_confs) - len(raw_kept_confs)}")

#  5. Export detection results
if results_data:
    df = pd.DataFrame(results_data)
    try:
        df.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
        df.to_excel(OUTPUT_EXCEL_PATH, index=False)
        print("\nBatch detection and compensation analysis completed successfully.")
        print(f"Comparison images saved to: {OUTPUT_IMG_DIR}")
        print(f"Detection result table saved to: {OUTPUT_EXCEL_PATH}")
    except PermissionError:
        print("\nFailed to write output files. Please make sure the Excel file is not currently open.")
else:
    print("\nNo valid images found or no detections were produced.")