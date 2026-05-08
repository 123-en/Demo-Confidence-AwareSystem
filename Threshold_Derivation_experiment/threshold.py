import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import auc, roc_curve


FEATURE_ROOT = Path("feature_outputs")
OUTPUT_DIR = Path("mahalanobis_analysis_results_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "clean": ("features_clean.npy", "filenames_clean.npy"),
    "normal": ("features_normal.npy", "filenames_normal.npy"),
    "blur": ("features_blur.npy", "filenames_blur.npy"),
    "Dirty Images": ("features_dirty_moderate.npy", "filenames_dirty_moderate.npy"),
    "Non-Concrete OOD Images": ("features_asphalt.npy", "filenames_asphalt.npy"),
}

TARGET_KEEP_RATE = 0.95
OOD_QUANTILES = [90, 95, 97.5, 99]
DIRTY_QUANTILES = [70, 75, 80, 85, 90, 95]
BINS = 40
FIG_DPI = 300

PLOT_NAME_MAP = {
    "Non-Concrete OOD Images": "OOD",
    "Dirty Images": "dirty",
}


def load_features(feat_path, name_path):
    if not feat_path.exists():
        return None, None

    features = np.load(feat_path, allow_pickle=True)
    names = (
        np.load(name_path, allow_pickle=True)
        if name_path.exists()
        else np.array([f"{feat_path.stem}_{i:06d}" for i in range(len(features))], dtype=object)
    )

    return features, names


def mahalanobis_distance(features, mean, precision):
    delta = features - mean
    md2 = np.einsum("ij,jk,ik->i", delta, precision, delta)
    return np.sqrt(np.clip(md2, 0, None))


def summarize(group, values):
    values = np.asarray(values)
    return {
        "group": group,
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(np.min(values)),
        "p5": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def save_distances(distances, filenames, save_path):
    rows = []

    for group, values in distances.items():
        names = filenames.get(group)

        if names is None or len(names) != len(values):
            names = [f"{group}_{i:06d}" for i in range(len(values))]

        rows.extend(
            {
                "group": group,
                "filename": str(name),
                "mahalanobis_distance": float(distance),
            }
            for name, distance in zip(names, values)
        )

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return df


def compute_roc(negative_dist, positive_dist):
    y_true = np.r_[np.zeros(len(negative_dist)), np.ones(len(positive_dist))]
    scores = np.r_[negative_dist, positive_dist]

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    best_idx = np.argmax(tpr - fpr)

    return {
        "auc": float(roc_auc),
        "threshold": float(thresholds[best_idx]),
        "tpr": float(tpr[best_idx]),
        "fpr": float(fpr[best_idx]),
        "youden": float(tpr[best_idx] - fpr[best_idx]),
        "fpr_curve": fpr,
        "tpr_curve": tpr,
        "thresholds_curve": thresholds,
    }


def evaluate_threshold(normal_dist, target_dist, threshold):
    normal_keep_rate = float(np.mean(normal_dist <= threshold))
    target_reject_rate = float(np.mean(target_dist > threshold))
    balanced_score = 0.5 * (normal_keep_rate + target_reject_rate)
    return normal_keep_rate, target_reject_rate, balanced_score


def choose_threshold(
    normal_dist,
    target_dist,
    quantiles,
    target_metric,
    quantile_source,
    max_threshold=None,
):
    rows = []

    for q in quantiles:
        threshold = float(np.percentile(normal_dist, q))
        if max_threshold is not None:
            threshold = min(threshold, float(max_threshold))

        keep, reject, score = evaluate_threshold(normal_dist, target_dist, threshold)

        rows.append({
            "source": quantile_source,
            "quantile": q,
            "threshold": threshold,
            "normal_keep_rate": keep,
            target_metric: reject,
            "balanced_score": score,
        })

    roc = compute_roc(normal_dist, target_dist)
    threshold = float(roc["threshold"])
    if max_threshold is not None:
        threshold = min(threshold, float(max_threshold))

    keep, reject, score = evaluate_threshold(normal_dist, target_dist, threshold)

    rows.append({
        "source": "roc_youden",
        "quantile": None,
        "threshold": threshold,
        "normal_keep_rate": keep,
        target_metric: reject,
        "balanced_score": score,
    })

    df = pd.DataFrame(rows)
    valid = df[df["normal_keep_rate"] >= TARGET_KEEP_RATE]

    if len(valid):
        best = valid.sort_values([target_metric, "threshold"], ascending=[False, True]).iloc[0]
        note = "Selected under normal keep-rate constraint."
    else:
        best = df.sort_values(["balanced_score", "threshold"], ascending=[False, True]).iloc[0]
        note = "No threshold met the keep-rate target; selected by balanced score."

    result = {
        "recommended_threshold": float(best["threshold"]),
        "selection_note": note,
        "selected_source": str(best["source"]),
        "selected_quantile": None if pd.isna(best["quantile"]) else float(best["quantile"]),
        "normal_keep_rate": float(best["normal_keep_rate"]),
        target_metric: float(best[target_metric]),
        "balanced_score": float(best["balanced_score"]),
        "roc_auc": float(roc["auc"]),
        "roc_youden_threshold": float(roc["threshold"]),
    }

    return df, result, roc


def plot_groups(distances):
    return {
        PLOT_NAME_MAP.get(group, group): values
        for group, values in distances.items()
        if group != "clean"
    }


def add_thresholds(thresholds, kind):
    for name, value in thresholds.items():
        if value is None:
            continue

        if kind == "box":
            plt.axhline(value, linestyle="--", linewidth=2, label=f"{name} = {value:.2f}")
        else:
            plt.axvline(value, linestyle="--", linewidth=2, label=f"{name} = {value:.2f}")


def plot_distribution(kind, distances, thresholds, overlap, save_path):
    distances = plot_groups(distances)
    plt.figure(figsize=(10, 6))

    if kind == "hist":
        for name, values in distances.items():
            plt.hist(values, bins=BINS, density=True, alpha=0.45, label=name)
        plt.xlabel("Mahalanobis Distance")
        plt.ylabel("Density")
        plt.title("Histogram of Mahalanobis Distances")

    elif kind == "box":
        labels = list(distances)
        plt.boxplot([distances[k] for k in labels], labels=labels, showfliers=False)
        plt.ylabel("Mahalanobis Distance")
        plt.title("Boxplot of Mahalanobis Distances")

    elif kind == "cdf":
        for name, values in distances.items():
            x = np.sort(values)
            y = np.arange(1, len(x) + 1) / len(x)
            plt.plot(x, y, linewidth=2, label=name)
        plt.xlabel("Mahalanobis Distance")
        plt.ylabel("Empirical CDF")
        plt.title("CDF of Mahalanobis Distances")

    add_thresholds(thresholds, kind)

    if overlap is not None and kind in {"hist", "cdf"}:
        plt.axvspan(overlap[0], overlap[1], alpha=0.15, label="Severely dirty domain")

    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIG_DPI)
    plt.close()


def plot_roc(info, title, save_path):
    plt.figure(figsize=(8, 6))
    plt.plot(info["fpr_curve"], info["tpr_curve"], linewidth=2, label=f"AUC = {info['auc']:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.scatter([info["fpr"]], [info["tpr"]], s=60, label=f"Best threshold = {info['threshold']:.2f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIG_DPI)
    plt.close()


def plot_threshold_curve(df, target_metric, target_label, title, save_path):
    x = df["threshold"].values

    plt.figure(figsize=(8, 6))
    plt.plot(x, df["normal_keep_rate"].values, marker="o", linewidth=2, label="Normal keep rate")
    plt.plot(x, df[target_metric].values, marker="o", linewidth=2, label=target_label)
    plt.xlabel("Threshold")
    plt.ylabel("Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIG_DPI)
    plt.close()


def write_report(distances, ood_result, dirty_result, overlap):
    lines = [
        "Mahalanobis Distance Analysis Report",
        "=" * 60,
        "",
        "Reference distribution: clean feature library",
        "",
    ]

    lines.extend(f"{group}: n = {len(values)}" for group, values in distances.items())

    lines += [
        "",
        "Threshold results:",
        f"OOD threshold = {ood_result['recommended_threshold']:.4f}",
        f"OOD normal_keep_rate = {ood_result['normal_keep_rate']:.4f}",
        f"OOD asphalt_reject_rate = {ood_result['asphalt_reject_rate']:.4f}",
        f"OOD ROC AUC = {ood_result['roc_auc']:.4f}",
        "",
    ]

    if dirty_result:
        lines += [
            f"Dirty threshold = {dirty_result['recommended_threshold']:.4f}",
            f"Dirty normal_keep_rate = {dirty_result['normal_keep_rate']:.4f}",
            f"Dirty isolation_rate = {dirty_result['dirty_isolation_rate']:.4f}",
            f"Dirty ROC AUC = {dirty_result['roc_auc']:.4f}",
            "",
        ]

    if overlap:
        lines += [
            "Severity logic:",
            f"The overlap between OOD images and Dirty images is [{overlap[0]:.2f}, {overlap[1]:.2f}].",
            "Images in this range are classified as Severely Dirty.",
            "",
        ]

    lines += [
        "Blur was used only for descriptive comparison.",
        "Smaller Mahalanobis distances indicate higher similarity to the clean training domain.",
        "Larger Mahalanobis distances indicate stronger deviation from the clean training domain.",
    ]

    with open(OUTPUT_DIR / "analysis_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    features, filenames = {}, {}

    for group, (feat_file, name_file) in FILES.items():
        features[group], filenames[group] = load_features(
            FEATURE_ROOT / feat_file,
            FEATURE_ROOT / name_file,
        )

    required = ["clean", "normal", "Dirty Images", "Non-Concrete OOD Images"]
    missing = [group for group in required if features[group] is None]

    if missing:
        raise FileNotFoundError(f"Missing feature files: {missing}")

    for group, values in features.items():
        print(f"{group}: {None if values is None else values.shape}")

    model = LedoitWolf().fit(features["clean"])

    distances = {
        group: mahalanobis_distance(values, model.location_, model.precision_)
        for group, values in features.items()
        if values is not None
    }

    min_ood = float(np.min(distances["Non-Concrete OOD Images"]))
    max_dirty = float(np.max(distances["Dirty Images"]))
    overlap = (min_ood, max_dirty) if min_ood < max_dirty else None

    pd.DataFrame(
        summarize(group, values) for group, values in distances.items()
    ).to_csv(OUTPUT_DIR / "distance_summary.csv", index=False, encoding="utf-8-sig")

    save_distances(distances, filenames, OUTPUT_DIR / "all_distances.csv")

    df_ood, ood_result, roc_ood = choose_threshold(
        normal_dist=distances["normal"],
        target_dist=distances["Non-Concrete OOD Images"],
        quantiles=OOD_QUANTILES,
        target_metric="asphalt_reject_rate",
        quantile_source="normal_quantile",
    )

    df_ood.to_csv(OUTPUT_DIR / "ood_threshold_candidates.csv", index=False, encoding="utf-8-sig")

    ood_result["recommended_threshold"] = 85.0
    ood_result["selection_note"] = "Manually set to 85.0."

    normal_in = distances["normal"][distances["normal"] <= ood_result["recommended_threshold"]]
    dirty_in = distances["Dirty Images"][distances["Dirty Images"] <= ood_result["recommended_threshold"]]

    dirty_result = None
    roc_dirty = None
    df_dirty = None

    if len(normal_in) and len(dirty_in):
        df_dirty, dirty_result, roc_dirty = choose_threshold(
            normal_dist=normal_in,
            target_dist=dirty_in,
            quantiles=DIRTY_QUANTILES,
            target_metric="dirty_isolation_rate",
            quantile_source="normal_retained_quantile",
            max_threshold=ood_result["recommended_threshold"],
        )

        df_dirty.to_csv(OUTPUT_DIR / "dirty_threshold_candidates.csv", index=False, encoding="utf-8-sig")

        original = dirty_result["recommended_threshold"]
        dirty_result["recommended_threshold"] = float(round(original))
        dirty_result["selection_note"] = f"Rounded from {original:.4f}."

    final_result = {
        "ood_threshold": ood_result,
        "dirty_threshold": dirty_result,
        "severely_dirty_domain": {
            "start": overlap[0],
            "end": overlap[1],
            "description": "Statistical overlap between OOD minimum and Dirty Images maximum.",
        } if overlap else None,
        "notes": {
            "blur_used_for_thresholding": False,
            "blur_usage": "descriptive analysis only",
            "dirty_mild_removed": True,
            "dirty_mild_reason": "too close to normal for robust second-stage thresholding",
        },
    }

    with open(OUTPUT_DIR / "final_threshold_results.json", "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    thresholds = {
        "OOD threshold": ood_result["recommended_threshold"],
        "dirty threshold": None if dirty_result is None else dirty_result["recommended_threshold"],
    }

    plot_distribution("hist", distances, thresholds, overlap, OUTPUT_DIR / "histogram_mahalanobis.png")
    plot_distribution("box", distances, thresholds, overlap, OUTPUT_DIR / "boxplot_mahalanobis.png")
    plot_distribution("cdf", distances, thresholds, overlap, OUTPUT_DIR / "cdf_mahalanobis.png")

    plot_roc(roc_ood, "ROC for OOD Threshold", OUTPUT_DIR / "roc_ood_normal_vs_non_concrete_ood.png")
    plot_threshold_curve(
        df_ood,
        "asphalt_reject_rate",
        "OOD reject rate",
        "OOD Threshold Performance",
        OUTPUT_DIR / "ood_threshold_curve.png",
    )

    if roc_dirty is not None and df_dirty is not None:
        plot_roc(roc_dirty, "ROC for Dirty Threshold", OUTPUT_DIR / "roc_dirty_normal_vs_dirty.png")
        plot_threshold_curve(
            df_dirty,
            "dirty_isolation_rate",
            "dirty isolation rate",
            "Dirty Threshold Performance",
            OUTPUT_DIR / "dirty_threshold_curve.png",
        )

    write_report(distances, ood_result, dirty_result, overlap)

    print(json.dumps(final_result, indent=4, ensure_ascii=False))
    print(f"Results saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()