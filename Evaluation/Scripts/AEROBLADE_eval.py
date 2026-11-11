#Aeroblade


import argparse
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate AEROBLADE across seven predefined LOGRSO folds."
    )
    parser.add_argument(
        "--input-file", type=Path, required=True,
        help="Path to the AEROBLADE Excel workbook."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory for predictions and evaluation metrics."
    )
    return parser.parse_args()


args = parse_args()
FILE_PATH = args.input_file.expanduser().resolve()
OUTPUT_DIR = args.output_dir.expanduser().resolve()

SHEET_NAME = "Image Scores"

# Original AEROBLADE threshold
THRESHOLD = 0.01466

# Fold: (AI source, Real source, expected images per class)
DATASET_PAIRS = {
    1: ("StyleGAN2", "FFHQ", 500),
    2: ("SDXL", "MS-COCO", 500),
    3: ("DALL-E", "LAION", 500),
    4: ("BigGAN", "ImageNet", 250),
    5: ("Stable Diffusion", "RAISE", 500),
    6: ("DiT", "ImageNet", 250),
    7: ("DeepFloyd-IF", "LSUN", 500)
}


# ============================================================
# 2. LOAD DATASET
# ============================================================

if not FILE_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {FILE_PATH}"
    )

df = pd.read_excel(
    FILE_PATH,
    sheet_name=SHEET_NAME
)

df.columns = df.columns.astype(str).str.strip()

source_col = "Source Dataset"
label_col = "Ground_Truth"
score_col = "Reconstruction_Error"
fold_col = "Fold"
image_col = "Image_ID"

required_columns = [
    image_col,
    source_col,
    label_col,
    score_col,
    fold_col
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values found in required columns."
    )

df[source_col] = (
    df[source_col].astype(str).str.strip()
)

df[label_col] = (
    df[label_col].astype(str).str.strip()
)

df[score_col] = pd.to_numeric(
    df[score_col],
    errors="raise"
)

df[fold_col] = pd.to_numeric(
    df[fold_col],
    errors="raise"
)

if not np.isfinite(df[score_col]).all():
    raise ValueError(
        "Non-finite reconstruction scores found."
    )

if not df[fold_col].isin(DATASET_PAIRS.keys()).all():
    raise ValueError(
        "Invalid fold identifiers found."
    )

df[fold_col] = df[fold_col].astype(int)

valid_labels = {"AI-generated", "Real"}

if not set(df[label_col].unique()).issubset(valid_labels):
    raise ValueError(
        f"Unexpected ground-truth labels: "
        f"{df[label_col].unique().tolist()}"
    )


# ============================================================
# 3. GENERATE ACTUAL AND PREDICTED LABELS
# ============================================================

# AI-generated = 1
# Real = 0

df["Actual_Label"] = (
    df[label_col] == "AI-generated"
).astype(int)

# AEROBLADE:
# Lower reconstruction error indicates AI-generated.

df["Predicted_Label"] = (
    df[score_col] < THRESHOLD
).astype(int)

# Higher detection score indicates AI-generated.
# Used only for ROC-AUC calculation.

df["detection_score"] = -df[score_col]

# Standardize class labels for combined output.

df["class_label"] = np.where(
    df["Actual_Label"] == 1,
    "AI",
    "Real"
)


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def evaluate(data):

    y_true = data["Actual_Label"].to_numpy()
    y_pred = data["Predicted_Label"].to_numpy()
    scores = data["detection_score"].to_numpy()

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Evaluation requires both AI and Real images."
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        y_pred
    ) * 100

    tpr = tp / (tp + fn) * 100
    fpr = fp / (fp + tn) * 100

    auc = roc_auc_score(
        y_true,
        scores
    ) * 100

    return {
        "Total": int(len(data)),
        "AI": int((y_true == 1).sum()),
        "Real": int((y_true == 0).sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy (%)": float(accuracy),
        "TPR (%)": float(tpr),
        "FPR (%)": float(fpr),
        "AUC (%)": float(auc)
    }


# ============================================================
# 5. DATASET VALIDATION
# ============================================================

expected_total = sum(
    2 * config[2]
    for config in DATASET_PAIRS.values()
)

if len(df) != expected_total:
    raise ValueError(
        f"Expected {expected_total} images, "
        f"but found {len(df)}."
    )

duplicate_count = df.duplicated(
    subset=["Fold", "Image_ID"]
).sum()

if duplicate_count:
    raise ValueError(
        f"Found {duplicate_count} duplicate "
        f"(Fold, Image_ID) combinations."
    )

print("\n" + "=" * 80)
print("AEROBLADE - DATASET VALIDATION")
print("=" * 80)

print(f"Total images       : {len(df)}")
print(f"Total folds        : {df[fold_col].nunique()}")
print(f"LPIPS2 threshold   : {THRESHOLD}")
print(f"Duplicate fold IDs : {duplicate_count}")


# ============================================================
# 6. EVALUATE EACH FOLD
# ============================================================

results = []

for fold_number, (
    ai_source,
    real_source,
    expected_n
) in DATASET_PAIRS.items():

    pair_data = df[
        df[fold_col] == fold_number
    ].copy()

    ai_data = pair_data[
        pair_data["Actual_Label"] == 1
    ]

    real_data = pair_data[
        pair_data["Actual_Label"] == 0
    ]

    if len(ai_data) != expected_n:
        raise ValueError(
            f"Fold {fold_number}: "
            f"Expected {expected_n} AI images, "
            f"found {len(ai_data)}."
        )

    if len(real_data) != expected_n:
        raise ValueError(
            f"Fold {fold_number}: "
            f"Expected {expected_n} real images, "
            f"found {len(real_data)}."
        )

    if not (
        ai_data[source_col] == ai_source
    ).all():
        raise ValueError(
            f"Fold {fold_number}: "
            f"Incorrect AI dataset source. "
            f"Expected {ai_source}."
        )

    if not (
        real_data[source_col] == real_source
    ).all():
        raise ValueError(
            f"Fold {fold_number}: "
            f"Incorrect real dataset source. "
            f"Expected {real_source}."
        )

    metrics = evaluate(pair_data)

    results.append({
        "Fold": fold_number,
        "Dataset Pair": f"{ai_source} + {real_source}",
        **metrics
    })


# ============================================================
# 7. FINAL SEVEN-FOLD RESULTS
# ============================================================

fold_results = pd.DataFrame(results)

if fold_results["Total"].sum() != len(df):
    raise ValueError(
        "Fold totals do not match dataset size."
    )

print("\n" + "=" * 140)
print("AEROBLADE - FINAL SEVEN-FOLD RESULTS")
print("=" * 140)

display_columns = [
    "Fold",
    "Dataset Pair",
    "AI",
    "Real",
    "Total",
    "TP",
    "TN",
    "FP",
    "FN",
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]

print(
    fold_results[display_columns].to_string(
        index=False,
        formatters={
            "Accuracy (%)": "{:.2f}".format,
            "TPR (%)": "{:.2f}".format,
            "FPR (%)": "{:.2f}".format,
            "AUC (%)": "{:.2f}".format
        }
    )
)


# ============================================================
# 8. SEVEN-FOLD MEAN +/- STANDARD DEVIATION
# ============================================================

metric_columns = [
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]

means = fold_results[metric_columns].mean()
stds = fold_results[metric_columns].std(ddof=1)

summary_rows = []

print("\n" + "=" * 80)
print("SEVEN-FOLD MEAN +/- STANDARD DEVIATION")
print("=" * 80)

for metric in metric_columns:

    mean_value = float(means[metric])
    sd_value = float(stds[metric])

    print(
        f"{metric:15s}: "
        f"{mean_value:.2f} +/- {sd_value:.2f}%"
    )

    summary_rows.append({
        "Metric": metric,
        "Mean": mean_value,
        "SD": sd_value,
        "Mean +/- SD": (
            f"{mean_value:.2f} +/- {sd_value:.2f}"
        )
    })

summary_df = pd.DataFrame(summary_rows)


# ============================================================
# 9. COMBINE ALL IMAGE PREDICTIONS
# ============================================================

# Keep the original row order from the input workbook.
# Every image is included exactly once.

combined_predictions = pd.DataFrame({
    "No.": np.arange(1, len(df) + 1),
    "image_name": df[image_col].to_numpy(),
    "Score": df[score_col].to_numpy(),
    "class_label": df["class_label"].to_numpy(),
    "Actual_Label": df["Actual_Label"].to_numpy(),
    "Predicted_Label": df["Predicted_Label"].to_numpy()
})

# Verify combined predictions against fold results.

if len(combined_predictions) != fold_results["Total"].sum():
    raise ValueError(
        "Combined prediction count does not match "
        "the seven-fold evaluation count."
    )

print("\n" + "=" * 80)
print("COMBINED AEROBLADE PREDICTIONS")
print("=" * 80)

print(f"Total rows : {len(combined_predictions)}")
print(
    f"AI images  : "
    f"{(combined_predictions['Actual_Label'] == 1).sum()}"
)
print(
    f"Real images: "
    f"{(combined_predictions['Actual_Label'] == 0).sum()}"
)


# ============================================================
# 10. SAVE EVALUATION OUTPUTS (NO EXCEL FORMATTING)
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# One worksheet containing all image-level predictions.
output_path = OUTPUT_DIR / "AEROBLADE_All_7_Folds_Predictions.xlsx"
combined_predictions.to_excel(
    output_path, sheet_name="All_Folds_Predictions", index=False
)

# Separate CSV files make the per-fold and aggregate results easy
# to inspect, version-control, and reproduce without extra Excel sheets.
fold_results.to_csv(OUTPUT_DIR / "AEROBLADE_Per_Fold_Results.csv", index=False)
summary_df.to_csv(OUTPUT_DIR / "AEROBLADE_Mean_SD.csv", index=False)

print("\n" + "=" * 80)
print("AEROBLADE EVALUATION COMPLETED")
print("=" * 80)
print("Input Excel:", FILE_PATH)
print("Output directory:", OUTPUT_DIR)
print("Predictions:", output_path.name)
print("Per-fold metrics: AEROBLADE_Per_Fold_Results.csv")
print("Mean +/- SD: AEROBLADE_Mean_SD.csv")
print("Total images:", len(combined_predictions))
print("Total folds:", len(DATASET_PAIRS))
print("Threshold:", THRESHOLD)
