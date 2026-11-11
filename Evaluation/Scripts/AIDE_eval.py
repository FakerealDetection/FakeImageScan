# AIDE

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate AIDE scores on the seven LOGRSO folds."
    )
    parser.add_argument(
        "--input-file", type=Path, required=True,
        help="Path to the AIDE Excel workbook (single Image Scores worksheet)."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory in which to save evaluation results."
    )
    args = parser.parse_args()
    if not args.input_file.is_file():
        parser.error(f"Input workbook does not exist: {args.input_file}")
    return args


ARGS = parse_args()
FILE_PATH = ARGS.input_file
OUTPUT_DIR = ARGS.output_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHEET_NAME = "Image Scores"
THRESHOLD = 0.50

# Fold: (AI source, real source, images per class)
FOLD_CONFIG = {
    1: ("StyleGAN2", "FFHQ", 500),
    2: ("SDXL", "MS-COCO", 500),
    3: ("DALL-E", "LAION", 500),
    4: ("BigGAN", "ImageNet", 250),
    5: ("Stable Diffusion", "RAISE", 500),
    6: ("DiT", "ImageNet", 250),
    7: ("DeepFloyd-IF", "LSUN", 500),
}


# ============================================================
# 2. LOAD DATA
# ============================================================

if not FILE_PATH.exists():
    raise FileNotFoundError(
        f"File not found: {FILE_PATH}"
    )

df = pd.read_excel(
    FILE_PATH,
    sheet_name=SHEET_NAME
)

df.columns = df.columns.astype(str).str.strip()

required = [
    "Image_ID",
    "Source Dataset",
    "True_Label_01",
    "AI_Score",
    "Fold",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if df[required].isna().any().any():
    raise ValueError(
        "Missing values in required columns."
    )

df["Source Dataset"] = (
    df["Source Dataset"].astype(str).str.strip()
)

df["Fold"] = pd.to_numeric(
    df["Fold"],
    errors="raise"
)

if not df["Fold"].isin(FOLD_CONFIG.keys()).all():
    raise ValueError(
        "Invalid fold identifiers found."
    )

df["Fold"] = df["Fold"].astype(int)

df["y_true"] = pd.to_numeric(
    df["True_Label_01"],
    errors="raise"
).astype(int)

df["score"] = pd.to_numeric(
    df["AI_Score"],
    errors="raise"
)

if not df["y_true"].isin([0, 1]).all():
    raise ValueError(
        "True labels must be 0 or 1."
    )

if not np.isfinite(df["score"]).all():
    raise ValueError(
        "AI_Score contains non-finite values."
    )

if not df["score"].between(0, 1).all():
    raise ValueError(
        "AI_Score must be between 0 and 1."
    )

# 1 = AI-generated, 0 = Real
df["y_pred"] = (
    df["score"] >= THRESHOLD
).astype(int)

df["class_label"] = np.where(
    df["y_true"] == 1,
    "AI",
    "Real"
)

print("=" * 85)
print("AIDE - SEVEN-FOLD EVALUATION")
print("=" * 85)

print(f"Input file        : {FILE_PATH}")
print(f"Total images      : {len(df)}")
print(f"Decision threshold: {THRESHOLD}")


# ============================================================
# 3. METRIC FUNCTION
# ============================================================

def evaluate(data):

    y_true = data["y_true"].to_numpy()
    y_pred = data["y_pred"].to_numpy()
    scores = data["score"].to_numpy()

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError(
            "Both real and AI images are required."
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    total = tp + tn + fp + fn

    accuracy = 100 * (tp + tn) / total
    tpr = 100 * tp / (tp + fn)
    fpr = 100 * fp / (fp + tn)
    auc = 100 * roc_auc_score(y_true, scores)

    return {
        "Total": int(total),
        "Real": int(tn + fp),
        "AI": int(tp + fn),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": float(accuracy),
        "TPR": float(tpr),
        "FPR": float(fpr),
        "AUC": float(auc),
    }


# ============================================================
# 4. DATA INTEGRITY CHECKS
# ============================================================

expected_total = sum(
    2 * config[2]
    for config in FOLD_CONFIG.values()
)

if len(df) != expected_total:
    raise ValueError(
        f"Expected {expected_total} images, "
        f"found {len(df)}."
    )

duplicate_count = df.duplicated(
    subset=["Fold", "Image_ID"]
).sum()

if duplicate_count:
    raise ValueError(
        f"Found {duplicate_count} duplicate "
        f"(Fold, Image_ID) combinations."
    )


# ============================================================
# 5. EVALUATE EACH FOLD
# ============================================================

results = []

for fold, (
    ai_source,
    real_source,
    expected_n
) in FOLD_CONFIG.items():

    # Select images strictly by Fold.
    # This keeps BigGAN and DiT ImageNet samples separate.

    fold_data = df[
        df["Fold"] == fold
    ].copy()

    ai_data = fold_data[
        fold_data["y_true"] == 1
    ]

    real_data = fold_data[
        fold_data["y_true"] == 0
    ]

    if len(ai_data) != expected_n:
        raise ValueError(
            f"Fold {fold}: expected {expected_n} AI images, "
            f"found {len(ai_data)}."
        )

    if len(real_data) != expected_n:
        raise ValueError(
            f"Fold {fold}: expected {expected_n} real images, "
            f"found {len(real_data)}."
        )

    if not (
        ai_data["Source Dataset"] == ai_source
    ).all():
        raise ValueError(
            f"Fold {fold}: AI source does not match "
            f"{ai_source}."
        )

    if not (
        real_data["Source Dataset"] == real_source
    ).all():
        raise ValueError(
            f"Fold {fold}: real source does not match "
            f"{real_source}."
        )

    metrics = evaluate(fold_data)

    results.append({
        "Fold": fold,
        "Dataset Pair": f"{ai_source} + {real_source}",
        "Testing Set (AI/Real)": (
            f"{len(ai_data)}/{len(real_data)}"
        ),
        **metrics,
    })

fold_results = pd.DataFrame(results)

if fold_results["Total"].sum() != len(df):
    raise ValueError(
        "Fold totals do not match the dataset."
    )


# ============================================================
# 6. VERIFY STORED PREDICTIONS (IF AVAILABLE)
# ============================================================

if "AIDE_Predicted" in df.columns:

    stored = (
        df["AIDE_Predicted"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "ai": 1,
            "ai-generated": 1,
            "real": 0,
        })
    )

    if stored.isna().any():
        raise ValueError(
            "Invalid stored prediction labels."
        )

    mismatches = (
        stored != df["y_pred"]
    ).sum()

    print(
        f"Stored prediction mismatches: {mismatches}"
    )


if "AIDE_Correct" in df.columns:

    stored_correct = pd.to_numeric(
        df["AIDE_Correct"],
        errors="raise"
    )

    calculated_correct = (
        df["y_true"] == df["y_pred"]
    ).astype(int)

    mismatches = (
        stored_correct != calculated_correct
    ).sum()

    print(
        f"Stored correctness mismatches: {mismatches}"
    )


# ============================================================
# 7. PRINT PER-FOLD RESULTS
# ============================================================

print("\n" + "=" * 130)
print("AIDE - PER-FOLD RESULTS")
print(f"Decision Threshold: {THRESHOLD}")
print("=" * 130)

display_columns = [
    "Fold",
    "Dataset Pair",
    "Testing Set (AI/Real)",
    "Total",
    "TP",
    "TN",
    "FP",
    "FN",
    "Accuracy",
    "TPR",
    "FPR",
    "AUC",
]

print(
    fold_results[display_columns].to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2f}".format,
            "TPR": "{:.2f}".format,
            "FPR": "{:.2f}".format,
            "AUC": "{:.2f}".format,
        },
    )
)


# ============================================================
# 8. SEVEN-FOLD MEAN +/- SAMPLE STANDARD DEVIATION
# ============================================================

metric_names = [
    "Accuracy",
    "TPR",
    "FPR",
    "AUC"
]

means = fold_results[metric_names].mean()
stds = fold_results[metric_names].std(ddof=1)

print("\n" + "=" * 80)
print("AIDE - SEVEN-FOLD MEAN +/- STANDARD DEVIATION")
print("=" * 80)

for metric in metric_names:

    print(
        f"{metric:10s}: "
        f"{means[metric]:.2f} +/- "
        f"{stds[metric]:.2f}%"
    )


# ============================================================
# 9. COMBINE ALL IMAGE PREDICTIONS
# ============================================================

# Preserve the original input workbook row order.
# Every image appears once in the combined output.

combined_predictions = pd.DataFrame({
    "No.": np.arange(1, len(df) + 1),
    "image_name": df["Image_ID"].to_numpy(),
    "Score": df["score"].to_numpy(),
    "class_label": df["class_label"].to_numpy(),
    "Actual_Label": df["y_true"].to_numpy(),
    "Predicted_Label": df["y_pred"].to_numpy()
})

# Validate combined predictions.

if len(combined_predictions) != fold_results["Total"].sum():
    raise ValueError(
        "Combined prediction count does not match "
        "the seven-fold evaluation count."
    )

if int(
    (combined_predictions["Actual_Label"] == 1).sum()
) != int(fold_results["AI"].sum()):
    raise ValueError(
        "Combined AI image count does not match "
        "the seven-fold results."
    )

if int(
    (combined_predictions["Actual_Label"] == 0).sum()
) != int(fold_results["Real"].sum()):
    raise ValueError(
        "Combined real image count does not match "
        "the seven-fold results."
    )

print("\n" + "=" * 80)
print("AIDE - COMBINED IMAGE PREDICTIONS")
print("=" * 80)

print(f"Total images : {len(combined_predictions)}")
print(
    f"AI images    : "
    f"{(combined_predictions['Actual_Label'] == 1).sum()}"
)
print(
    f"Real images  : "
    f"{(combined_predictions['Actual_Label'] == 0).sum()}"
)


# ============================================================
# 10. EXPORT RESULTS TO EXCEL
# ============================================================

summary = pd.DataFrame({
    "Metric": metric_names,
    "Mean": [means[m] for m in metric_names],
    "SD": [stds[m] for m in metric_names],
    "Mean +/- SD": [
        f"{means[m]:.2f} +/- {stds[m]:.2f}"
        for m in metric_names
    ],
})

output_path = (
    OUTPUT_DIR / "AIDE_All_7_Folds_Predictions.xlsx"
)

# One worksheet only; no presentation-only Excel formatting.
combined_predictions.to_excel(
    output_path,
    sheet_name="All_Folds_Predictions",
    index=False,
    engine="openpyxl",
)

# Machine-readable fold and aggregate results.
fold_results.to_csv(
    OUTPUT_DIR / "AIDE_Per_Fold_Results.csv",
    index=False,
)
summary.to_csv(
    OUTPUT_DIR / "AIDE_Mean_SD.csv",
    index=False,
)


# ============================================================
# 11. FINISHED
# ============================================================

print("\n" + "=" * 80)
print("AIDE EVALUATION COMPLETED")
print("=" * 80)

print("\nCombined Excel file saved to:")
print(output_path)

print("\nTotal images:", len(combined_predictions))
print("Total folds :", len(FOLD_CONFIG))
print("Threshold   :", THRESHOLD)
