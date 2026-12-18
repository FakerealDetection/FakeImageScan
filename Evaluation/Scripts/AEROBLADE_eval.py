import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

THRESHOLD = 0.01466
EXPECTED_TOTAL = 6000
SHEET_NAME = "Sheet1"

FOLDS = {
    1: ("StyleGAN2", "FFHQ", 500),
    2: ("SDXL", "MS-COCO", 500),
    3: ("DALL-E", "LAION", 500),
    4: ("BigGAN", "ImageNet", 250),
    5: ("Stable_Diffusion", "RAISE", 500),
    6: ("DiT", "ImageNet", 250),
    7: ("DeepFloyd-IF", "LSUN", 500)
}


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(description="AEROBLADE Evaluation")
parser.add_argument("--input-file", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()

INPUT_FILE = args.input_file
OUTPUT_DIR = args.output_dir


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

if not INPUT_FILE.is_file():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)
df.columns = df.columns.astype(str).str.strip()

required = [
    "Image_ID",
    "Fold",
    "Dataset Pair",
    "Source Dataset",
    "True_Label",
    "AEROBLADE_Score"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing values in dataset.")

df["Fold"] = pd.to_numeric(df["Fold"], errors="raise")
df["AEROBLADE_Score"] = pd.to_numeric(
    df["AEROBLADE_Score"], errors="raise"
)

if not np.isfinite(df["Fold"]).all():
    raise ValueError("Invalid fold values.")

if not np.isfinite(df["AEROBLADE_Score"]).all():
    raise ValueError("Invalid AEROBLADE scores.")

if not (df["Fold"] % 1 == 0).all():
    raise ValueError("Fold numbers must be integers.")

df["Fold"] = df["Fold"].astype(int)

df["True_Label"] = (
    df["True_Label"].astype(str).str.strip().str.upper()
)

df["Source Dataset"] = (
    df["Source Dataset"].astype(str).str.strip()
)

if not df["True_Label"].isin(["AI", "REAL"]).all():
    raise ValueError("Labels must be AI or Real.")

if not df["Fold"].isin(FOLDS).all():
    raise ValueError("Invalid fold numbers.")

if len(df) != EXPECTED_TOTAL:
    raise ValueError(
        f"Expected {EXPECTED_TOTAL} samples; found {len(df)}."
    )

if df.duplicated(["Fold", "Image_ID"]).any():
    raise ValueError("Duplicate Fold and Image_ID combinations.")


# ============================================================
# VERIFY SOURCE ASSIGNMENTS
# ============================================================

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


for fold, (ai_source, real_source, expected_n) in FOLDS.items():

    group = df[df["Fold"] == fold]

    ai = group[group["True_Label"] == "AI"]
    real = group[group["True_Label"] == "REAL"]

    if len(ai) != expected_n or len(real) != expected_n:
        raise ValueError(f"Incorrect class counts in Fold {fold}.")

    if not ai["Source Dataset"].map(normalize_name).eq(
        normalize_name(ai_source)
    ).all():
        raise ValueError(f"Incorrect AI source in Fold {fold}.")

    if not real["Source Dataset"].map(normalize_name).eq(
        normalize_name(real_source)
    ).all():
        raise ValueError(f"Incorrect Real source in Fold {fold}.")

    print(f"Fold {fold}: {ai_source} + {real_source} - PASSED")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

df["Actual_Label"] = (
    df["True_Label"] == "AI"
).astype(int)

# Lower reconstruction error indicates AI-generated.
df["Predicted_Label"] = (
    df["AEROBLADE_Score"] < THRESHOLD
).astype(int)

# Higher detection score indicates AI for ROC-AUC.
df["Detection_Score"] = -df["AEROBLADE_Score"]

df["class_label"] = np.where(
    df["Actual_Label"] == 1, "AI", "Real"
)


# ============================================================
# SEVEN-FOLD EVALUATION
# ============================================================

results = []

for fold, (ai_source, real_source, expected_n) in FOLDS.items():

    group = df[df["Fold"] == fold]

    y_true = group["Actual_Label"]
    y_pred = group["Predicted_Label"]
    scores = group["Detection_Score"]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "Fold": fold,
        "Dataset Pair": f"{ai_source} + {real_source}",
        "Total": len(group),
        "AI": int((y_true == 1).sum()),
        "Real": int((y_true == 0).sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy (%)": (tp + tn) / len(group) * 100,
        "TPR (%)": tp / (tp + fn) * 100,
        "FPR (%)": fp / (fp + tn) * 100,
        "AUC (%)": roc_auc_score(y_true, scores) * 100
    })

fold_results = pd.DataFrame(results)


# ============================================================
# MEAN AND STANDARD DEVIATION
# ============================================================

metrics = [
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]

means = fold_results[metrics].mean()
stds = fold_results[metrics].std(ddof=1)

summary = pd.DataFrame({
    "Metric": metrics,
    "Mean": [means[m] for m in metrics],
    "SD": [stds[m] for m in metrics],
    "Mean +/- SD": [
        f"{means[m]:.2f} +/- {stds[m]:.2f}"
        for m in metrics
    ]
})


# ============================================================
# IMAGE-LEVEL PREDICTIONS
# ============================================================

predictions = pd.DataFrame({
    "Image_ID": df["Image_ID"],
    "Fold": df["Fold"],
    "Score": df["AEROBLADE_Score"],
    "class_label": df["class_label"],
    "Actual_Label": df["Actual_Label"],
    "Predicted_Label": df["Predicted_Label"]
})


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "AEROBLADE_Results.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    predictions.to_excel(
        writer,
        sheet_name="All_Folds_Predictions",
        index=False
    )

    fold_results.to_excel(
        writer,
        sheet_name="Per_Fold_Results",
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name="Mean_and_SD",
        index=False
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nAEROBLADE - SEVEN-FOLD RESULTS")

print(fold_results.to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

print("\nAEROBLADE - SEVEN-FOLD MEAN +/- SD")
print(summary.to_string(index=False))

print("\nAEROBLADE EVALUATION COMPLETED")
print(f"Total samples: {len(df)}")
print(f"Threshold: {THRESHOLD}")
print(f"Results saved to: {output_file}")
