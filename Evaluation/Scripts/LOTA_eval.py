"""Reproduce LOTA seven-fold LOGRSO metrics from released image-level scores.

Example:
    python LOTA_eval.py --input-file Baselines/LOTA.xlsx --output-dir Results/LOTA
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

FOLDS = {
    1: ("StyleGAN2", "FFHQ", 500),
    2: ("SDXL", "MS-COCO", 500),
    3: ("DALL-E", "LAION", 500),
    4: ("BigGAN", "ImageNet", 250),
    5: ("Stable Diffusion", "RAISE", 500),
    6: ("DiT", "ImageNet", 250),
    7: ("DeepFloyd-IF", "LSUN", 500),
}


SHEET = 'Image Scores'
SCORE_COLUMN = 'predict_prob_fake'
LABEL_COLUMN = 'True_Label_01'
THRESHOLD = 0.50


def parse_args():
    parser = argparse.ArgumentParser(description="LOTA seven-fold LOGRSO evaluation")
    parser.add_argument("--input-file", type=Path, required=True, help="Baseline score Excel file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for evaluation outputs")
    return parser.parse_args()


def evaluate(group):
    y = group["Actual_Label"].to_numpy()
    pred = group["Predicted_Label"].to_numpy()
    score = group["Detection_Score"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Total": len(group), "Real": int((y == 0).sum()), "AI": int((y == 1).sum()),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Accuracy": (tp + tn) / len(group) * 100,
        "TPR": tp / (tp + fn) * 100,
        "FPR": fp / (fp + tn) * 100,
        "AUC": roc_auc_score(y, score) * 100,
    }


def main():
    args = parse_args()
    input_file = args.input_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_file.is_file():
        raise FileNotFoundError(f"Input workbook not found: {input_file}")
    df = pd.read_excel(input_file, sheet_name=SHEET)
    df.columns = df.columns.astype(str).str.strip()
    image_col = "Image_ID"
    required = ["Fold", LABEL_COLUMN, SCORE_COLUMN, image_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {input_file}: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Missing values in required dataset columns")
    df["Fold"] = pd.to_numeric(df["Fold"], errors="raise")
    df[LABEL_COLUMN] = pd.to_numeric(df[LABEL_COLUMN], errors="raise")
    df[SCORE_COLUMN] = pd.to_numeric(df[SCORE_COLUMN], errors="raise")
    if not df["Fold"].isin(FOLDS).all() or not (df["Fold"] % 1 == 0).all():
        raise ValueError("Fold values must be integers 1 to 7")
    if not df[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("Ground truth labels must be 0 (Real) or 1 (AI)")
    if not np.isfinite(df[SCORE_COLUMN]).all():
        raise ValueError("Prediction scores must be finite")
    if not df[SCORE_COLUMN].between(0, 1).all():
        raise ValueError("LOTA probabilities must be between 0 and 1")
    if "Decision_Threshold" in df.columns and not pd.to_numeric(df["Decision_Threshold"], errors="raise").eq(THRESHOLD).all():
        raise ValueError("Workbook thresholds do not match 0.50")
    df["Fold"] = df["Fold"].astype(int)
    if len(df) != sum(2*n for _, _, n in FOLDS.values()):
        raise ValueError(f"Expected 6000 samples, found {len(df)}")
    if df.duplicated(subset=["Fold", image_col]).any():
        raise ValueError("Duplicate (Fold, Image_ID) pairs")
    df["Actual_Label"] = df[LABEL_COLUMN].astype(int)
    df["Detection_Score"] = df[SCORE_COLUMN]
    df["Predicted_Label"] = (df[SCORE_COLUMN] >= THRESHOLD).astype(int)
    rows = []
    for fold, (ai_source, real_source, expected_n) in FOLDS.items():
        group = df.loc[df["Fold"] == fold]
        ai_group = group.loc[group["Actual_Label"] == 1]
        real_group = group.loc[group["Actual_Label"] == 0]
        if len(ai_group) != expected_n or len(real_group) != expected_n:
            raise ValueError(f"Fold {fold} expected {expected_n} records per class, "
                             f"found {len(ai_group)} AI and {len(real_group)} Real")
        if "Source Dataset" in df.columns:
            ai_values = ai_group["Source Dataset"].astype(str).str.strip()
            real_values = real_group["Source Dataset"].astype(str).str.strip()
            if not ai_values.eq(ai_source).all() or not real_values.eq(real_source).all():
                raise ValueError(f"Fold {fold} source mismatch (expected {ai_source} + {real_source})")
        rows.append({"Fold": fold, "Dataset Pair": f"{ai_source} + {real_source}", **evaluate(group)})
    folds = pd.DataFrame(rows)
    cols = ["Accuracy", "TPR", "FPR", "AUC"]
    means, stds = folds[cols].mean(), folds[cols].std(ddof=1)
    summary = pd.DataFrame({"Metric": cols, "Mean": means.values, "SD": stds.values,
                            "Mean +/- SD": [f"{means[m]:.2f} +/- {stds[m]:.2f}" for m in cols]})
    predictions = pd.DataFrame({
        "No.": np.arange(1, len(df) + 1),
        "image_name": df[image_col].to_numpy(),
        "Score": df[SCORE_COLUMN].to_numpy(),
        "class_label": np.where(df["Actual_Label"] == 1, "AI", "Real"),
        "Actual_Label": df["Actual_Label"].to_numpy(),
        "Predicted_Label": df["Predicted_Label"].to_numpy(),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_excel(output_dir / "LOTA_All_7_Folds_Predictions.xlsx",
                         sheet_name="All_Folds_Predictions", index=False)
    folds.to_csv(output_dir / "LOTA_Per_Fold_Results.csv", index=False)
    summary.to_csv(output_dir / "LOTA_Mean_SD.csv", index=False)
    print("\nLOTA - PER-FOLD RESULTS")
    print(folds.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("\nLOTA - SEVEN-FOLD MEAN +/- SAMPLE SD")
    print(summary.to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
