# perturbation evaluation (six conditions)

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# 1. PATHS / EVALUATION CONFIGURATION
# ============================================================
FEATURES = ["SSIM", "Naturalness", "complexity", "confidence"]

# Same held-out pairs, source constraints, and expected test sizes as original code.
PAIRS = [
    ("StyleGAN2 + FFHQ", "StyleGAN2_FFHQ", "StyleGAN2", "FFHQ", 1000),
    ("SDXL + MS-COCO", "SDXL_MS-COCO", "SDXL", "MS-COCO", 1000),
    ("DALL-E + LAION", "DALL-E_LAION", "DALL-E", "LAION", 1000),
    ("BigGAN + ImageNet", "BigGAN_ImageNet", "BigGAN", "ImageNet", 500),
    ("Stable Diffusion + RAISE", "Stable_Diffusion_RAISE", "Stable Diffusion", "RAISE", 1000),
    ("DiT + ImageNet", "DiT_ImageNet", "DiT", "ImageNet", 500),
    ("DeepFloyd-IF + LSUN", "DeepFloyd-IF_LSUN", "DeepFloyd-IF", "LSUN", 1000),
]

# Folder names exactly as specified in your local Testing_Pairs directory.
CONDITIONS = [
    ("JPEG (Q=70)", "JPEG_Q70"),
    ("Resize (0.5x)", "RESIZE_0_5"),
    ("Gaussian Blur (sigma=1.5)", "BLUR_SIGMA1_5"),
    ("Gaussian Noise (sigma=10)", "NOISE_SIGMA10"),
    ("FGSM (epsilon=2/255)", "FGSM_EPS2"),
    ("FGSM (epsilon=4/255)", "FGSM_EPS4"),
]

METRIC_COLUMNS = ["Accuracy (%)", "TPR (%)", "FPR (%)", "AUC (%)"]


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_matching_file(folder: Path, pair_key: str) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    key = normalize_name(pair_key)
    matches = [
        f for f in folder.glob("*.xlsx")
        if not f.name.startswith("~$") and key in normalize_name(f.stem)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one workbook for {pair_key!r} in {folder}, "
            f"found {len(matches)}: {[f.name for f in matches]}"
        )
    return matches[0]


def load_excel(path: Path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None)
    valid = []
    for sheet_name, frame in sheets.items():
        frame.columns = frame.columns.astype(str).str.strip()
        if all(c in frame.columns for c in FEATURES + ["class_label", "image_name"]):
            valid.append((sheet_name, frame))
    if len(valid) != 1:
        raise ValueError(
            f"{path.name}: expected one sheet with image_name, class_label, "
            f"and {FEATURES}, found {len(valid)}"
        )
    return valid[0][1].copy().reset_index(drop=True)


def encode_labels(df: pd.DataFrame) -> pd.Series:
    raw = df["class_label"].astype(str).str.strip().str.lower()
    labels = raw.map({
        "ai": 1, "fake": 1, "generated": 1, "synthetic": 1,
        "real": 0, "authentic": 0,
    })
    if labels.isna().any():
        raise ValueError(f"Unknown class_label values: {raw[labels.isna()].unique()}")
    return labels.astype(int)


def get_source_groups(df: pd.DataFrame) -> pd.Series:
    if "source_group" in df.columns:
        return df["source_group"].astype(str).map(normalize_name)
    names = df["image_name"].astype(str)
    if not names.str.contains("__", regex=False).all():
        raise ValueError("Unrecognized image_name; add a source_group column")
    return names.str.split("__", n=1).str[0].map(normalize_name)


def verify_split(train_df, test_df, generator, real_source, expected_n):
    """Same held-out-generator/real-source and image overlap safeguards."""
    train_names = train_df["image_name"].astype(str).str.strip()
    test_names = test_df["image_name"].astype(str).str.strip()
    train_dups = int(train_names.duplicated().sum())
    test_dups = int(test_names.duplicated().sum())
    if train_dups or test_dups:
        print(f"  Warning: repeated image_name rows train={train_dups}, test={test_dups}")

    overlap = set(train_names) & set(test_names)
    if overlap:
        raise ValueError(f"DATA LEAKAGE: {len(overlap)} overlapping image IDs")
    if len(test_df) != expected_n:
        raise ValueError(f"Expected {expected_n} testing rows, got {len(test_df)}")

    train_groups, test_groups = get_source_groups(train_df), get_source_groups(test_df)
    train_y, test_y = encode_labels(train_df), encode_labels(test_df)
    g_key, r_key = normalize_name(generator), normalize_name(real_source)
    forbidden_train = (
        ((train_y == 1) & (train_groups == g_key))
        | ((train_y == 0) & (train_groups == r_key))
    )
    if forbidden_train.any():
        raise ValueError(f"HELD-OUT SOURCE LEAKAGE: {int(forbidden_train.sum())} training rows")
    expected_sources = np.where(test_y.to_numpy() == 1, g_key, r_key)
    if not np.array_equal(test_groups.to_numpy(), expected_sources):
        raise ValueError("Testing set contains unexpected source_group values")
    if train_y.nunique() != 2 or test_y.nunique() != 2:
        raise ValueError("Both classes are required in training and testing")
    return train_y, test_y


def make_model():
    """Exactly the original SVM evaluation pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
    ])


def numeric_features(df):
    return df[FEATURES].apply(pd.to_numeric, errors="coerce")


def evaluate_one(condition_name, pair, train_df, model, test_file):
    pair_name, pair_key, generator, real_source, expected_n = pair
    test_df = load_excel(test_file)
    y_train, y_test = verify_split(train_df, test_df, generator, real_source, expected_n)
    # Fit only on this fold's corresponding training workbook; never merge folds.
    # A new model is constructed and fitted per condition/fold, as in original script.
    X_train = numeric_features(train_df)
    X_test = numeric_features(test_df)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel())
    metrics = {
        "Condition": condition_name,
        "Held_Out_Pair": pair_name,
        "Train_N": len(train_df), "Test_N": len(test_df),
        "Accuracy (%)": 100.0 * accuracy_score(y_test, y_pred),
        "TPR (%)": 100.0 * tp / (tp + fn),
        "FPR (%)": 100.0 * fp / (fp + tn),
        "AUC (%)": 100.0 * roc_auc_score(y_test, y_score),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }
    print(
        f"  {pair_name:29s} n={len(train_df):4d}/{len(test_df):4d} "
        f"Acc={metrics['Accuracy (%)']:6.2f}  TPR={metrics['TPR (%)']:6.2f}  "
        f"FPR={metrics['FPR (%)']:6.2f}  AUC={metrics['AUC (%)']:6.2f}"
    )
    return metrics


def mean_sd_summary(results, condition_order):
    df = pd.DataFrame(results)
    rows = []
    for cond in condition_order:
        sub = df.loc[df["Condition"] == cond]
        if len(sub) != 7:
            raise ValueError(f"Expected exactly seven folds for {cond}, found {len(sub)}")
        row = {"Perturbation": cond, "Fold_Count": len(sub)}
        for metric in METRIC_COLUMNS:
            row[f"{metric} Mean"] = float(sub[metric].mean())
            row[f"{metric} SD"] = float(sub[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def print_actual_summary(summary):
    print("\n" + "=" * 130)
    print("SEVEN-FOLD MEAN ± SD")
    print("=" * 130)
    header = f"{'Perturbation':31s} {'Accuracy (%)':>21s} {'TPR (%)':>21s} {'FPR (%)':>21s} {'AUC (%)':>21s}"
    print(header)
    for _, row in summary.iterrows():
        values = [
            f"{row[f'{metric} Mean']:.2f} ± {row[f'{metric} SD']:.2f}"
            for metric in METRIC_COLUMNS
        ]
        print(f"{row['Perturbation'][:31]:31s} " + " ".join(f"{s:>21s}" for s in values))



def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FakeImageScan under six perturbation conditions across seven LOGRSO folds."
    )
    parser.add_argument("--train-dir", type=Path, required=True,
                        help="Folder containing seven pristine LOGRSO training Excel workbooks")
    parser.add_argument("--test-dir", type=Path, required=True,
                        help="Parent folder containing the six perturbation test folders")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Folder for CSV evaluation results")
    args = parser.parse_args()
    train_dir = args.train_dir.expanduser().resolve()
    test_root = args.test_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing training folder: {train_dir}")
    if not test_root.is_dir():
        raise FileNotFoundError(f"Missing testing folder: {test_root}")

    condition_folders = [(label, test_root / folder) for label, folder in CONDITIONS]
    for label, folder in condition_folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder for {label}: {folder}")

    # Each held-out fold uses ONLY its matching training workbook.
    training = {}
    for pair_name, pair_key, *_ in PAIRS:
        train_file = find_matching_file(train_dir, pair_key)
        training[pair_key] = load_excel(train_file)
        print(f"Training {pair_name}: {train_file.name} ({len(training[pair_key])} rows)")

    results = []
    for condition_name, test_folder in condition_folders:
        print("\n" + "=" * 90)
        print(f"CONDITION: {condition_name} | {test_folder.name}")
        print("=" * 90)
        for pair in PAIRS:
            pair_name, pair_key, *_ = pair
            test_file = find_matching_file(test_folder, pair_key)
            result = evaluate_one(
                condition_name, pair, training[pair_key], make_model(), test_file
            )
            results.append(result)

    summary = mean_sd_summary(results, [label for label, _ in condition_folders])
    print_actual_summary(summary)

    # Export only numerical results (no Excel formatting or additional worksheets).
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "Perturbation_Per_Fold_Results.csv", index=False)
    summary.to_csv(output_dir / "Perturbation_Mean_SD.csv", index=False)
    print(f"\nSUCCESS: {len(results)} evaluations completed.")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
