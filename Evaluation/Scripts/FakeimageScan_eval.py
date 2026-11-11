# table2 
from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(
    description="Evaluate FakeImageScan on all seven LOGRSO Excel training/testing pairs."
)
parser.add_argument(
    "--train-dir", type=Path, required=True,
    help="Directory containing the seven training Excel workbooks."
)
parser.add_argument(
    "--test-dir", type=Path, required=True,
    help="Directory containing the seven testing Excel workbooks."
)
parser.add_argument(
    "--output-dir", type=Path, required=True,
    help="Directory where per-fold and summary CSV results will be written."
)
args = parser.parse_args()

TRAIN_DIR = args.train_dir.expanduser().resolve()
TEST_DIR = args.test_dir.expanduser().resolve()
OUTPUT_DIR = args.output_dir.expanduser().resolve()

if not TRAIN_DIR.is_dir():
    parser.error(f"Training directory does not exist: {TRAIN_DIR}")
if not TEST_DIR.is_dir():
    parser.error(f"Testing directory does not exist: {TEST_DIR}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "SSIM",
    "Naturalness",
    "complexity",
    "confidence"
]

# Sample counts are automatically read from each dataset.

PAIRS = [
    ("StyleGAN2 + FFHQ", "StyleGAN2_FFHQ"),
    ("SDXL + MS-COCO", "SDXL_MS-COCO"),
    ("DALL-E + LAION", "DALL-E_LAION"),
    ("BigGAN + ImageNet", "BigGAN_ImageNet"),
    ("Stable Diffusion + RAISE", "Stable_Diffusion_RAISE"),
    ("DiT + ImageNet", "DiT_ImageNet"),
    ("DeepFloyd-IF + LSUN", "DeepFloyd-IF_LSUN")
]

PAIR_SOURCES = {
    "StyleGAN2_FFHQ": ("StyleGAN2", "FFHQ"),
    "SDXL_MS-COCO": ("SDXL", "MS-COCO"),
    "DALL-E_LAION": ("DALL-E", "LAION"),
    "BigGAN_ImageNet": ("BigGAN", "ImageNet"),
    "Stable_Diffusion_RAISE": (
        "Stable Diffusion", "RAISE"
    ),
    "DiT_ImageNet": ("DiT", "ImageNet"),
    "DeepFloyd-IF_LSUN": (
        "DeepFloyd-IF", "LSUN"
    )
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_name(name):
    """Remove spaces, punctuation, and case differences."""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def find_matching_file(folder, pair_key):
    """Find the workbook corresponding to a held-out pair."""

    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    normalized_pair = normalize_name(pair_key)

    matches = []

    for file in folder.glob("*.xlsx"):

        if file.name.startswith("~$"):
            continue

        normalized_file = normalize_name(file.stem)

        if normalized_pair in normalized_file:
            matches.append(file)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one workbook for {pair_key} "
            f"in {folder}. Found {len(matches)}: "
            f"{[f.name for f in matches]}"
        )

    return matches[0]


def load_excel(path):
    """Load the worksheet containing the required columns."""

    sheets = pd.read_excel(
        path,
        sheet_name=None
    )

    valid_sheets = []

    required = FEATURES + ["class_label"]

    for sheet_name, df in sheets.items():

        df.columns = (
            df.columns.astype(str).str.strip()
        )

        if all(col in df.columns for col in required):
            valid_sheets.append(df)

    if len(valid_sheets) != 1:
        raise ValueError(
            f"Expected exactly one dataset sheet "
            f"in {path.name}, found {len(valid_sheets)}."
        )

    return valid_sheets[0].copy().reset_index(drop=True)


def encode_labels(df):
    """Encode AI-generated images as 1 and real images as 0."""

    labels = (
        df["class_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    mapped = labels.map({
        "ai": 1,
        "fake": 1,
        "generated": 1,
        "synthetic": 1,
        "ai-generated": 1,
        "real": 0,
        "authentic": 0
    })

    if mapped.isna().any():
        raise ValueError(
            "Unknown class labels: "
            f"{labels[mapped.isna()].unique()}"
        )

    return mapped.astype(int)


def get_source_groups(df):
    """Extract source-group metadata."""

    if "source_group" in df.columns:

        if df["source_group"].isna().any():
            raise ValueError(
                "Missing source_group values."
            )

        return (
            df["source_group"]
            .astype(str)
            .map(normalize_name)
        )

    if "image_name" not in df.columns:
        raise ValueError(
            "Missing source_group and image_name columns."
        )

    names = df["image_name"]

    if names.isna().any():
        raise ValueError(
            "Missing image_name values."
        )

    names = names.astype(str)

    if not names.str.contains(
        "__",
        regex=False
    ).all():
        raise ValueError(
            "Source groups cannot be verified. "
            "Add a source_group column."
        )

    return (
        names.str.split(
            "__",
            n=1
        ).str[0].map(normalize_name)
    )


# ============================================================
# 3. VERIFY HELD-OUT SOURCE ASSIGNMENTS
# ============================================================

def verify_split(train_df, test_df, pair_key):
  
    generator, real_source = PAIR_SOURCES[pair_key]

    train_groups = get_source_groups(train_df)
    test_groups = get_source_groups(test_df)

    y_train = encode_labels(train_df)
    y_test = encode_labels(test_df)

    generator_key = normalize_name(generator)
    source_key = normalize_name(real_source)

    # Check held-out source exclusion from training.

    forbidden_train = (
        (
            (y_train == 1)
            &
            (train_groups == generator_key)
        )
        |
        (
            (y_train == 0)
            &
            (train_groups == source_key)
        )
    )

    if forbidden_train.any():

        raise ValueError(
            f"HELD-OUT SOURCE LEAKAGE: "
            f"{int(forbidden_train.sum())} records "
            f"are present in training for {pair_key}."
        )

    # Verify testing source assignments.

    expected_test = np.where(
        y_test.to_numpy() == 1,
        generator_key,
        source_key
    )

    if not np.array_equal(
        test_groups.to_numpy(),
        expected_test
    ):

        raise ValueError(
            f"Testing file contains unexpected "
            f"generator/source labels for {pair_key}."
        )

    print("\nHeld-out source validation: PASSED")


# ============================================================
# 4. EVALUATE ONE LOGRSO FOLD
# ============================================================

def evaluate_fold(pair_name, pair_key):

    print("\n" + "=" * 80)
    print("HELD-OUT PAIR:", pair_name)
    print("=" * 80)

    # --------------------------------------------------------
    # Find matching training and testing workbooks
    # --------------------------------------------------------

    train_file = find_matching_file(
        TRAIN_DIR,
        pair_key
    )

    test_file = find_matching_file(
        TEST_DIR,
        pair_key
    )

    print("\nTRAINING FILE:")
    print(train_file.name)

    print("\nTESTING FILE:")
    print(test_file.name)

    # Each training workbook already contains the
    # training records for its corresponding fold.
    # Do not concatenate all training workbooks.

    train_df = load_excel(train_file)
    test_df = load_excel(test_file)

    # --------------------------------------------------------
    # Verify held-out source assignments
    # --------------------------------------------------------

    verify_split(
        train_df,
        test_df,
        pair_key
    )

    # --------------------------------------------------------
    # Prepare features and labels
    # --------------------------------------------------------

    X_train = train_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_test = test_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y_train = encode_labels(train_df)
    y_test = encode_labels(test_df)

    if y_train.nunique() != 2:
        raise ValueError(
            "Training requires both AI and Real samples."
        )

    if y_test.nunique() != 2:
        raise ValueError(
            "Testing requires both AI and Real samples."
        )

    # --------------------------------------------------------
    # Automatically count training and testing samples
    # --------------------------------------------------------

    train_ai = int((y_train == 1).sum())
    train_real = int((y_train == 0).sum())

    test_ai = int((y_test == 1).sum())
    test_real = int((y_test == 0).sum())

    train_total = len(train_df)
    test_total = len(test_df)

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"Training samples : {train_total}")
    print(f"Training AI      : {train_ai}")
    print(f"Training Real    : {train_real}")

    print(f"\nTesting samples  : {test_total}")
    print(f"Testing AI       : {test_ai}")
    print(f"Testing Real     : {test_real}")

    print(
        f"\nTesting Set (AI/Real): "
        f"{test_ai}/{test_real}"
    )

    # --------------------------------------------------------
    # Train RBF-SVM
    # --------------------------------------------------------

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="mean")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                random_state=42
            )
        )
    ])

    print("\nTraining RBF-SVM...")

    model.fit(
        X_train,
        y_train
    )

    print("SVM training completed.")

    # --------------------------------------------------------
    # Evaluate held-out testing dataset
    # --------------------------------------------------------

    y_pred = model.predict(X_test)

    y_score = model.decision_function(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = (
        accuracy_score(y_test, y_pred) * 100
    )

    tpr = (
        tp / (tp + fn) * 100
    )

    fpr = (
        fp / (fp + tn) * 100
    )

    auc = (
        roc_auc_score(y_test, y_score) * 100
    )

    # --------------------------------------------------------
    # Display per-fold results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"Accuracy : {accuracy:.2f}%")
    print(f"TPR      : {tpr:.2f}%")
    print(f"FPR      : {fpr:.2f}%")
    print(f"AUC      : {auc:.2f}%")

    print("\nCONFUSION MATRIX")
    print("-" * 50)

    print(f"TP : {int(tp)}")
    print(f"TN : {int(tn)}")
    print(f"FP : {int(fp)}")
    print(f"FN : {int(fn)}")

    cm = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp]
        ],
        index=[
            "Actual Real",
            "Actual AI"
        ],
        columns=[
            "Predicted Real",
            "Predicted AI"
        ]
    )

    print("\n" + cm.to_string())

    # --------------------------------------------------------
    # Prepare fold results
    # --------------------------------------------------------

    metrics = {
        "Held_Out_Pair": pair_name,
        "Train_N": train_total,
        "Train_AI": train_ai,
        "Train_Real": train_real,
        "Test_N": test_total,
        "Test_AI": test_ai,
        "Test_Real": test_real,
        "Testing_Set (AI/Real)": (
            f"{test_ai}/{test_real}"
        ),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy (%)": accuracy,
        "TPR (%)": tpr,
        "FPR (%)": fpr,
        "AUC (%)": auc
    }

    # --------------------------------------------------------
    # Save individual fold results
    # --------------------------------------------------------

    fold_output = (
        OUTPUT_DIR / normalize_name(pair_key)
    )

    fold_output.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame([metrics]).to_csv(
        fold_output / "metrics.csv",
        index=False
    )

    predictions = test_df.copy()

    predictions["Actual_Label"] = (
        y_test.to_numpy()
    )

    predictions["Predicted_Label"] = y_pred

    predictions["SVM_Score"] = y_score

    predictions.to_csv(
        fold_output / "predictions.csv",
        index=False
    )

    cm.to_csv(
        fold_output / "confusion_matrix.csv"
    )

    print("\nFold results saved to:")
    print(fold_output)

    return metrics


# ============================================================
# 5. EVALUATE ALL SEVEN LOGRSO FOLDS
# ============================================================

all_results = []

for pair_name, pair_key in PAIRS:

    result = evaluate_fold(
        pair_name,
        pair_key
    )

    all_results.append(result)


# ============================================================
# 6. FINAL SEVEN-FOLD LOGRSO RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "LOGRSO_All_7_Folds.csv",
    index=False
)

print("\n" + "=" * 150)
print("FINAL SEVEN-FOLD LOGRSO RESULTS")
print("=" * 150)

display_columns = [
    "Held_Out_Pair",
    "Test_AI",
    "Test_Real",
    "Test_N",
    "TP",
    "TN",
    "FP",
    "FN",
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]

display_df = results_df[display_columns].rename(
    columns={
        "Held_Out_Pair": "Held-Out Pair",
        "Test_AI": "AI Images",
        "Test_Real": "Real Images",
        "Test_N": "Total"
    }
)

print(
    display_df.to_string(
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
# 7. TOTAL EVALUATED SAMPLES
# ============================================================

total_ai = int(results_df["Test_AI"].sum())
total_real = int(results_df["Test_Real"].sum())
total_test = int(results_df["Test_N"].sum())

print("\n" + "=" * 60)
print("TOTAL EVALUATED SAMPLES")
print("=" * 60)

print(f"AI-generated images : {total_ai}")
print(f"Real images         : {total_real}")
print(f"Total images        : {total_test}")


# ============================================================
# 8. SEVEN-FOLD MEAN +/- STANDARD DEVIATION
# ============================================================

metric_columns = [
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]

means = results_df[metric_columns].mean()

stds = results_df[metric_columns].std(
    ddof=1
)

summary_rows = []

print("\n" + "=" * 80)
print("SEVEN-FOLD MEAN +/- STANDARD DEVIATION")
print("=" * 80)

for metric in metric_columns:

    mean_value = float(means[metric])
    sd_value = float(stds[metric])

    print(
        f"{metric:15s}: "
        f"{mean_value:.2f} +/- "
        f"{sd_value:.2f}%"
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

summary_df.to_csv(
    OUTPUT_DIR / "LOGRSO_Mean_SD.csv",
    index=False
)


# ============================================================
# 9. FINISHED
# ============================================================

print("\n" + "=" * 80)
print("LOGRSO EVALUATION COMPLETED")
print("=" * 80)

print("\nAll seven folds evaluated successfully.")

print("\nResults saved to:")
print(OUTPUT_DIR)

