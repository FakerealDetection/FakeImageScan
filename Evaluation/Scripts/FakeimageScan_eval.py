
#!/usr/bin/env python3

"""
FakeImageScan: Seven-Fold LOGRSO Evaluation

Usage:
python FakeImageScan_eval.py \
    --train-dir "FakeImageScan/Training_Pairs" \
    --test-dir "FakeImageScan/Testing_Pairs" \
    --output-dir "Results/FakeImageScan"
"""

import argparse
import re
from pathlib import Path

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

FEATURES = [
    "SSIM",
    "Naturalness",
    "complexity",
    "confidence"
]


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


METRICS = [
    "Accuracy (%)",
    "TPR (%)",
    "FPR (%)",
    "AUC (%)"
]


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "FakeImageScan seven-fold LOGRSO "
            "evaluation using RBF-SVM."
        )
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        required=True,
        help="Directory containing seven training workbooks."
    )

    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory containing seven testing workbooks."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for evaluation results."
    )

    return parser.parse_args()


# ============================================================
# 3. GENERAL HELPER FUNCTIONS
# ============================================================

def normalize_name(name):

    """Remove spaces, punctuation, and case differences."""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def find_matching_file(folder, pair_key):

    """Find exactly one workbook for a LOGRSO pair."""

    if not folder.is_dir():

        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    normalized_pair = normalize_name(pair_key)

    matches = [
        file
        for file in folder.glob("*.xlsx")
        if not file.name.startswith("~$")
        and normalized_pair in normalize_name(file.stem)
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Expected exactly one workbook for {pair_key} "
            f"in {folder}.\n"
            f"Found {len(matches)}: "
            f"{[f.name for f in matches]}"
        )

    return matches[0]


# ============================================================
# 4. LOAD EXCEL DATA
# ============================================================

def load_excel(path):

    """Load the worksheet containing all required features."""

    if not path.is_file():

        raise FileNotFoundError(
            f"Excel file not found: {path}"
        )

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

        if all(
            col in df.columns
            for col in required
        ):

            valid_sheets.append(df)

    if len(valid_sheets) != 1:

        raise ValueError(
            f"Expected exactly one dataset sheet "
            f"in {path.name}.\n"
            f"Found {len(valid_sheets)}."
        )

    return (
        valid_sheets[0]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# 5. ENCODE CLASS LABELS
# ============================================================

def encode_labels(df):

    """AI-generated = 1, Real = 0."""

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


# ============================================================
# 6. SOURCE-GROUP NORMALIZATION
# ============================================================

def normalize_source_value(value):

    """
    Extract source names from source_group or image_name.

    Supported examples:

    Test-StyleGAN2_0001.png  -> stylegan2
    Test-StyleGAN2__1       -> stylegan2
    Train-FFHQ_0001.png     -> ffhq
    StyleGAN2               -> stylegan2
    Stable_Diffusion_0001   -> stablediffusion
    """

    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    if not value:
        return np.nan

    # Handle both Windows and Linux paths.
    value = re.split(r"[\\/]", value)[-1]

    # Remove file extension.
    value = re.sub(
        r"\.[^.]+$",
        "",
        value
    )

    # Remove leading Train-/Test- markers.
    value = re.sub(
        r"^(?:train|test)[\s_-]+",
        "",
        value,
        flags=re.IGNORECASE
    )

    # Remove numeric image ID suffixes.
    # Examples: StyleGAN2_0001, StyleGAN2__1.
    value = re.sub(
        r"(?:__|[_\-\s]+)\d+$",
        "",
        value
    )

    normalized = normalize_name(value)

    return normalized if normalized else np.nan


def get_source_groups(df):

    """
    Extract source groups.

    source_group is preferred when available.
    Missing source_group values can fall back to image_name.
    """

    if "source_group" in df.columns:

        groups = (
            df["source_group"]
            .map(normalize_source_value)
        )

        if "image_name" in df.columns:

            fallback = (
                df["image_name"]
                .map(normalize_source_value)
            )

            groups = groups.fillna(fallback)

    elif "image_name" in df.columns:

        groups = (
            df["image_name"]
            .map(normalize_source_value)
        )

    else:

        raise ValueError(
            "Cannot verify source groups. "
            "The dataset must contain either "
            "'source_group' or 'image_name'."
        )

    if groups.isna().any():

        bad_rows = df.loc[
            groups.isna()
        ].head(10)

        raise ValueError(
            "Missing or unrecognized source metadata.\n"
            f"Examples:\n{bad_rows.to_string(index=False)}"
        )

    return groups.reset_index(drop=True)


# ============================================================
# 7. CANONICAL IMAGE IDENTIFIERS
# ============================================================

def canonical_image_id(value):

    """
    Normalize image IDs for train/test overlap checking.

    Train-StyleGAN2_0001.png
    Test-StyleGAN2_0001.png

    Both resolve to the same canonical identifier.
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    value = re.split(r"[\\/]", value)[-1]

    value = re.sub(
        r"\.[^.]+$",
        "",
        value
    )

    value = re.sub(
        r"^(?:train|test)[\s_-]+",
        "",
        value,
        flags=re.IGNORECASE
    )

    # Normalize numeric IDs so __1 and _0001
    # are treated as the same identifier.
    match = re.match(
        r"^(.*?)(?:__|[_-])(\d+)$",
        value
    )

    if match:

        prefix = normalize_name(match.group(1))
        image_number = str(int(match.group(2)))

        return f"{prefix}:{image_number}"

    return normalize_name(value)


# ============================================================
# 8. VERIFY HELD-OUT LOGRSO SOURCE ASSIGNMENTS
# ============================================================

def verify_split(train_df, test_df, pair_key):

    """
    Verify:

    1. Held-out generator is absent from AI training samples.
    2. Held-out real source is absent from real training samples.
    3. Testing sources match their class labels.
    4. Training and testing image IDs do not overlap.
    """

    generator, real_source = PAIR_SOURCES[pair_key]

    train_groups = get_source_groups(train_df)
    test_groups = get_source_groups(test_df)

    y_train = encode_labels(train_df)
    y_test = encode_labels(test_df)

    generator_key = normalize_name(generator)
    source_key = normalize_name(real_source)

    # --------------------------------------------------------
    # A. CHECK TRAINING SOURCE LEAKAGE
    # --------------------------------------------------------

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

        examples = train_df.loc[
            forbidden_train
        ].copy()

        examples["Parsed_Source"] = (
            train_groups[forbidden_train].values
        )

        raise ValueError(
            f"\nHELD-OUT SOURCE LEAKAGE: {pair_key}\n"
            f"Found {int(forbidden_train.sum())} "
            f"forbidden training records.\n"
            f"Examples:\n"
            f"{examples.head(15).to_string(index=False)}"
        )

    # --------------------------------------------------------
    # B. VERIFY TESTING SOURCE ASSIGNMENTS
    # --------------------------------------------------------

    expected_test = np.where(
        y_test.to_numpy() == 1,
        generator_key,
        source_key
    )

    mismatches = (
        test_groups.to_numpy() != expected_test
    )

    if mismatches.any():

        details = test_df.loc[mismatches].copy()

        details["Parsed_Source"] = (
            test_groups[mismatches].values
        )

        details["Expected_Source"] = (
            expected_test[mismatches]
        )

        print("\nACTUAL TEST SOURCE DISTRIBUTION:")

        distribution = pd.DataFrame({

            "Class": np.where(
                y_test.to_numpy() == 1,
                "AI",
                "Real"
            ),

            "Source": test_groups.to_numpy()

        })

        print(
            distribution.value_counts().to_string()
        )

        raise ValueError(
            f"\nUnexpected generator/source assignments "
            f"for {pair_key}.\n"
            f"Mismatched records: {int(mismatches.sum())}\n"
            f"Examples:\n"
            f"{details.head(15).to_string(index=False)}"
        )

    # --------------------------------------------------------
    # C. CHECK TRAIN/TEST IMAGE OVERLAP
    # --------------------------------------------------------

    if (
        "image_name" in train_df.columns
        and "image_name" in test_df.columns
    ):

        train_ids = set(
            train_df["image_name"]
            .map(canonical_image_id)
            .dropna()
        )

        test_ids = set(
            test_df["image_name"]
            .map(canonical_image_id)
            .dropna()
        )

        overlap = train_ids.intersection(test_ids)

        if overlap:

            raise ValueError(
                f"DATA LEAKAGE: {len(overlap)} "
                f"overlapping image IDs in {pair_key}.\n"
                f"Examples: {list(overlap)[:10]}"
            )

    print(
        "\nHeld-out source validation: PASSED"
    )

    print(
        "Train/test overlap validation: PASSED"
    )

    return y_train, y_test


# ============================================================
# 9. CREATE RBF-SVM MODEL
# ============================================================

def make_model():

    return Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="mean"
            )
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


# ============================================================
# 10. EVALUATE ONE LOGRSO FOLD
# ============================================================

def evaluate_fold(
    pair_name,
    pair_key,
    train_dir,
    test_dir,
    output_dir
):

    print("\n" + "=" * 90)
    print("HELD-OUT PAIR:", pair_name)
    print("=" * 90)

    # --------------------------------------------------------
    # Find corresponding workbooks
    # --------------------------------------------------------

    train_file = find_matching_file(
        train_dir,
        pair_key
    )

    test_file = find_matching_file(
        test_dir,
        pair_key
    )

    print("\nTRAINING FILE:")
    print(train_file.name)

    print("\nTESTING FILE:")
    print(test_file.name)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train_df = load_excel(train_file)
    test_df = load_excel(test_file)

    # --------------------------------------------------------
    # Verify source assignments and leakage
    # --------------------------------------------------------

    y_train, y_test = verify_split(
        train_df,
        test_df,
        pair_key
    )

    # --------------------------------------------------------
    # Prepare feature matrices
    # --------------------------------------------------------

    X_train = train_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = test_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    all_missing = [
        feature
        for feature in FEATURES
        if X_train[feature].isna().all()
    ]

    if all_missing:

        raise ValueError(
            f"Entirely missing training features "
            f"for {pair_key}: {all_missing}"
        )

    if y_train.nunique() != 2:

        raise ValueError(
            "Training requires both AI and Real samples."
        )

    if y_test.nunique() != 2:

        raise ValueError(
            "Testing requires both AI and Real samples."
        )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    train_ai = int((y_train == 1).sum())
    train_real = int((y_train == 0).sum())

    test_ai = int((y_test == 1).sum())
    test_real = int((y_test == 0).sum())

    train_total = len(train_df)
    test_total = len(test_df)

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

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

    model = make_model()

    print("\nTraining RBF-SVM...")

    model.fit(
        X_train,
        y_train
    )

    print("SVM training completed.")

    # --------------------------------------------------------
    # Independent testing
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
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)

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
    # Prepare metrics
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
        output_dir / normalize_name(pair_key)
    )

    fold_output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Metrics
    pd.DataFrame(
        [metrics]
    ).to_csv(
        fold_output / "metrics.csv",
        index=False
    )

    # Predictions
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

    # Confusion matrix
    cm.to_csv(
        fold_output / "confusion_matrix.csv"
    )

    print("\nFold results saved to:")
    print(fold_output)

    return metrics


# ============================================================
# 11. MAIN EVALUATION
# ============================================================

def main():

    args = parse_arguments()

    train_dir = args.train_dir
    test_dir = args.test_dir
    output_dir = args.output_dir

    # --------------------------------------------------------
    # Validate input directories
    # --------------------------------------------------------

    if not train_dir.is_dir():

        raise FileNotFoundError(
            f"Training directory not found: {train_dir}"
        )

    if not test_dir.is_dir():

        raise FileNotFoundError(
            f"Testing directory not found: {test_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)
    print("FAKEIMAGESCAN - LOGRSO EVALUATION")
    print("=" * 90)

    print("\nTraining directory:")
    print(train_dir)

    print("\nTesting directory:")
    print(test_dir)

    print("\nOutput directory:")
    print(output_dir)

    # --------------------------------------------------------
    # Evaluate seven LOGRSO folds
    # --------------------------------------------------------

    all_results = []

    for pair_name, pair_key in PAIRS:

        result = evaluate_fold(
            pair_name,
            pair_key,
            train_dir,
            test_dir,
            output_dir
        )

        all_results.append(result)

    # --------------------------------------------------------
    # Final seven-fold results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(
        output_dir / "LOGRSO_All_7_Folds.csv",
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

    display_df = results_df[
        display_columns
    ].rename(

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

    # --------------------------------------------------------
    # Total evaluated samples
    # --------------------------------------------------------

    total_ai = int(
        results_df["Test_AI"].sum()
    )

    total_real = int(
        results_df["Test_Real"].sum()
    )

    total_test = int(
        results_df["Test_N"].sum()
    )

    print("\n" + "=" * 70)
    print("TOTAL EVALUATED SAMPLES")
    print("=" * 70)

    print(f"AI-generated images : {total_ai}")
    print(f"Real images         : {total_real}")
    print(f"Total images        : {total_test}")

    # --------------------------------------------------------
    # Seven-fold mean and standard deviation
    # --------------------------------------------------------

    means = results_df[METRICS].mean()

    stds = results_df[METRICS].std(
        ddof=1
    )

    summary_rows = []

    print("\n" + "=" * 85)
    print("SEVEN-FOLD MEAN +/- STANDARD DEVIATION")
    print("=" * 85)

    for metric in METRICS:

        mean_value = float(
            means[metric]
        )

        sd_value = float(
            stds[metric]
        )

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
                f"{mean_value:.2f} +/- "
                f"{sd_value:.2f}"
            )

        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        output_dir / "LOGRSO_Mean_SD.csv",
        index=False
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("LOGRSO EVALUATION COMPLETED")
    print("=" * 90)

    print("\nAll seven folds evaluated successfully.")

    print("\nResults saved to:")
    print(output_dir)


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
