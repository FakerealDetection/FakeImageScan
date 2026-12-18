import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# 1. SETTINGS (SINGLE HELD-OUT PAIR)
# ============================================================

PAIR_NAME = "FLUX.1 + Flickr"

HELD_OUT_GENERATOR = "FLUX1"
HELD_OUT_REAL_SOURCE = "Flickr"

EXPECTED_TRAIN_N = 6000
EXPECTED_TEST_N = 2000

FEATURES = ["SSIM", "Naturalness", "complexity", "confidence"]


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="FakeImageScan Zero-Shot Evaluation"
    )

    parser.add_argument(
        "--train-file",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--test-file",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True
    )

    return parser.parse_args()


# ============================================================
# 3. HELPER FUNCTIONS / DATA INTEGRITY CHECKS
# ============================================================

def normalize_name(name):
    """Ignore spaces, punctuation, and case."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_excel(path):

    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")

    sheets = pd.read_excel(path, sheet_name=None)
    valid_sheets = []

    for sheet_name, df in sheets.items():

        df.columns = df.columns.astype(str).str.strip()

        required = FEATURES + ["class_label"]

        if all(col in df.columns for col in required):
            valid_sheets.append(df)

    if len(valid_sheets) != 1:
        raise ValueError(
            f"Expected exactly one dataset sheet in {path.name}, "
            f"found {len(valid_sheets)}."
        )

    return valid_sheets[0].copy().reset_index(drop=True)


def encode_labels(df):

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
        "real": 0,
        "authentic": 0,
    })

    if mapped.isna().any():
        raise ValueError(
            f"Unknown class labels: {labels[mapped.isna()].unique()}"
        )

    return mapped.astype(int)


def get_source_groups(df):

    if "source_group" in df.columns:

        return (
            df["source_group"]
            .astype(str)
            .map(normalize_name)
        )

    if "image_name" not in df.columns:
        raise ValueError("Missing image_name.")

    names = df["image_name"].astype(str)

    if not names.str.contains("__", regex=False).all():

        raise ValueError(
            "Source groups cannot be verified. Add a source_group column, "
            "or use image_name values formatted as Source__Number."
        )

    return (
        names.str.split("__", n=1)
        .str[0]
        .map(normalize_name)
    )


def verify_split(train_df, test_df):

    if "image_name" not in train_df.columns:
        raise ValueError("Training image_name column is missing.")

    if "image_name" not in test_df.columns:
        raise ValueError("Testing image_name column is missing.")

    train_names = (
        train_df["image_name"].astype(str).str.strip()
    )

    test_names = (
        test_df["image_name"].astype(str).str.strip()
    )

    n_train_dups = int(train_names.duplicated().sum())
    n_test_dups = int(test_names.duplicated().sum())

    if n_train_dups:
        print(
            f"Info: {n_train_dups} duplicate image names in training."
        )

    if n_test_dups:
        print(
            f"Info: {n_test_dups} duplicate image names in testing."
        )

    # overlap = set(train_names) & set(test_names)
    # print("Train/test image-name overlap:", len(overlap))
    # if overlap:
    #     raise ValueError(
    #         f"DATA LEAKAGE: {len(overlap)} exact image names occur "
    #         "in both training and testing."
    #     )

    train_groups = get_source_groups(train_df)
    test_groups = get_source_groups(test_df)

    y_train = encode_labels(train_df)
    y_test = encode_labels(test_df)

    generator_key = normalize_name(HELD_OUT_GENERATOR)
    real_key = normalize_name(HELD_OUT_REAL_SOURCE)

    forbidden_train = (
        ((y_train == 1) & (train_groups == generator_key))
        | ((y_train == 0) & (train_groups == real_key))
    )

    if forbidden_train.any():

        raise ValueError(
            f"HELD-OUT SOURCE LEAKAGE: {int(forbidden_train.sum())} "
            "FLUX.1 AI / Flickr Real records are in training."
        )

    expected_test_groups = np.where(
        y_test.to_numpy() == 1,
        generator_key,
        real_key
    )

    if not np.array_equal(
        test_groups.to_numpy(),
        expected_test_groups
    ):

        bad = test_df.loc[
            test_groups.to_numpy() != expected_test_groups,
            ["image_name", "class_label"]
        ].head(5)

        raise ValueError(
            "Testing records do not have the expected FLUX.1 AI "
            f"and Flickr Real source labels. Examples:\n"
            f"{bad.to_string(index=False)}"
        )


# ============================================================
# 4. TRAIN AND EVALUATE FLUX.1 + FLICKR
# ============================================================

def main():

    args = parse_arguments()

    TRAIN_FILE = args.train_file
    TEST_FILE = args.test_file
    OUTPUT_DIR = args.output_dir

    print("=" * 70)
    print("HELD-OUT PAIR:", PAIR_NAME)
    print("=" * 70)

    print("Training file:", TRAIN_FILE)
    print("Testing file :", TEST_FILE)
    print("Output dir   :", OUTPUT_DIR)

    train_df = load_excel(TRAIN_FILE)
    test_df = load_excel(TEST_FILE)

    verify_split(train_df, test_df)

    if len(train_df) != EXPECTED_TRAIN_N:

        raise ValueError(
            f"Expected {EXPECTED_TRAIN_N} training samples; "
            f"found {len(train_df)}."
        )

    if len(test_df) != EXPECTED_TEST_N:

        raise ValueError(
            f"Expected {EXPECTED_TEST_N} testing samples; "
            f"found {len(test_df)}."
        )

    X_train = train_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_test = test_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y_train = encode_labels(train_df)
    y_test = encode_labels(test_df)

    if y_train.nunique() != 2 or y_test.nunique() != 2:

        raise ValueError(
            "Both training and testing must contain AI and Real classes."
        )

    print("\nDATASET SUMMARY")

    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))

    print(
        "Training classes:",
        y_train.value_counts().to_dict()
    )

    print(
        "Testing classes:",
        y_test.value_counts().to_dict()
    )

    # Same pipeline / hyperparameters as original script.

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            random_state=42
        )),
    ])

    model.fit(X_train, y_train)

    print("\nSVM training completed.")

    y_pred = model.predict(X_test)
    y_score = model.decision_function(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, y_pred) * 100
    tpr = tp / (tp + fn) * 100
    fpr = fp / (fp + tn) * 100
    auc = roc_auc_score(y_test, y_score) * 100

    print("\nRESULTS")
    print("-" * 50)

    print(f"Accuracy : {accuracy:.2f}%")
    print(f"TPR      : {tpr:.2f}%")
    print(f"FPR      : {fpr:.2f}%")
    print(f"AUC      : {auc:.2f}%")

    print("\nCONFUSION MATRIX")

    print(f"TP: {int(tp)}")
    print(f"TN: {int(tn)}")
    print(f"FP: {int(fp)}")
    print(f"FN: {int(fn)}")

    cm = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Real", "Actual AI"],
        columns=["Predicted Real", "Predicted AI"],
    )

    print(cm.to_string())

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = {
        "Held_Out_Pair": PAIR_NAME,
        "Train_N": len(X_train),
        "Test_N": len(X_test),
        "Accuracy (%)": accuracy,
        "TPR (%)": tpr,
        "FPR (%)": fpr,
        "AUC (%)": auc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    predictions = test_df.copy()

    predictions["Actual_Label"] = y_test.to_numpy()
    predictions["Predicted_Label"] = y_pred
    predictions["SVM_Score"] = y_score

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    cm.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    print("\nEVALUATION COMPLETED")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
