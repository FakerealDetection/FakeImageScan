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
# 1. CONFIGURATION
# ============================================================

PAIR_NAME = "FLUX.1 + Flickr"

HELD_OUT_GENERATOR = "FLUX1"

HELD_OUT_REAL_SOURCE = "Flickr"

EXPECTED_TRAIN_N = 6000

EXPECTED_TEST_N = 2000

FEATURES = [
    "SSIM",
    "Naturalness",
    "complexity",
    "confidence"
]


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "FakeImageScan zero-shot evaluation "
            "for the FLUX.1 + Flickr held-out pair."
        )
    )

    parser.add_argument(
        "--train-file",
        type=Path,
        required=True,
        help="Path to the FLUX1-Flickr training Excel file."
    )

    parser.add_argument(
        "--test-file",
        type=Path,
        required=True,
        help="Path to the FLUX1-Flickr testing Excel file."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for saving evaluation results."
    )

    return parser.parse_args()


# ============================================================
# 3. NAME NORMALIZATION
# ============================================================

def normalize_name(name):

    """Ignore spaces, punctuation, and case differences."""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


KNOWN_SOURCES = {
    normalize_name(HELD_OUT_GENERATOR): HELD_OUT_GENERATOR,
    normalize_name(HELD_OUT_REAL_SOURCE): HELD_OUT_REAL_SOURCE
}


# ============================================================
# 4. LOAD EXCEL DATA
# ============================================================

def load_excel(path):

    """Load the worksheet containing all required columns."""

    if not path.is_file():

        raise FileNotFoundError(
            f"Excel file not found: {path}"
        )

    sheets = pd.read_excel(
        path,
        sheet_name=None
    )

    valid_sheets = []

    required = FEATURES + [
        "class_label",
        "image_name"
    ]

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

    """
    AI-generated = 1
    Real = 0
    """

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
        "ai generated": 1,
        "1": 1,

        "real": 0,
        "authentic": 0,
        "0": 0

    })

    if mapped.isna().any():

        raise ValueError(
            "Unknown class labels: "
            f"{labels[mapped.isna()].unique()}"
        )

    return mapped.astype(int)


# ============================================================
# 6. SOURCE-NAME PARSING
# ============================================================

def canonical_source(raw):

    if pd.isna(raw):
        return None

    name = re.split(
        r"[/\\]",
        str(raw).strip()
    )[-1]

    if not name or name.lower() in {
        "nan",
        "none",
        "null"
    }:

        return None

    # Remove file extensions.
    name = re.sub(
        r"\.(?:png|jpe?g|webp|bmp|tiff?|gif)$",
        "",
        name,
        flags=re.IGNORECASE
    )

    # Remove provisional bookkeeping markers.
    name = re.split(
        r"__PROVISIONAL__",
        name,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    # Remove double-underscore image ID suffix.
    name = name.split(
        "__",
        1
    )[0]

    cleaned = normalize_name(name)

    # Remove leading role markers.
    prefixes = (
        "training",
        "testing",
        "train",
        "test",
        "generated",
        "authentic",
        "source",
        "fake",
        "real",
        "ai"
    )

    for _ in range(6):

        new = next(
            (
                cleaned[len(prefix):]
                for prefix in prefixes
                if (
                    cleaned.startswith(prefix)
                    and len(cleaned) > len(prefix)
                )
            ),
            None
        )

        if new is None:
            break

        cleaned = new

    # Exact source match.
    if cleaned in KNOWN_SOURCES:
        return cleaned

    # Handle role suffixes.
    for suffix in (
        "generated",
        "authentic",
        "fake",
        "real",
        "ai"
    ):

        if (
            cleaned.endswith(suffix)
            and cleaned[:-len(suffix)] in KNOWN_SOURCES
        ):

            return cleaned[:-len(suffix)]

    # Handle source names followed by numeric IDs.
    for source in sorted(
        KNOWN_SOURCES,
        key=len,
        reverse=True
    ):

        if re.fullmatch(
            re.escape(source) + r"\d+",
            cleaned
        ):

            return source

    return None


# ============================================================
# 7. EXTRACT SOURCE GROUPS
# ============================================================

def get_source_groups(df, dataset_label):

    """
    Prefer source_group metadata.

    Fall back to image_name when source_group is missing
    or cannot be parsed.

    Conflicting source metadata raises an error.
    """

    n = len(df)

    if "source_group" in df.columns:

        from_column = (
            df["source_group"]
            .map(canonical_source)
        )

    else:

        from_column = pd.Series(
            [None] * n,
            index=df.index,
            dtype="object"
        )

    from_name = (
        df["image_name"]
        .map(canonical_source)
    )

    # Check conflicts between available metadata.
    conflict = (
        from_column.notna()
        &
        from_name.notna()
        &
        (from_column != from_name)
    )

    if conflict.any():

        columns = [
            col for col in (
                "image_name",
                "source_group",
                "class_label"
            )
            if col in df.columns
        ]

        examples = df.loc[
            conflict,
            columns
        ].head(10)

        raise ValueError(
            f"{dataset_label}: source_group conflicts "
            f"with image_name in {int(conflict.sum())} rows.\n"
            f"{examples.to_string(index=False)}"
        )

    result = from_column.combine_first(
        from_name
    )

    if result.isna().any():

        missing = result.isna()

        columns = [
            col for col in (
                "image_name",
                "source_group",
                "class_label"
            )
            if col in df.columns
        ]

        examples = df.loc[
            missing,
            columns
        ].head(10)

        raise ValueError(
            f"{dataset_label}: unable to identify "
            f"source provenance in {int(missing.sum())} rows.\n"
            f"Examples:\n"
            f"{examples.to_string(index=False)}\n"
            "Provide verified source_group values or "
            "update canonical_source() for the actual naming format."
        )

    fallback = int(
        (
            from_column.isna()
            &
            from_name.notna()
        ).sum()
    )

    if fallback:

        print(
            f"INFO: {dataset_label}: "
            f"parsed {fallback} source names from image_name."
        )

    return result.astype(str)


# ============================================================
# 8. VERIFY TRAINING AND TESTING SPLIT
# ============================================================

def verify_split(train_df, test_df):

    """
    Verify:

    1. Image-name availability.
    2. Duplicate image names.
    3. Train/test image-name overlap (reported only).
    4. Held-out source exclusion from training.
    5. Correct source assignments in testing.
    """

    if "image_name" not in train_df.columns:

        raise ValueError(
            "Training image_name column is missing."
        )

    if "image_name" not in test_df.columns:

        raise ValueError(
            "Testing image_name column is missing."
        )

    if (
        train_df["image_name"].isna().any()
        or test_df["image_name"].isna().any()
    ):

        raise ValueError(
            "Missing image_name values in training or testing."
        )

    train_names = (
        train_df["image_name"]
        .astype(str)
        .str.strip()
    )

    test_names = (
        test_df["image_name"]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Duplicate image-name information
    # --------------------------------------------------------

    n_train_dups = int(
        train_names.duplicated().sum()
    )

    n_test_dups = int(
        test_names.duplicated().sum()
    )

    if n_train_dups:

        print(
            f"INFO: {n_train_dups} duplicate "
            "image names in training."
        )

    if n_test_dups:

        print(
            f"INFO: {n_test_dups} duplicate "
            "image names in testing."
        )

    # --------------------------------------------------------
    # Train/test overlap diagnostic
    # Preserves the original non-blocking behavior.
    # --------------------------------------------------------

    overlap = (
        set(train_names)
        &
        set(test_names)
    )

    print(
        "Train/test exact image-name overlap:",
        len(overlap)
    )

    if overlap:

        print(
            "WARNING: Exact image-name overlap detected. "
            "Verify whether these represent the same images."
        )

        print(
            "Examples:",
            list(sorted(overlap))[:10]
        )

    # --------------------------------------------------------
    # Encode labels
    # --------------------------------------------------------

    y_train = encode_labels(
        train_df
    )

    y_test = encode_labels(
        test_df
    )

    if (
        y_train.nunique() != 2
        or y_test.nunique() != 2
    ):

        raise ValueError(
            "Both training and testing must contain "
            "AI-generated and Real classes."
        )

    # --------------------------------------------------------
    # Extract source metadata
    # --------------------------------------------------------

    train_groups = get_source_groups(
        train_df,
        "TRAINING"
    )

    test_groups = get_source_groups(
        test_df,
        "TESTING"
    )

    generator_key = normalize_name(
        HELD_OUT_GENERATOR
    )

    real_key = normalize_name(
        HELD_OUT_REAL_SOURCE
    )

    # --------------------------------------------------------
    # Check held-out source leakage in training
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
            (train_groups == real_key)
        )

    )

    if forbidden_train.any():

        columns = [
            col for col in (
                "image_name",
                "source_group",
                "class_label"
            )
            if col in train_df.columns
        ]

        examples = train_df.loc[
            forbidden_train,
            columns
        ].head(10)

        raise ValueError(

            "HELD-OUT SOURCE LEAKAGE: "

            f"{int(forbidden_train.sum())} "
            "FLUX1 AI / Flickr Real records "
            "were found in training.\n"

            f"{examples.to_string(index=False)}"

        )

    # --------------------------------------------------------
    # Verify independent testing source assignments
    # --------------------------------------------------------

    expected_test_groups = np.where(

        y_test.to_numpy() == 1,

        generator_key,

        real_key

    )

    mismatches = (
        test_groups.to_numpy()
        != expected_test_groups
    )

    if mismatches.any():

        bad = test_df.loc[
            mismatches,
            [
                "image_name",
                "class_label"
            ]
        ].copy()

        bad["Parsed_Source"] = (
            test_groups[mismatches]
            .map(KNOWN_SOURCES)
            .values
        )

        bad["Expected_Source"] = np.where(
            y_test.to_numpy()[mismatches] == 1,
            HELD_OUT_GENERATOR,
            HELD_OUT_REAL_SOURCE
        )

        counts = pd.crosstab(
            test_df["class_label"].astype(str),
            test_groups.map(KNOWN_SOURCES),
            rownames=["class_label"],
            colnames=["parsed_source"],
            dropna=False
        )

        raise ValueError(

            "Testing records do not have the expected "
            "FLUX.1 AI and Flickr Real source assignments.\n\n"

            f"Sources by class:\n{counts.to_string()}\n\n"

            f"First mismatches:\n"
            f"{bad.head(10).to_string(index=False)}"

        )

    print("\nSource provenance validation: PASSED")

    print("Held-out source leakage validation: PASSED")


# ============================================================
# 9. PREPARE NUMERIC FEATURES
# ============================================================

def numeric_features(df):

    return (

        df[FEATURES]

        .apply(
            pd.to_numeric,
            errors="coerce"
        )

        .replace(
            [np.inf, -np.inf],
            np.nan
        )

    )


# ============================================================
# 10. CREATE RBF-SVM MODEL
# ============================================================

def make_model():

    """Same SVM configuration as the original evaluation."""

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
# 11. TRAIN AND EVALUATE FLUX.1 + FLICKR
# ============================================================

def evaluate(train_file, test_file, output_dir):

    print("\n" + "=" * 80)

    print("HELD-OUT PAIR:", PAIR_NAME)

    print("=" * 80)

    print("\nTraining file:", train_file)

    print("Testing file :", test_file)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_df = load_excel(
        train_file
    )

    test_df = load_excel(
        test_file
    )

    # --------------------------------------------------------
    # Verify source assignments
    # --------------------------------------------------------

    verify_split(
        train_df,
        test_df
    )

    # --------------------------------------------------------
    # Verify expected dataset sizes
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Prepare feature matrices
    # --------------------------------------------------------

    X_train = numeric_features(
        train_df
    )

    X_test = numeric_features(
        test_df
    )

    y_train = encode_labels(
        train_df
    )

    y_test = encode_labels(
        test_df
    )

    all_missing = (
        X_train.columns[
            X_train.isna().all()
        ].tolist()
    )

    if all_missing:

        raise ValueError(
            "Entirely missing training features: "
            f"{all_missing}"
        )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("DATASET SUMMARY")

    print("=" * 65)

    print("Training samples:", len(X_train))

    print("Testing samples :", len(X_test))

    print(
        "Training AI     :",
        int((y_train == 1).sum())
    )

    print(
        "Training Real   :",
        int((y_train == 0).sum())
    )

    print(
        "Testing AI      :",
        int((y_test == 1).sum())
    )

    print(
        "Testing Real    :",
        int((y_test == 0).sum())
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

    y_pred = model.predict(
        X_test
    )

    y_score = model.decision_function(
        X_test
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    tn, fp, fn, tp = (

        int(v)

        for v in confusion_matrix(

            y_test,

            y_pred,

            labels=[0, 1]

        ).ravel()

    )

    # --------------------------------------------------------
    # Performance metrics
    # --------------------------------------------------------

    accuracy = (
        accuracy_score(
            y_test,
            y_pred
        ) * 100
    )

    tpr = (
        tp / (tp + fn) * 100
    )

    fpr = (
        fp / (fp + tn) * 100
    )

    auc = (
        roc_auc_score(
            y_test,
            y_score
        ) * 100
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

    print(f"TP : {tp}")

    print(f"TN : {tn}")

    print(f"FP : {fp}")

    print(f"FN : {fn}")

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

        "Held_Out_Pair": PAIR_NAME,

        "Train_N": len(X_train),

        "Test_N": len(X_test),

        "Train_AI": int((y_train == 1).sum()),

        "Train_Real": int((y_train == 0).sum()),

        "Test_AI": int((y_test == 1).sum()),

        "Test_Real": int((y_test == 0).sum()),

        "Accuracy (%)": accuracy,

        "TPR (%)": tpr,

        "FPR (%)": fpr,

        "AUC (%)": auc,

        "TP": tp,

        "TN": tn,

        "FP": fp,

        "FN": fn

    }

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Metrics
    pd.DataFrame(
        [metrics]
    ).to_csv(

        output_dir / "metrics.csv",

        index=False

    )

    # Predictions
    predictions = test_df.copy()

    predictions["Actual_Label"] = (
        y_test.to_numpy()
    )

    predictions["Predicted_Label"] = (
        y_pred
    )

    predictions["SVM_Score"] = (
        y_score
    )

    predictions.to_csv(

        output_dir / "predictions.csv",

        index=False

    )

    # Confusion matrix
    cm.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    print("\n" + "=" * 80)

    print("ZERO-SHOT EVALUATION COMPLETED")

    print("=" * 80)

    print("\nResults saved to:")

    print(output_dir)

    return metrics


# ============================================================
# 12. MAIN
# ============================================================

def main():

    args = parse_arguments()

    train_file = args.train_file

    test_file = args.test_file

    output_dir = args.output_dir

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    if not train_file.is_file():

        raise FileNotFoundError(
            f"Training file not found: {train_file}"
        )

    if not test_file.is_file():

        raise FileNotFoundError(
            f"Testing file not found: {test_file}"
        )

    # --------------------------------------------------------
    # Run evaluation
    # --------------------------------------------------------

    evaluate(
        train_file,
        test_file,
        output_dir
    )


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
