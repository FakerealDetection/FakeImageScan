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

FEATURES = [
    "SSIM",
    "Naturalness",
    "complexity",
    "confidence"
]


# Seven LOGRSO evaluation pairs.
# Expected test sizes are preserved from the original code.

PAIRS = [
    ("StyleGAN2 + FFHQ", "StyleGAN2_FFHQ",
     "StyleGAN2", "FFHQ", 1000),

    ("SDXL + MS-COCO", "SDXL_MS-COCO",
     "SDXL", "MS-COCO", 1000),

    ("DALL-E + LAION", "DALL-E_LAION",
     "DALL-E", "LAION", 1000),

    ("BigGAN + ImageNet", "BigGAN_ImageNet",
     "BigGAN", "ImageNet", 500),

    ("Stable Diffusion + RAISE", "Stable_Diffusion_RAISE",
     "Stable Diffusion", "RAISE", 1000),

    ("DiT + ImageNet", "DiT_ImageNet",
     "DiT", "ImageNet", 500),

    ("DeepFloyd-IF + LSUN", "DeepFloyd-IF_LSUN",
     "DeepFloyd-IF", "LSUN", 1000),
]


# Six perturbation conditions.
# Folder names must match the actual directory names.

CONDITIONS = [
    ("JPEG (Q=70)", "JPEG_Q70"),

    ("Resize (0.5x)", "RESIZE_0_5"),

    ("Gaussian Blur (sigma=1.5)", "BLUR_SIGMA1_5"),

    ("Gaussian Noise (sigma=10)", "NOISE_SIGMA10"),

    ("FGSM (epsilon=2/255)", "FGSM_EPS2"),

    ("FGSM (epsilon=4/255)", "FGSM_EPS4"),
]


METRIC_COLUMNS = [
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
            "FakeImageScan perturbation evaluation "
            "using seven LOGRSO pairs and six conditions."
        )
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        required=True,
        help="Directory containing the seven training workbooks."
    )

    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help=(
            "Parent directory containing the six "
            "perturbation testing folders."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for saving evaluation results."
    )

    return parser.parse_args()


# ============================================================
# 3. GENERAL HELPER FUNCTIONS
# ============================================================

def normalize_name(name):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def find_matching_file(folder, pair_key):


    if not folder.is_dir():

        raise FileNotFoundError(
            f"Folder does not exist: {folder}"
        )

    key = normalize_name(pair_key)

    matches = [
        file
        for file in folder.glob("*.xlsx")
        if (
            not file.name.startswith("~$")
            and key in normalize_name(file.stem)
        )
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Expected exactly one workbook for {pair_key!r} "
            f"in {folder}.\n"
            f"Found {len(matches)}: "
            f"{[f.name for f in matches]}"
        )

    return matches[0]

# ============================================================
# 4. LOAD EXCEL DATA
# ============================================================

def load_excel(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Excel file not found: {path}"
        )

    sheets = pd.read_excel(
        path,
        sheet_name=None
    )

    valid = []

    required = FEATURES + [
        "class_label",
        "image_name"
    ]

    for sheet_name, frame in sheets.items():

        frame.columns = (
            frame.columns.astype(str).str.strip()
        )

        if all(
            column in frame.columns
            for column in required
        ):

            valid.append(
                (sheet_name, frame)
            )

    if len(valid) != 1:

        raise ValueError(
            f"{path.name}: expected one worksheet containing "
            f"image_name, class_label and {FEATURES}.\n"
            f"Found {len(valid)}."
        )

    return (
        valid[0][1]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# 5. ENCODE CLASS LABELS
# ============================================================

def encode_labels(df):

    raw = (
        df["class_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    labels = raw.map({

        "ai": 1,
        "fake": 1,
        "generated": 1,
        "synthetic": 1,
        "ai-generated": 1,

        "real": 0,
        "authentic": 0,

    })

    if labels.isna().any():

        raise ValueError(
            "Unknown class_label values: "
            f"{raw[labels.isna()].unique()}"
        )

    return labels.astype(int)


# ============================================================
# 6. KNOWN GENERATOR AND REAL SOURCES
# ============================================================

KNOWN_SOURCES = {

    normalize_name(source): source

    for _, _, generator, real_source, _ in PAIRS

    for source in (
        generator,
        real_source
    )

}


# ============================================================
# 7. SOURCE-NAME PARSING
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

    # Remove image ID suffix after double underscore.
    name = name.split(
        "__",
        1
    )[0]

    cleaned = normalize_name(name)

    # Remove leading dataset-role and perturbation markers.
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
        "ai",

        "jpegq70",
        "resize05",
        "blursigma15",
        "noisesigma10",
        "fgsmeps2",
        "fgsmeps4",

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

    # Remove class-role suffix only when the remaining
    # identifier matches a known source.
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
# 8. EXTRACT SOURCE GROUPS
# ============================================================

def get_source_groups(df, dataset_label):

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

    # Check metadata consistency.
    conflict = (
        from_column.notna()
        &
        from_name.notna()
        &
        (from_column != from_name)
    )

    if conflict.any():

        columns = [
            c for c in (
                "image_name",
                "source_group",
                "class_label"
            )
            if c in df.columns
        ]

        rows = df.loc[
            conflict,
            columns
        ].head(8)

        raise ValueError(
            f"{dataset_label}: source_group conflicts "
            f"with image_name in {int(conflict.sum())} rows.\n"
            f"{rows.to_string(index=False)}\n"
            "Confirm actual image provenance."
        )

    result = from_column.combine_first(
        from_name
    )

    if result.isna().any():

        missing = result.isna()

        columns = [
            c for c in (
                "image_name",
                "source_group",
                "class_label"
            )
            if c in df.columns
        ]

        examples = df.loc[
            missing,
            columns
        ].head(10)

        raise ValueError(
            f"{dataset_label}: source provenance cannot "
            f"be identified in {int(missing.sum())} rows.\n"
            f"Examples:\n"
            f"{examples.to_string(index=False)}\n"
            "Provide verified source_group values or "
            "update canonical_source() for your naming convention."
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
            f"  INFO: {dataset_label}: "
            f"parsed {fallback} source names from image_name."
        )

    return result.astype(str)


# ============================================================
# 9. CANONICAL IMAGE IDS
# ============================================================

def canonical_image_id(raw):

    if pd.isna(raw):
        return None

    name = re.split(
        r"[/\\]",
        str(raw).strip()
    )[-1]

    name = re.sub(
        r"\.[^.]+$",
        "",
        name
    )

    name = re.sub(
        r"__PROVISIONAL__",
        "_",
        name,
        flags=re.IGNORECASE
    )

    name = re.sub(
        r"^(?:train|test)[\s_-]+",
        "",
        name,
        flags=re.IGNORECASE
    )

    match = re.match(
        r"^(.*?)(?:__|[_-])(\d+)$",
        name
    )

    if match:

        prefix = normalize_name(
            match.group(1)
        )

        number = str(
            int(match.group(2))
        )

        return f"{prefix}:{number}"

    return normalize_name(name)


# ============================================================
# 10. VERIFY LOGRSO SPLIT
# ============================================================

def verify_split(
    train_df,
    test_df,
    generator,
    real_source,
    expected_n,
    context=""
):

    label = context or (
        f"{generator} + {real_source}"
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

    if (
        train_df["image_name"].isna().any()
        or test_df["image_name"].isna().any()
    ):

        raise ValueError(
            f"{label}: missing image_name values."
        )

    # --------------------------------------------------------
    # Check duplicate image IDs
    # --------------------------------------------------------

    train_ids = train_names.map(
        canonical_image_id
    )

    test_ids = test_names.map(
        canonical_image_id
    )

    train_dups = int(
        train_ids.duplicated().sum()
    )

    test_dups = int(
        test_ids.duplicated().sum()
    )

    if train_dups or test_dups:

        print(
            f"  WARNING {label}: duplicate image IDs "
            f"train={train_dups}, test={test_dups}"
        )

    # --------------------------------------------------------
    # Check train/test overlap
    # --------------------------------------------------------

    overlap = (
        set(train_ids.dropna())
        &
        set(test_ids.dropna())
    )

    if overlap:

        raise ValueError(
            f"{label}: DATA LEAKAGE: "
            f"{len(overlap)} overlapping image IDs.\n"
            f"Examples: {sorted(overlap)[:10]}"
        )

    # --------------------------------------------------------
    # Check expected testing size
    # --------------------------------------------------------

    if len(test_df) != expected_n:

        raise ValueError(
            f"{label}: expected {expected_n} testing rows, "
            f"but found {len(test_df)}."
        )

    # --------------------------------------------------------
    # Encode labels
    # --------------------------------------------------------

    y_train = encode_labels(train_df)

    y_test = encode_labels(test_df)

    if (
        y_train.nunique() != 2
        or y_test.nunique() != 2
    ):

        raise ValueError(
            f"{label}: both AI and Real classes "
            "are required in training and testing."
        )

    # --------------------------------------------------------
    # Extract source groups
    # --------------------------------------------------------

    train_groups = get_source_groups(
        train_df,
        f"{label} TRAIN"
    )

    test_groups = get_source_groups(
        test_df,
        f"{label} TEST"
    )

    g_key = normalize_name(generator)

    r_key = normalize_name(real_source)

    # --------------------------------------------------------
    # Check held-out source leakage
    # --------------------------------------------------------

    forbidden = (

        (
            (y_train == 1)
            &
            train_groups.eq(g_key)
        )

        |

        (
            (y_train == 0)
            &
            train_groups.eq(r_key)
        )

    )

    if forbidden.any():

        columns = [
            c for c in (
                "image_name",
                "source_group",
                "class_label"
            )
            if c in train_df.columns
        ]

        rows = train_df.loc[
            forbidden,
            columns
        ].head(10)

        raise ValueError(
            f"{label}: HELD-OUT SOURCE LEAKAGE: "
            f"{int(forbidden.sum())} training rows.\n"
            f"{rows.to_string(index=False)}"
        )

    # --------------------------------------------------------
    # Verify testing source assignments
    # --------------------------------------------------------

    expected = pd.Series(

        np.where(
            y_test.to_numpy() == 1,
            g_key,
            r_key
        ),

        index=test_df.index

    )

    mismatches = test_groups.ne(
        expected
    )

    if mismatches.any():

        columns = [
            c for c in (
                "image_name",
                "source_group",
                "class_label"
            )
            if c in test_df.columns
        ]

        examples = test_df.loc[
            mismatches,
            columns
        ].copy()

        examples["Parsed_Source"] = (
            test_groups.loc[mismatches]
            .map(KNOWN_SOURCES)
        )

        examples["Expected_Source"] = (
            expected.loc[mismatches]
            .map(KNOWN_SOURCES)
        )

        counts = pd.crosstab(

            test_df["class_label"].astype(str),

            test_groups.map(KNOWN_SOURCES),

            rownames=["class_label"],

            colnames=["parsed_source"],

            dropna=False

        )

        raise ValueError(

            f"{label}: {int(mismatches.sum())} "
            "TEST source assignments do not match "
            f"the held-out pair ({generator} AI / "
            f"{real_source} Real).\n"

            f"Sources by class:\n{counts.to_string()}\n"

            f"First mismatches:\n"
            f"{examples.head(10).to_string(index=False)}\n"

            "Inspect the input workbook and verify provenance."
        )

    return y_train, y_test


# ============================================================
# 11. CREATE RBF-SVM MODEL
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
# 12. PREPARE NUMERIC FEATURES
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
# 13. EVALUATE ONE PERTURBATION FOLD
# ============================================================

def evaluate_one(
    condition_name,
    condition_key,
    pair,
    train_df,
    test_file,
    output_dir
):

    (
        pair_name,
        pair_key,
        generator,
        real_source,
        expected_n
    ) = pair

    # --------------------------------------------------------
    # Load testing workbook
    # --------------------------------------------------------

    test_df = load_excel(
        test_file
    )

    # --------------------------------------------------------
    # Validate LOGRSO split
    # --------------------------------------------------------

    y_train, y_test = verify_split(

        train_df,

        test_df,

        generator,

        real_source,

        expected_n,

        context=f"{condition_name} / {pair_name}"

    )

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    X_train = numeric_features(
        train_df
    )

    X_test = numeric_features(
        test_df
    )

    all_missing = (
        X_train.columns[
            X_train.isna().all()
        ].tolist()
    )

    if all_missing:

        raise ValueError(
            f"{condition_name} / {pair_name}: "
            f"entirely missing training features: "
            f"{all_missing}"
        )

    # --------------------------------------------------------
    # Create a fresh model for each evaluation
    # --------------------------------------------------------

    model = make_model()

    model.fit(
        X_train,
        y_train
    )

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
    # Calculate performance metrics
    # --------------------------------------------------------

    accuracy = (
        100.0
        * accuracy_score(
            y_test,
            y_pred
        )
    )

    tpr = (
        100.0
        * tp / (tp + fn)
    )

    fpr = (
        100.0
        * fp / (fp + tn)
    )

    auc = (
        100.0
        * roc_auc_score(
            y_test,
            y_score
        )
    )

    # --------------------------------------------------------
    # Prepare results
    # --------------------------------------------------------

    metrics = {

        "Condition": condition_name,

        "Condition_Folder": condition_key,

        "Held_Out_Pair": pair_name,

        "Train_N": len(train_df),

        "Test_N": len(test_df),

        "TP": tp,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "Accuracy (%)": accuracy,

        "TPR (%)": tpr,

        "FPR (%)": fpr,

        "AUC (%)": auc

    }

    # --------------------------------------------------------
    # Display fold results
    # --------------------------------------------------------

    print(

        f"  {pair_name:29s} "

        f"Train={len(train_df):5d} "

        f"Test={len(test_df):5d} "

        f"Acc={accuracy:6.2f}% "

        f"TPR={tpr:6.2f}% "

        f"FPR={fpr:6.2f}% "

        f"AUC={auc:6.2f}%"

    )

    # --------------------------------------------------------
    # Save individual fold outputs
    # --------------------------------------------------------

    fold_output = (

        output_dir

        / condition_key

        / normalize_name(pair_key)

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

    predictions["Predicted_Label"] = (
        y_pred
    )

    predictions["SVM_Score"] = (
        y_score
    )

    predictions.to_csv(

        fold_output / "predictions.csv",

        index=False

    )

    # Confusion matrix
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

    cm.to_csv(
        fold_output / "confusion_matrix.csv"
    )

    return metrics


# ============================================================
# 14. CALCULATE SEVEN-FOLD MEAN +/- SD
# ============================================================

def mean_sd_summary(results, condition_order):

    df = pd.DataFrame(
        results
    )

    rows = []

    for condition in condition_order:

        sub = df.loc[
            df["Condition"] == condition
        ]

        if len(sub) != 7:

            raise ValueError(
                f"Expected exactly seven folds for "
                f"{condition}, found {len(sub)}."
            )

        row = {

            "Perturbation": condition,

            "Fold_Count": len(sub)

        }

        for metric in METRIC_COLUMNS:

            row[f"{metric} Mean"] = float(
                sub[metric].mean()
            )

            row[f"{metric} SD"] = float(
                sub[metric].std(ddof=1)
            )

        rows.append(row)

    return pd.DataFrame(
        rows
    )


# ============================================================
# 15. PRINT FINAL SUMMARY
# ============================================================

def print_actual_summary(summary):

    print("\n" + "=" * 140)

    print("SEVEN-FOLD MEAN ± STANDARD DEVIATION")

    print("=" * 140)

    header = (

        f"{'Perturbation':31s}"

        f"{'Accuracy (%)':>21s}"

        f"{'TPR (%)':>21s}"

        f"{'FPR (%)':>21s}"

        f"{'AUC (%)':>21s}"

    )

    print(header)

    for _, row in summary.iterrows():

        values = [

            f"{row[f'{metric} Mean']:.2f} "
            f"± {row[f'{metric} SD']:.2f}"

            for metric in METRIC_COLUMNS

        ]

        print(

            f"{row['Perturbation'][:31]:31s}"

            + " ".join(
                f"{value:>21s}"
                for value in values
            )

        )


# ============================================================
# 16. MAIN EVALUATION
# ============================================================

def main():

    args = parse_arguments()

    train_dir = args.train_dir

    test_root = args.test_dir

    output_dir = args.output_dir

    # --------------------------------------------------------
    # Validate directories
    # --------------------------------------------------------

    if not train_dir.is_dir():

        raise FileNotFoundError(
            f"Missing training folder: {train_dir}"
        )

    if not test_root.is_dir():

        raise FileNotFoundError(
            f"Missing testing folder: {test_root}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Verify six perturbation folders
    # --------------------------------------------------------

    condition_folders = [

        (label, folder, test_root / folder)

        for label, folder in CONDITIONS

    ]

    for label, folder_name, folder_path in condition_folders:

        if not folder_path.is_dir():

            raise FileNotFoundError(
                f"Missing testing folder for {label}: "
                f"{folder_path}"
            )

    # --------------------------------------------------------
    # Display configuration
    # --------------------------------------------------------

    print("\n" + "=" * 100)

    print("FAKEIMAGESCAN - PERTURBATION EVALUATION")

    print("=" * 100)

    print("\nTraining directory:", train_dir)

    print("Testing directory :", test_root)

    print("Output directory  :", output_dir)

    print("\nTotal LOGRSO pairs:", len(PAIRS))

    print("Perturbation conditions:", len(CONDITIONS))

    print(
        "Total evaluations:",
        len(PAIRS) * len(CONDITIONS)
    )

    # --------------------------------------------------------
    # Load seven training workbooks
    # --------------------------------------------------------

    training = {}

    for pair_name, pair_key, *_ in PAIRS:

        train_file = find_matching_file(
            train_dir,
            pair_key
        )

        training[pair_key] = load_excel(
            train_file
        )

        print(

            f"\nTraining {pair_name}: "

            f"{train_file.name} "

            f"({len(training[pair_key])} rows)"

        )

    # --------------------------------------------------------
    # Evaluate all six conditions and seven folds
    # --------------------------------------------------------

    all_results = []

    for condition_name, folder_name, test_folder in condition_folders:

        print("\n" + "=" * 100)

        print(
            f"CONDITION: {condition_name} | {folder_name}"
        )

        print("=" * 100)

        condition_results = []

        for pair in PAIRS:

            pair_name, pair_key, *_ = pair

            test_file = find_matching_file(
                test_folder,
                pair_key
            )

            result = evaluate_one(

                condition_name,

                folder_name,

                pair,

                training[pair_key],

                test_file,

                output_dir

            )

            condition_results.append(
                result
            )

            all_results.append(
                result
            )

        # Save seven-fold results for this condition.
        condition_df = pd.DataFrame(
            condition_results
        )

        condition_df.to_csv(

            output_dir
            / folder_name
            / "condition_results.csv",

            index=False

        )

        print(
            f"\nCompleted {condition_name}: "
            f"{len(condition_results)} folds."
        )

    # --------------------------------------------------------
    # Generate overall results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(

        output_dir
        / "Perturbation_All_Results.csv",

        index=False

    )

    # --------------------------------------------------------
    # Generate seven-fold summary
    # --------------------------------------------------------

    condition_order = [

        label

        for label, _ in CONDITIONS

    ]

    summary = mean_sd_summary(

        all_results,

        condition_order

    )

    print_actual_summary(
        summary
    )

    summary.to_csv(

        output_dir
        / "Perturbation_Mean_SD.csv",

        index=False

    )

    # --------------------------------------------------------
    # Final evaluation statistics
    # --------------------------------------------------------

    print("\n" + "=" * 90)

    print("FINAL EVALUATION SUMMARY")

    print("=" * 90)

    print(
        "Total perturbation conditions:",
        len(CONDITIONS)
    )

    print(
        "Total LOGRSO folds:",
        len(PAIRS)
    )

    print(
        "Total evaluations completed:",
        len(results_df)
    )

    print("\nResults saved to:")

    print(output_dir)

    print("\nGenerated summary files:")

    print("- Perturbation_All_Results.csv")

    print("- Perturbation_Mean_SD.csv")

    print("\nPERTURBATION EVALUATION COMPLETED SUCCESSFULLY.")


# ============================================================
# 17. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
