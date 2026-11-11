
# FakeImageScan — Evaluation and Reproducibility

This repository contains the evaluation datasets, extracted features, and baseline prediction scores for **FakeImageScan**, proposed in:

**Beyond Visual Artifacts: Detecting AI-Generated Images via Model Affinity and Task Difficulty**

The evaluation includes:

1. Seven-fold Leave-One-Generator-and-Real-Source-Out (LOGRSO) evaluation.
2. Comparison with six AI-generated image detection baselines.
3. External zero-shot evaluation using FLUX.1 [dev] and Flickr2K.
4. Robustness evaluation under common image perturbations and surrogate-transfer adversarial perturbations.

The provided Excel workbooks contain image-level features and prediction scores used for evaluation. The corresponding Python evaluation scripts can be included alongside these files.

## 1. Repository Structure

```text
Evaluation/
│
├── Baselines/
│   ├── AEROBLADE.xlsx
│   ├── AIDE.xlsx
│   ├── LOTA.xlsx
│   ├── UFID.xlsx
│   ├── VIBAIGC.xlsx
│   └── ZED.xlsx
│
├── FakeimageScan/
│   ├── Training_Pairs/
│   │   ├── 01_StyleGAN2_+_FFHQ.xlsx
│   │   ├── 02_SDXL_+_MS-COCO.xlsx
│   │   ├── 03_DALL-E_+_LAION.xlsx
│   │   ├── 04_BigGAN_+_ImageNet.xlsx
│   │   ├── 05_Stable_Diffusion_+_RAISE.xlsx
│   │   ├── 06_DiT_+_ImageNet.xlsx
│   │   └── 07_DeepFloyd-IF_+_LSUN.xlsx
│   │
│   └── Testing_Pairs/
│       └── [Same seven fold filenames]
│
├── Flickr_Flux_Baselines/
│   ├── AEROBLADE.xlsx
│   ├── AIDE.xlsx
│   ├── LOTA.xlsx
│   ├── UFID.xlsx
│   ├── VIBAIGC.xlsx
│   └── ZED.xlsx
│
├── Flickr_Flux_FakeimageScan/
│   ├── Training_pairs/
│   │   └── FLUX1_Flickr_training.xlsx
│   └── Testing_pairs/
│       └── FLUX1_Flickr_testing.xlsx
│
├── Perturbation/
│   ├── Training_Pairs/
│   │   └── [Seven LOGRSO training workbooks]
│   │
│   └── Testing_Pairs/
│       ├── BLUR_SIGMA1_5/
│       ├── FGSM_EPS2/
│       ├── FGSM_EPS4/
│       ├── JPEG_Q70/
│       ├── NOISE_SIGMA10/
│       └── RESIZE_0_5/
│
└── README.md
```

Each perturbation folder contains seven testing workbooks corresponding to the seven LOGRSO folds.

**Note:** Folder names and capitalization follow the released dataset structure.

## 2. Seven-Fold LOGRSO Evaluation

We evaluate FakeImageScan using a **Leave-One-Generator-and-Real-Source-Out (LOGRSO)** protocol.

For each fold, the corresponding synthetic generator and authentic-image source are excluded from FakeImageScan training. The classifier is independently trained using the remaining training data and evaluated on the held-out test pair.

The seven evaluation pairs are:

| Fold | Held-Out Generator | Authentic Source | Synthetic Test | Authentic Test |
|---|---|---|---:|---:|
| 1 | StyleGAN2 | FFHQ | 500 | 500 |
| 2 | SDXL | MS-COCO | 500 | 500 |
| 3 | DALL-E | LAION | 500 | 500 |
| 4 | BigGAN | ImageNet | 250 | 250 |
| 5 | Stable Diffusion | RAISE | 500 | 500 |
| 6 | DiT | ImageNet | 250 | 250 |
| 7 | DeepFloyd-IF | LSUN | 500 | 500 |
| **Total** | | | **3,000** | **3,000** |

The evaluation contains **6,000 held-out test observations** across seven folds.

For the two ImageNet-associated folds, disjoint authentic ImageNet test subsets are used. All authentic ImageNet images are excluded from the corresponding training partitions. The other ImageNet-associated synthetic generator remains eligible for training.

### 2.1 FakeImageScan Features

The FakeImageScan Excel files contain four extracted image-level features:

| Feature | Excel Column | Description |
|---|---|---|
| Inpainting Accuracy | `SSIM` | Reconstruction consistency measured using SSIM |
| Segmentation Confidence | `confidence` | Confidence response from the segmentation model |
| Pixel Naturalness | `Naturalness` | Statistical predictability of image pixels |
| Image Complexity | `complexity` | Composite image-complexity descriptor |

Additional columns include:

- `No.` — Row index.
- `image_name` — Image identifier.
- `class_label` — Ground-truth label (`AI` or `Real`).

The four extracted features are used as input to the FakeImageScan classifier.

### 2.2 FakeImageScan Classifier

FakeImageScan employs a Support Vector Machine with a radial basis function (RBF) kernel.

The final classifier configuration is:

```python
SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)
```

The classifier is trained independently for each LOGRSO fold.

Missing-value imputation and feature standardization are fitted using the corresponding training partition. The fitted preprocessing parameters are applied unchanged to the held-out test partition.

Continuous classifier scores are used to compute ROC-AUC.


### 2.3 FakeImageScan Evaluation

FakeImageScan is evaluated using the seven-fold Leave-One-Generator-and-Real-Source-Out (LOGRSO) protocol.

Training workbooks are located in:

```text
FakeimageScan/Training_Pairs/
```

Testing workbooks are located in:

```text
FakeimageScan/Testing_Pairs/
```

Each training workbook corresponds to the testing workbook with the same filename.

For example:

```text
Training:
FakeimageScan/Training_Pairs/01_StyleGAN2_+_FFHQ.xlsx

Testing:
FakeimageScan/Testing_Pairs/01_StyleGAN2_+_FFHQ.xlsx
```

The evaluation script automatically identifies the corresponding training and testing workbooks for all seven LOGRSO folds. An independent RBF-SVM classifier is trained for each fold and evaluated on its held-out test pair.

**Install Dependencies**

```bash
pip install numpy pandas scikit-learn openpyxl
```

**Run Evaluation**

From the `Evaluation/` directory, execute:

```bash
python FakeimageScan_eval.py \
  --train-dir "FakeimageScan/Training_Pairs" \
  --test-dir "FakeimageScan/Testing_Pairs" \
  --output-dir "Results/FakeimageScan"
```

**Evaluation Outputs**

The script automatically creates the specified output directory and saves:

- `metrics.csv` — Accuracy, TPR, FPR, AUC, and confusion-matrix counts for each fold.
- `predictions.csv` — Ground-truth labels, predicted labels, and continuous SVM decision scores.
- `confusion_matrix.csv` — Confusion matrix for each fold.
- `LOGRSO_All_7_Folds.csv` — Combined results across all seven LOGRSO folds.
- `LOGRSO_Mean_SD.csv` — Unweighted mean and sample standard deviation of Accuracy, TPR, FPR, and AUC across the seven folds.

All evaluation metrics are calculated independently for each held-out pair. The aggregate results are reported as the unweighted mean ± sample standard deviation across the seven folds, consistent with Table I and Table II of the manuscript.


### 2.4 FakeImageScan External Zero-Shot Evaluation

FakeImageScan is evaluated on an external FLUX.1 [dev]/Flickr2K benchmark consisting of 1,000 AI-generated images and 1,000 authentic images.

**Training Dataset**

```text
Flickr_Flux_FakeimageScan/Training_pairs/FLUX1_Flickr_training.xlsx
```

**Testing Dataset**

```text
Flickr_Flux_FakeimageScan/Testing_pairs/FLUX1_Flickr_testing.xlsx
```

The training workbook contains 6,000 samples, while the external testing workbook contains 2,000 samples.

The evaluation uses the same four FakeImageScan features and RBF-SVM classifier configuration as the main LOGRSO experiments.

**Run Evaluation**

From the `Evaluation/` directory:

```bash
python FakeimageScan_Zeroshot_eval.py \
  --train-file "Flickr_Flux_FakeimageScan/Training_pairs/FLUX1_Flickr_training.xlsx" \
  --test-file "Flickr_Flux_FakeimageScan/Testing_pairs/FLUX1_Flickr_testing.xlsx" \
  --output-dir "Results/FakeimageScan_FLUX_Flickr"
```

**Evaluation Outputs**

The script creates the specified output directory and saves:

- `metrics.csv` — Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `predictions.csv` — Ground-truth labels, predicted labels, and continuous SVM decision scores.
- `confusion_matrix.csv` — Confusion matrix for the external test set.

The script validates the held-out source assignments and reports the results for the FLUX.1/Flickr2K benchmark.




## 3. Baseline Evaluation

We compare FakeImageScan against six representative AI-generated image detection approaches: Universal Fake Image Detection (UFID), ZED, AEROBLADE, AIDE, LOTA, and VIBAIGC.

The released baseline Excel files contain image-level prediction scores, ground-truth labels, and fold assignments for the seven-fold Leave-One-Generator-and-Real-Source-Out (LOGRSO) evaluation.

All six baselines are evaluated on the same held-out test partitions. Each workbook contains 6,000 image-level records across seven LOGRSO folds, including 3,000 AI-generated and 3,000 authentic images.

For each baseline, Accuracy, True Positive Rate (TPR), False Positive Rate (FPR), and Area Under the ROC Curve (AUC) are calculated independently for each fold. The final results are reported as the unweighted mean and sample standard deviation across all seven folds.

The evaluation scripts use the released prediction scores without retraining the baseline models.

### 3.1 AEROBLADE Evaluation

AEROBLADE is evaluated across seven predefined LOGRSO test pairs using the released image-level reconstruction scores.

**Input Dataset**

`Baselines/AEROBLADE.xlsx`

**Evaluation Configuration**

- Input worksheet: `Image Scores`
- Score column: `Reconstruction_Error`
- Ground-truth column: `Ground_Truth`
- Decision threshold: `0.01466`
- Prediction rule: Reconstruction error below the threshold indicates AI-generated content.
- ROC-AUC is calculated using the negative reconstruction error so that higher detection scores indicate AI-generated images.

**Run Evaluation**

```bash
python AEROBLADE_eval.py \
  --input-file "Baselines/AEROBLADE.xlsx" \
  --output-dir "Results/AEROBLADE"
```

**Outputs**

- `AEROBLADE_All_7_Folds_Predictions.xlsx` — Image-level prediction results in one worksheet.
- `AEROBLADE_Per_Fold_Results.csv` — Accuracy, TPR, FPR, AUC, and confusion-matrix counts for each LOGRSO fold.
- `AEROBLADE_Mean_SD.csv` — Unweighted mean and sample standard deviation across all seven folds.

The script validates the expected generator–real-source assignments and class counts for every fold before computing the evaluation metrics.

### 3.2 AIDE Evaluation

AIDE is evaluated on seven predefined LOGRSO test pairs using its image-level prediction scores.

**Input Dataset**

`Baselines/AIDE.xlsx`

**Evaluation Configuration**

- Input worksheet: `Image Scores`
- Score column: `AI_Score`
- Ground-truth column: `True_Label_01`
- Decision threshold: `0.50`
- Prediction rule: Scores greater than or equal to 0.50 indicate AI-generated images.
- ROC-AUC is calculated using continuous `AI_Score` values.

**Run Evaluation**

```bash
python AIDE_eval.py \
  --input-file "Baselines/AIDE.xlsx" \
  --output-dir "Results/AIDE"
```

**Outputs**

- `AIDE_All_7_Folds_Predictions.xlsx` — Image-level prediction scores and labels in a single worksheet.
- `AIDE_Per_Fold_Results.csv` — Per-fold Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `AIDE_Mean_SD.csv` — Unweighted mean and sample standard deviation across the seven folds.

The script validates the fold assignments, expected sample counts, source datasets, and ground-truth labels before calculating the evaluation metrics.

### 3.3 UFID Evaluation

Universal Fake Image Detection (UFID) is evaluated across seven predefined LOGRSO test pairs using its released image-level fake probability scores.

**Input Dataset**

`Baselines/UFID.xlsx`

**Evaluation Configuration**

- Input worksheet: `Image Scores`
- Score column: `Fake Probability`
- Ground-truth column: `True_Label_01`
- Decision threshold: `0.50`
- Prediction rule: Fake probability greater than or equal to 0.50 indicates an AI-generated image.
- ROC-AUC is calculated directly using continuous `Fake Probability` scores.

**Run Evaluation**

```bash
python UFID_eval.py \
  --input-file "Baselines/UFID.xlsx" \
  --output-dir "Results/UFID"
```

**Outputs**

- `UFID_All_7_Folds_Predictions.xlsx` — Image-level prediction scores, actual labels, and predicted labels in one worksheet.
- `UFID_Per_Fold_Results.csv` — Per-fold Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `UFID_Mean_SD.csv` — Unweighted mean and sample standard deviation across the seven folds.

The script verifies dataset size, expected class distribution, generator–real-source assignments, and duplicate image identifiers before computing the evaluation metrics.

### 3.4 ZED Evaluation

ZED is evaluated on the seven predefined LOGRSO test pairs using its image-level detection scores.

**Input Dataset**

`Baselines/ZED.xlsx`

**Evaluation Configuration**

- Input worksheet: `Delta01`
- Score column: `ZED_Score`
- Ground-truth column: `True Label`
- Decision threshold: `0.045`
- Detection score: Absolute value of `ZED_Score`.
- Prediction rule: An absolute ZED score strictly greater than 0.045 indicates an AI-generated image.
- ROC-AUC is calculated using the continuous absolute ZED scores.

**Run Evaluation**

```bash
python ZED_eval.py \
  --input-file "Baselines/ZED.xlsx" \
  --output-dir "Results/ZED"
```

**Outputs**

- `ZED_All_7_Folds_Predictions.xlsx` — Image-level detection scores, actual labels, and predicted labels in one worksheet.
- `ZED_Per_Fold_Results.csv` — Per-fold Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `ZED_Mean_SD.csv` — Unweighted mean and sample standard deviation across the seven folds.

The script verifies the expected fold sizes, image identifiers, and class distributions. Generator–real-source assignments are also validated when source metadata is available.

### 3.5 LOTA Evaluation

LOTA is evaluated across seven predefined LOGRSO test pairs using its released image-level prediction probabilities.

**Input Dataset**

`Baselines/LOTA.xlsx`

**Evaluation Configuration**

- Input worksheet: `Image Scores`
- Score column: `predict_prob_fake`
- Ground-truth labels: Binary labels, where 1 indicates AI-generated and 0 indicates authentic images.
- Decision threshold: `0.50`
- Prediction rule: Fake probability greater than or equal to 0.50 indicates an AI-generated image.
- ROC-AUC is calculated directly using continuous `predict_prob_fake` scores.

**Run Evaluation**

```bash
python LOTA_eval.py \
  --input-file "Baselines/LOTA.xlsx" \
  --output-dir "Results/LOTA"
```

**Outputs**

- `LOTA_All_7_Folds_Predictions.xlsx` — Image-level prediction probabilities, actual labels, and predicted labels in one worksheet.
- `LOTA_Per_Fold_Results.csv` — Per-fold Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `LOTA_Mean_SD.csv` — Unweighted mean and sample standard deviation across the seven folds.

The script evaluates the predefined fold assignments and computes the metrics using the same aggregation procedure as the other baseline approaches.

### 3.6 VIBAIGC Evaluation

VIBAIGC is evaluated on seven predefined LOGRSO test pairs using its released image-level AI detection scores.

**Input Dataset**

`Baselines/VIBAIGC.xlsx`

**Evaluation Configuration**

- Input worksheet: `Image Scores`
- Score column: `AI_Score`
- Ground-truth column: `True_Label_01`
- Decision threshold: `0.50`
- Prediction rule: Scores greater than or equal to 0.50 indicate AI-generated images.
- ROC-AUC is calculated using continuous `AI_Score` values.

**Run Evaluation**

```bash
python VIBAIGC_eval.py \
  --input-file "Baselines/VIBAIGC.xlsx" \
  --output-dir "Results/VIBAIGC"
```

**Outputs**

- `VIBAIGC_All_7_Folds_Predictions.xlsx` — Image-level prediction scores, actual labels, and predicted labels in one worksheet.
- `VIBAIGC_Per_Fold_Results.csv` — Per-fold Accuracy, TPR, FPR, AUC, and confusion-matrix counts.
- `VIBAIGC_Mean_SD.csv` — Unweighted mean and sample standard deviation across the seven folds.

The script calculates the evaluation metrics separately for each held-out pair and reports their unweighted mean and sample standard deviation.


## 4. Evaluation Metrics

We report four metrics:

### Accuracy

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### True Positive Rate (TPR)

```text
TPR = TP / (TP + FN)
```

### False Positive Rate (FPR)

```text
FPR = FP / (FP + TN)
```

### Area Under the ROC Curve (AUC)

AUC is computed using continuous prediction scores and ground-truth labels.

For the seven-fold LOGRSO evaluation, each metric is computed independently for every held-out pair.

The aggregate value is reported as:

```text
Unweighted Mean ± Sample Standard Deviation
```

Each LOGRSO fold receives equal weight, regardless of test-set size.

The mean fold AUC should not be confused with AUC computed from pooled image-level predictions.

## 5. Main Evaluation Results

The following results are reported in the revised manuscript.

**Table I: Comparison with State-of-the-Art Approaches**

| Approach | Accuracy (%) | TPR (%) | FPR (%) | AUC (%) |
|---|---|---|---|---|
| UFID | 69.37 ± 7.69 | 68.46 ± 8.92 | 29.71 ± 6.47 | 73.75 ± 7.15 |
| ZED | 71.56 ± 6.93 | 69.86 ± 8.12 | 26.74 ± 5.81 | 76.01 ± 6.48 |
| AEROBLADE | 73.03 ± 6.25 | 70.11 ± 7.64 | 24.06 ± 5.13 | 78.21 ± 5.89 |
| AIDE | 73.69 ± 5.81 | 68.91 ± 7.14 | 21.54 ± 4.91 | 74.95 ± 5.62 |
| LOTA | 75.10 ± 8.12 | 91.83 ± 6.40 | 41.63 ± 9.88 | 79.69 ± 7.60 |
| VIBAIGC | 80.01 ± 5.13 | 79.37 ± 6.80 | 19.34 ± 4.25 | 85.15 ± 4.75 |
| **FakeImageScan** | **89.43 ± 2.39** | **91.31 ± 4.19** | **12.46 ± 1.47** | **94.90 ± 2.04** |

## 6. External FLUX.1 / Flickr2K Evaluation

We additionally evaluate FakeImageScan and the six baselines on an external benchmark consisting of:

- 1,000 authentic photographs from Flickr2K.
- 1,000 synthetic images generated using FLUX.1 [dev].

The synthetic images are generated using:

```text
Generator: FLUX.1 [dev]
Scheduler: FlowMatchEulerDiscreteScheduler
Inference Steps: 50
Guidance Scale: 3.5
Generation Resolution: 1024 × 1024
```

Both authentic and synthetic images are resized to 512 × 512 pixels for the common evaluation preprocessing.

No external test images are used for classifier training, adaptation, or threshold recalibration.

### 6.1 FakeImageScan External Evaluation Files

```text
Flickr_Flux_FakeimageScan/
├── Training_pairs/
│   └── FLUX1_Flickr_training.xlsx
└── Testing_pairs/
    └── FLUX1_Flickr_testing.xlsx
```

The training workbook contains 6,000 records, and the external testing workbook contains 2,000 records.

### 6.2 External Baseline Evaluation Files

```text
Flickr_Flux_Baselines/
├── AEROBLADE.xlsx
├── AIDE.xlsx
├── LOTA.xlsx
├── UFID.xlsx
├── VIBAIGC.xlsx
└── ZED.xlsx
```

Each baseline workbook contains 2,000 image-level prediction records.

The continuous score columns are:

| Baseline | Score Column |
|---|---|
| UFID | `UFID_Score` |
| ZED | `ZED_Score` |
| AEROBLADE | `AEROBLADE_Score` |
| AIDE | `aide_score` |
| LOTA | `Lota_score` |
| VIBAIGC | `VIBAIGC_Score` |

### 6.3 External Evaluation Results

| Approach | Accuracy (%) | TPR (%) | FPR (%) | AUC (%) |
|---|---:|---:|---:|---:|
| UFID | 67.20 | 62.10 | 27.70 | 68.50 |
| ZED | 71.95 | 70.10 | 26.20 | 76.73 |
| AEROBLADE | 73.90 | 70.60 | 22.80 | 79.11 |
| AIDE | 69.95 | 67.10 | 27.20 | 73.90 |
| LOTA | 74.05 | 89.90 | 41.80 | 79.13 |
| VIBAIGC | 79.05 | 78.60 | 20.50 | 85.11 |
| **FakeImageScan** | **90.10** | **92.10** | **11.90** | **94.21** |

These values correspond to the external zero-shot evaluation reported in Table III of the manuscript.

## 7. Robustness Evaluation

We evaluate FakeImageScan under four common image degradations and two surrogate-transfer FGSM perturbation settings.

The perturbation experiments preserve the original training configuration and evaluate the detector on altered test images.

### 7.1 Dataset Structure

```text
Perturbation/
├── Training_Pairs/
│   ├── 01_StyleGAN2_+_FFHQ.xlsx
│   ├── 02_SDXL_+_MS-COCO.xlsx
│   ├── 03_DALL-E_+_LAION.xlsx
│   ├── 04_BigGAN_+_ImageNet.xlsx
│   ├── 05_Stable_Diffusion_+_RAISE.xlsx
│   ├── 06_DiT_+_ImageNet.xlsx
│   └── 07_DeepFloyd-IF_+_LSUN.xlsx
│
└── Testing_Pairs/
    ├── BLUR_SIGMA1_5/
    ├── FGSM_EPS2/
    ├── FGSM_EPS4/
    ├── JPEG_Q70/
    ├── NOISE_SIGMA10/
    └── RESIZE_0_5/
```

Each testing condition contains seven fold-specific Excel workbooks.

### 7.2 Perturbation Settings

| Perturbation | Setting |
|---|---|
| JPEG Compression | Q = 70 |
| Resizing | 0.5× |
| Gaussian Blur | σ = 1.5 |
| Gaussian Noise | σ = 10 |
| Surrogate-Transfer FGSM | ε = 2/255 |
| Surrogate-Transfer FGSM | ε = 4/255 |

The FGSM perturbations are generated using an external differentiable ResNet-50 surrogate model and transferred to FakeImageScan.

These experiments represent surrogate-transfer stress tests, not white-box attacks against the complete FakeImageScan pipeline.

### 7.3 Robustness Evaluation Results

| Perturbation | Accuracy (%) | TPR (%) | FPR (%) | AUC (%) |
|---|---:|---:|---:|---:|
| Clean | 89.43 | 91.31 | 12.46 | 94.90 |
| JPEG (Q = 70) | 88.27 | 90.51 | 13.97 | 94.14 |
| Resize (0.5×) | 87.34 | 90.31 | 15.63 | 93.46 |
| Gaussian Blur (σ = 1.5) | 86.14 | 89.26 | 16.97 | 92.68 |
| Gaussian Noise (σ = 10) | 84.51 | 88.34 | 19.31 | 91.42 |
| FGSM (ε = 2/255) | 82.61 | 85.71 | 20.49 | 89.86 |
| FGSM (ε = 4/255) | 80.00 | 85.17 | 25.17 | 88.45 |

## 8. Python Evaluation Scripts

The released archive contains Excel workbooks for evaluation.

Python evaluation scripts should be added to reproduce the classifier predictions and reported metrics.

A suggested organization is:

```text
Evaluation/
├── scripts/
│   ├── evaluate_fakeimagescan.py
│   ├── evaluate_baselines.py
│   ├── evaluate_flux_flickr.py
│   └── evaluate_perturbations.py
│
├── requirements.txt
└── README.md
```

Once these scripts are included, they should document the exact input arguments, preprocessing procedure, classifier configuration, baseline score interpretation, and output files.

Example commands, subject to the actual implementation:

### FakeImageScan

```bash
python scripts/evaluate_fakeimagescan.py \
    --data-dir FakeimageScan
```

### Baselines

```bash
python scripts/evaluate_baselines.py \
    --data-dir Baselines
```

### External FLUX.1 / Flickr2K

```bash
python scripts/evaluate_flux_flickr.py \
    --data-dir .
```

### Robustness Evaluation

```bash
python scripts/evaluate_perturbations.py \
    --data-dir Perturbation
```

**Note:** These commands illustrate the intended evaluation workflow. They require the corresponding Python implementations and command-line arguments to be added before execution.

## 9. Reproducibility Notes

The provided evaluation workbooks support inspection of the data and reproduction of downstream classifier and metric calculations.

To reproduce the experiments consistently:

1. Use the predefined LOGRSO training and testing pairs.
2. Train FakeImageScan independently for each held-out fold.
3. Apply preprocessing fitted from training data to the corresponding test data.
4. Use the same ground-truth labels and held-out test partitions for all approaches.
5. Preserve baseline-specific score definitions and fixed operating thresholds.
6. Calculate AUC from continuous prediction scores.
7. Report the unweighted mean and sample standard deviation across the seven LOGRSO folds.
8. For perturbation evaluation, retain the pristine training configuration and evaluate on perturbed test data.
9. Do not use the external FLUX.1/Flickr2K test samples for classifier fitting or threshold recalibration.

The Excel files contain extracted features and prediction scores. Reproducing the complete image-level feature-extraction pipeline additionally requires the corresponding pretrained models, checkpoints, and original image inputs.

## 10. Citation

If you use this evaluation dataset or the FakeImageScan framework, please cite:

**Beyond Visual Artifacts: Detecting AI-Generated Images via Model Affinity and Task Difficulty**

Publication metadata and a BibTeX entry will be added when available.

## 11. License

Please refer to the repository license and the original licenses of the datasets and baseline implementations.

The respective authors retain ownership of their original methods, pretrained models, and datasets.
