# FakeImageScan: Evaluation and Baseline Reproduction

This directory contains the evaluation scripts and per-image score files used to assess **FakeImageScan** and six comparison methods in the study **“Beyond Visual Artifacts: Detecting AI-Generated Images via Model Affinity and Task Difficulty.”**

The purpose of this repository section is to make the reported evaluation protocol, per-fold predictions, and performance calculations transparent and reproducible. **Excel score files are evaluation outputs, not the original image datasets.** Original images and pretrained model weights may need to be obtained separately, subject to their respective licenses.

> **Repository note:** The filenames and command-line arguments below are a suggested layout. Replace `evaluate.py`, `calculate_metrics.py`, and example options with the actual names and interfaces of the scripts you upload. Do not treat the example commands as tested until they are matched to your code.

## 1. Evaluation directory structure

```text
Evaluation/
├── README.md
├── requirements.txt                  # Dependencies for evaluation/metric aggregation
├── datasets/
│   └── README.md                     # Dataset access and construction instructions
├── FakeImageScan/
│   ├── evaluate.py                    # FakeImageScan evaluation script (example name)
│   └── scores/
│       ├── LOGRSO_scores.xlsx         # Per-image scores and labels, organized by fold
│       └── FLUX_Flickr2K_scores.xlsx  # External benchmark scores and labels
├── Baselines/
│   ├── UFID/
│   │   ├── evaluate.py
│   │   └── scores/
│   │       ├── LOGRSO_scores.xlsx
│   │       └── FLUX_Flickr2K_scores.xlsx
│   ├── ZED/
│   │   ├── evaluate.py
│   │   └── scores/
│   │       ├── LOGRSO_scores.xlsx
│   │       └── FLUX_Flickr2K_scores.xlsx
│   ├── AEROBLADE/
│   │   ├── evaluate.py
│   │   └── scores/
│   │       ├── LOGRSO_scores.xlsx
│   │       └── FLUX_Flickr2K_scores.xlsx
│   ├── AIDE/
│   │   ├── evaluate.py
│   │   └── scores/
│   │       ├── LOGRSO_scores.xlsx
│   │       └── FLUX_Flickr2K_scores.xlsx
│   ├── LOTA/
│   │   ├── evaluate.py
│   │   └── scores/
│   │       ├── LOGRSO_scores.xlsx
│   │       └── FLUX_Flickr2K_scores.xlsx
│   └── VIBAIGC/
│       ├── evaluate.py
│       └── scores/
│           ├── LOGRSO_scores.xlsx
│           └── FLUX_Flickr2K_scores.xlsx
└── metrics/
    ├── calculate_metrics.py          # Example: metrics from per-image score files
    └── results/                      # Optional generated evaluation tables
```

## 2. Methods

| Method | Evaluation folder |
|---|---|
| FakeImageScan (proposed) | `FakeImageScan/` |
| Universal Fake Image Detection (UFID) | `Baselines/UFID/` |
| ZED | `Baselines/ZED/` |
| AEROBLADE | `Baselines/AEROBLADE/` |
| AIDE | `Baselines/AIDE/` |
| LOTA | `Baselines/LOTA/` |
| VIBAIGC | `Baselines/VIBAIGC/` |

## 3. Primary evaluation: seven-fold LOGRSO

The primary benchmark follows **Leave-One-Generator-and-Real-Source-Out (LOGRSO)** evaluation. In each fold, FakeImageScan is trained independently with the held-out synthetic generator and authentic-image source excluded from its training partition. The released pretrained baseline models are evaluated on the same held-out test images using their respective inference procedures, without retraining those released models.

| Fold | Held-out generator | Held-out authentic source | Synthetic test images | Authentic test images |
|---|---|---|---:|---:|
| 1 | StyleGAN2 | FFHQ | 500 | 500 |
| 2 | SDXL | MS-COCO | 500 | 500 |
| 3 | DALL·E | LAION | 500 | 500 |
| 4 | BigGAN | ImageNet | 250 | 250 |
| 5 | Stable Diffusion | RAISE | 500 | 500 |
| 6 | DiT | ImageNet | 250 | 250 |
| 7 | DeepFloyd-IF | LSUN | 500 | 500 |
| **Total** | | | **3,000** | **3,000** |

The two ImageNet-associated folds use disjoint sets of authentic test images. Authentic ImageNet images are excluded from training in both folds; the *other* ImageNet-associated synthetic generator remains eligible for the training partition.

All methods receive the same test images standardized to **512 × 512 pixels**, with method-specific additional preprocessing as required. For each fold, Accuracy, true-positive rate (TPR), false-positive rate (FPR), and area under the ROC curve (AUC) are computed independently. The main results are reported as the **unweighted mean ± sample standard deviation across the seven folds**, not pooled image-level metrics. AUC is calculated from continuous scores and ground-truth labels.

## 4. External zero-shot evaluation: FLUX.1/Flickr2K

The external evaluation contains **1,000 authentic Flickr2K photographs** and **1,000 FLUX.1 [dev] synthetic images**. The generated images use captions associated with the selected photographs, the `FlowMatchEulerDiscreteScheduler`, **50 inference steps**, **guidance scale 3.5**, and **1024 × 1024** generation resolution. The selected authentic images originally exceed 512 × 512 pixels; both classes are resized to **512 × 512** before feature extraction.

All methods are evaluated on the same 2,000 external images **without retraining, adaptation, or threshold recalibration**. The external benchmark is distinct from the primary seven-fold LOGRSO benchmark.

## 5. Software setup

Use the Python version and software dependencies required by each uploaded implementation. Depending on the baseline, separate environments may be necessary.

```bash
# Example only: use your actual dependency file(s)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

Record the Python, PyTorch, model-library, and CUDA versions used for each implementation in its folder. Download any required pretrained weights according to that method's instructions.

## 6. Running the evaluations

**The following are command templates.** Replace script names, input paths, flags, and model-weight paths with the commands accepted by your uploaded scripts.

### 6.1 FakeImageScan

```bash
python FakeImageScan/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output FakeImageScan/scores/LOGRSO_scores.xlsx

python FakeImageScan/evaluate.py \
  --dataset /path/to/flux_flickr2k_dataset \
  --output FakeImageScan/scores/FLUX_Flickr2K_scores.xlsx
```

### 6.2 Baseline 1: UFID

```bash
python Baselines/UFID/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/UFID/scores/LOGRSO_scores.xlsx
```

### 6.3 Baseline 2: ZED

```bash
python Baselines/ZED/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/ZED/scores/LOGRSO_scores.xlsx
```

### 6.4 Baseline 3: AEROBLADE

```bash
python Baselines/AEROBLADE/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/AEROBLADE/scores/LOGRSO_scores.xlsx
```

### 6.5 Baseline 4: AIDE

```bash
python Baselines/AIDE/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/AIDE/scores/LOGRSO_scores.xlsx
```

### 6.6 Baseline 5: LOTA

```bash
python Baselines/LOTA/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/LOTA/scores/LOGRSO_scores.xlsx
```

### 6.7 Baseline 6: VIBAIGC

```bash
python Baselines/VIBAIGC/evaluate.py \
  --dataset /path/to/logrso_dataset \
  --output Baselines/VIBAIGC/scores/LOGRSO_scores.xlsx
```

To evaluate any baseline on FLUX.1/Flickr2K, pass the external dataset path and save its output to the corresponding `FLUX_Flickr2K_scores.xlsx` file, **using the actual CLI of that baseline**.

## 7. Score-file format

Each Excel workbook should store **image-level** outputs and preserve sufficient information to independently recalculate the reported metrics. A suggested sheet named `predictions` has these fields:

| Column | Meaning |
|---|---|
| `fold_id` | LOGRSO fold identifier (1–7); use `external` for FLUX.1/Flickr2K |
| `image_id` | Unique, non-sensitive test-image identifier |
| `generator` | Image-generation source, or `real` |
| `real_source` | Authentic-image source for the held-out pair |
| `y_true` | Ground-truth class: 1 = synthetic, 0 = authentic |
| `score` | Continuous detection score **oriented so higher = more synthetic** |
| `y_pred` | Predicted binary class at the documented operating threshold |

If your existing workbooks use different column names or multiple worksheets, document their exact schema in the relevant method folder; do not silently relabel or rescale saved scores. Preserve the score direction and decision threshold for reproducibility. Image-level files should not contain private local file-system paths or credentials.

### Metric definitions

For each test fold or external benchmark:

- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN) × 100`
- **TPR:** `TP / (TP + FN) × 100`
- **FPR:** `FP / (FP + TN) × 100`
- **AUC:** `roc_auc_score(y_true, score) × 100` (higher scores must indicate the synthetic class)

Aggregate the seven LOGRSO fold-level values using arithmetic mean and **sample standard deviation** (`ddof=1`). Never compute the primary Table I values by pooling all 6,000 test observations. The externally evaluated FLUX.1/Flickr2K benchmark is a single balanced 2,000-image evaluation, not a seven-fold mean.

## 8. Reference results

### Table I: Seven-fold LOGRSO mean ± sample SD (%)

| Method | Accuracy | TPR | FPR | AUC |
|---|---:|---:|---:|---:|
| UFID | 69.37 ± 7.69 | 68.46 ± 8.92 | 29.71 ± 6.47 | 73.75 ± 7.15 |
| ZED | 71.56 ± 6.93 | 69.86 ± 8.12 | 26.74 ± 5.81 | 76.01 ± 6.48 |
| AEROBLADE | 73.03 ± 6.25 | 70.11 ± 7.64 | 24.06 ± 5.13 | 78.21 ± 5.89 |
| AIDE | 73.69 ± 5.81 | 68.91 ± 7.14 | 21.54 ± 4.91 | 74.95 ± 5.62 |
| LOTA | 75.10 ± 8.12 | 91.83 ± 6.40 | 41.63 ± 9.88 | 79.69 ± 7.60 |
| VIBAIGC | 80.01 ± 5.13 | 79.37 ± 6.80 | 19.34 ± 4.25 | 85.15 ± 4.75 |
| **FakeImageScan** | **89.43 ± 2.39** | **91.31 ± 4.19** | **12.46 ± 1.47** | **94.90 ± 2.04** |

### Table III: External FLUX.1/Flickr2K results (%)

| Method | Accuracy | TPR | FPR | AUC |
|---|---:|---:|---:|---:|
| UFID | 67.20 | 62.10 | 27.70 | 68.50 |
| ZED | 71.95 | 70.10 | 26.20 | 76.73 |
| AEROBLADE | 73.90 | 70.60 | 22.80 | 79.11 |
| AIDE | 69.95 | 67.10 | 27.20 | 73.90 |
| LOTA | 74.05 | 89.90 | 41.80 | 79.13 |
| VIBAIGC | 79.05 | 78.60 | 20.50 | 85.11 |
| **FakeImageScan** | **90.10** | **92.10** | **11.90** | **94.21** |

The tables above reproduce the **reported manuscript values** and should be verified against the uploaded score files before declaring the repository a complete reproduction package.

## 9. Reproducibility notes

1. Use the same held-out image identifiers and labels for all seven methods.
2. Preserve the ImageNet source exclusions and disjoint ImageNet test subsets described above.
3. Record each method's pretrained weight version, preprocessing, score orientation, and decision threshold.
4. Fit FakeImageScan's learned classifier separately on each LOGRSO training partition; never train on its corresponding held-out test partition.
5. Report AUC from continuous scores rather than binary decisions.
6. Keep per-fold scores available so readers can reproduce means, standard deviations, and comparisons.
7. If releasing only Excel prediction files rather than original image datasets, describe the original dataset acquisition and selection process separately.

## 10. Citation

If this repository supports your research, please cite the accompanying paper:

> *Beyond Visual Artifacts: Detecting AI-Generated Images via Model Affinity and Task Difficulty.*

Add the final publication citation and BibTeX entry when available.

## 11. License and third-party acknowledgements

The repository's own license should be stated explicitly. Source images, third-party baseline implementations, and pretrained model weights remain subject to their respective original licenses and citation requirements. Do not upload third-party models or images without checking their redistribution terms.
