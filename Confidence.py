
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import mmseg
from mmseg.apis import init_model, inference_model
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 3. LOAD FULLY PRETRAINED PSPNET
# ============================================================

def load_pspnet(config_path, checkpoint_path, device):

    if not config_path.is_file():
        raise FileNotFoundError(
            f"PSPNet config not found: {config_path}"
        )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PSPNet checkpoint not found: {checkpoint_path}"
        )

    # Load pretrained ResNet50 + PSPNet segmentation weights
    model = init_model(
        str(config_path),
        str(checkpoint_path),
        device=device
    )

    model.eval()

    # Pascal VOC has 21 classes
    if model.decode_head.num_classes != 21:
        raise ValueError(
            "Expected a 21-class Pascal VOC PSPNet. "
            f"Found {model.decode_head.num_classes} classes."
        )

    return model


# ============================================================
# 4. EXTRACT PSPNET CONFIDENCE
# ============================================================

@torch.inference_mode()
def compute_pspnet_confidence(
    model,
    image_path,
    image_size=512
):

    # Load BGR image
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read image")

    # Resize to standardized image size
    image = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR
    )

    # MMSegmentation handles its own preprocessing:
    # color conversion, normalization, padding, etc.
    result = inference_model(model, image)

    if not hasattr(result, "seg_logits"):
        raise ValueError(
            "Model did not return segmentation logits"
        )

    # Segmentation logits: [21, H, W]
    logits = result.seg_logits.data

    if logits.ndim != 3 or logits.shape[0] != 21:
        raise ValueError(
            f"Unexpected logits shape: {tuple(logits.shape)}"
        )

    if tuple(logits.shape[1:]) != (
        image_size, image_size
    ):
        raise ValueError(
            f"Unexpected spatial shape: {tuple(logits.shape)}"
        )

    if not torch.isfinite(logits).all().item():
        raise ValueError("Non-finite segmentation logits")

    # Softmax across segmentation classes
    probabilities = torch.softmax(
        logits.float(),
        dim=0
    )

    # Maximum probability for each pixel
    max_probabilities = probabilities.max(
        dim=0
    ).values

    # Mean confidence across all pixels
    confidence = float(
        max_probabilities.mean().item()
    )

    if not np.isfinite(confidence):
        raise ValueError("Non-finite confidence")

    if not (0.0 <= confidence <= 1.0):
        raise ValueError(
            "Confidence outside expected [0,1] range"
        )

    return confidence


# ============================================================
# 5. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "PSPNet confidence feature extraction "
            "using MMSegmentation"
        )
    )

    parser.add_argument(
        "--input_dir",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--output_csv",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--config",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    root = args.input_dir.resolve()

    if not root.is_dir():
        parser.error(
            f"Input directory not found: {root}"
        )

    if args.image_size <= 0:
        parser.error("Invalid image size")

    # Select device
    if args.device == "auto":
        device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )
    elif args.device == "cuda":
        device = "cuda:0"
    else:
        device = "cpu"

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")

    set_seed(args.seed)

    # --------------------------------------------------------
    # Load pretrained PSPNet
    # --------------------------------------------------------

    model = load_pspnet(
        args.config.resolve(),
        args.checkpoint.resolve(),
        device
    )

    print("PSPNet loaded successfully")
    print("Device:", device)

    # --------------------------------------------------------
    # Collect images recursively
    # --------------------------------------------------------

    image_paths = sorted(
        [
            p for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: (
            p.relative_to(root).as_posix().lower()
        )
    )

    if not image_paths:
        raise ValueError("No images found")

    print("Total images:", len(image_paths))

    # --------------------------------------------------------
    # Extract confidence
    # --------------------------------------------------------

    rows = []

    for image_path in tqdm(
        image_paths,
        desc="PSPNet confidence"
    ):

        row = {
            "image_name": image_path.name,
            "relative_path": (
                image_path.relative_to(root).as_posix()
            ),
            "image_sha256": "",
            "confidence": np.nan,
            "error": ""
        }

        try:
            row["image_sha256"] = sha256_file(
                image_path
            )

            row["confidence"] = compute_pspnet_confidence(
                model,
                image_path,
                image_size=args.image_size
            )

        except Exception as e:
            row["error"] = (
                f"{type(e).__name__}: {e}"
            )

        rows.append(row)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_csv = args.output_csv.resolve()

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(rows)

    df.to_csv(
        output_csv,
        index=False,
        float_format="%.12f"
    )

    # --------------------------------------------------------
    # Save reproducibility metadata
    # --------------------------------------------------------

    metadata = {
        "model": "PSPNet ResNet50",
        "training_dataset": "Pascal VOC 2012 + Aug",
        "classes": 21,
        "implementation": "MMSegmentation",
        "config": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(
            args.checkpoint
        ),
        "image_size": args.image_size,
        "resize_interpolation": "cv2.INTER_LINEAR",
        "normalization": "MMSegmentation test pipeline",
        "feature": "confidence",
        "feature_definition": (
            "Mean of maximum softmax probability "
            "across all image pixels"
        ),
        "dataset_minmax_normalization": False,
        "seed": args.seed,
        "device": device,
        "total_images": len(df),
        "successful_images": int(
            df["confidence"].notna().sum()
        ),
        "failed_images": int(
            df["confidence"].isna().sum()
        ),
        "torch_version": torch.__version__,
        "mmseg_version": mmseg.__version__,
        "opencv_version": cv2.__version__,
        "python_version": platform.python_version()
    }

    metadata_path = output_csv.with_suffix(
        ".metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PSPNET CONFIDENCE EXTRACTION COMPLETED")
    print("=" * 60)

    print("Total images:", len(df))
    print(
        "Successful:",
        metadata["successful_images"]
    )
    print(
        "Failed:",
        metadata["failed_images"]
    )

    print("Saved CSV:", output_csv)
    print("Saved metadata:", metadata_path)

    if metadata["failed_images"]:
        raise RuntimeError(
            "Some images failed. "
            "Review the CSV error column."
        )


if __name__ == "__main__":
    main()
