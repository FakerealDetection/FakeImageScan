from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import cv2
import mmseg
import numpy as np
import pandas as pd
import torch
from mmseg.apis import init_model, inference_model
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pspnet(config_path: Path, checkpoint_path: Path, device: str):
    """Load the supplied pretrained PSPNet and freeze it for inference."""
    if not config_path.is_file():
        raise FileNotFoundError(f"PSPNet config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"PSPNet checkpoint not found: {checkpoint_path}")

    model = init_model(str(config_path), str(checkpoint_path), device=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    decode_head = getattr(model, "decode_head", None)
    if decode_head is None:
        raise RuntimeError(
            "The loaded model has no decode_head. Verify that the config is for PSPNet."
        )
    num_classes = getattr(decode_head, "num_classes", None)
    if num_classes is None or int(num_classes) < 2:
        raise ValueError("Could not determine a valid class count from the decode head.")

    num_classes = int(num_classes)
    print("Pretrained PSPNet loaded successfully.")
    print(f"Number of segmentation classes: {num_classes}")
    print(f"Device: {device}")
    print("Evaluation mode: enabled; parameter updates: disabled")
    return model, num_classes


@torch.inference_mode()
def compute_pspnet_confidence(
    model,
    image_path: Path,
    image_size: int,
    num_classes: int,
) -> float:
    """Compute S(I) = mean_i(max_c softmax(logits)[c,i]) over all pixels."""
    # MMSegmentation's standard NumPy-image inference interface expects BGR.
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a three-channel image: {image_path}")

    # Fixed extraction resize. The model's own test pipeline handles
    # normalization, channel conversion, padding, and other preprocessing.
    image = cv2.resize(
        image, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )

    result = inference_model(model, image)
    if not hasattr(result, "seg_logits") or result.seg_logits is None:
        raise RuntimeError("MMSegmentation did not return segmentation logits.")

    logits = result.seg_logits.data  # expected [C, H, W]
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [C,H,W], got {tuple(logits.shape)}")
    if logits.shape[0] != num_classes:
        raise ValueError(
            f"Config declares {num_classes} classes, but output has {logits.shape[0]}."
        )
    if tuple(logits.shape[1:]) != (image_size, image_size):
        raise ValueError(
            f"Unexpected logits spatial shape {tuple(logits.shape[1:])}; "
            f"expected {(image_size, image_size)}."
        )
    if not torch.isfinite(logits).all().item():
        raise ValueError("PSPNet produced non-finite segmentation logits.")

    # Softmax over semantic classes, then select the maximum class
    # probability at each pixel and average over all N image pixels.
    probabilities = torch.softmax(logits.to(dtype=torch.float64), dim=0)
    if not torch.isfinite(probabilities).all().item():
        raise ValueError("PSPNet produced non-finite class probabilities.")
    max_probability_per_pixel = probabilities.max(dim=0).values
    confidence = max_probability_per_pixel.mean(dtype=torch.float64).item()

    if not np.isfinite(confidence) or not (1.0 / num_classes - 1e-12) <= confidence <= 1.0:
        raise ValueError(f"Invalid confidence value: {confidence}")
    return confidence


def collect_images(input_dir: Path):
    root = input_dir.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")
    paths = [
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    paths.sort(key=lambda p: p.relative_to(root).as_posix().casefold())
    if not paths:
        raise ValueError(f"No supported images found in {root}")
    return root, paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract PSPNet segmentation confidence for FakeImageScan."
    )
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.image_size <= 0:
        parser.error("--image_size must be positive.")

    root, image_paths = collect_images(args.input_dir)
    config_path = args.config.expanduser().resolve(strict=True)
    checkpoint_path = args.checkpoint.expanduser().resolve(strict=True)
    output_csv = args.output_csv.expanduser().resolve()
    metadata_path = output_csv.with_suffix(".metadata.json")
    if output_csv.exists() or metadata_path.exists():
        parser.error("Output or metadata already exists. Choose a new output filename to preserve previous results.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA was requested, but it is unavailable.")
        device = "cuda:0"
    else:
        device = "cpu"

    set_seed(args.seed)
    model, num_classes = load_pspnet(config_path, checkpoint_path, device)
    config_hash = sha256_file(config_path)
    checkpoint_hash = sha256_file(checkpoint_path)

    print(f"Images found: {len(image_paths)}")
    print(f"Input size: {args.image_size}x{args.image_size}")
    print("Feature: mean maximum softmax probability over all pixels")
    print("Dataset-level min-max normalization: disabled")
    print("Confidence softmax and aggregation dtype: float64")
    print("New extraction run; historical output provenance is not asserted.")

    rows = []
    for image_path in tqdm(image_paths, desc="PSPNet confidence"):
        row = {
            "image_name": image_path.name,
            "relative_path": image_path.relative_to(root).as_posix(),
            "image_sha256": "",
            "confidence": np.nan,
            "num_classes": num_classes,
            "num_pixels": args.image_size * args.image_size,
            "error": "",
        }
        try:
            row["image_sha256"] = sha256_file(image_path)
            row["confidence"] = compute_pspnet_confidence(
                model=model,
                image_path=image_path,
                image_size=args.image_size,
                num_classes=num_classes,
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_csv, index=False, float_format="%.12f", mode="x")

    successful = int(dataframe["confidence"].notna().sum())
    failed = int(dataframe["confidence"].isna().sum())
    metadata = {
        "model": "PSPNet",
        "implementation": "MMSegmentation",
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_training_dataset": "Not asserted; verify from checkpoint provenance.",
        "num_classes": num_classes,
        "image_size": args.image_size,
        "resize_interpolation": "cv2.INTER_LINEAR",
        "input_color_order": "BGR",
        "preprocessing": "MMSegmentation configuration test pipeline",
        "feature_name": "segmentation_confidence",
        "feature_definition": "Mean over all image pixels of the maximum class softmax probability.",
        "mathematical_definition": "S(I) = (1/N) * sum_i max_c softmax(logits)[c,i]",
        "aggregation": "Mean over all N pixels",
        "extractor_revision": "prospective_float64",
        "softmax_dtype": "torch.float64",
        "aggregation_dtype": "torch.float64",
        "model_forward_precision": "Unchanged from loaded model and inference configuration",
        "csv_float_format": "%.12f",
        "extractor_sha256": sha256_file(Path(__file__).resolve()),
        "historical_output_provenance": "Not asserted by this revision.",
        "dataset_minmax_normalization": False,
        "model_evaluation_mode": True,
        "model_parameters_frozen": True,
        "seed": args.seed,
        "device": device,
        "total_images": len(dataframe),
        "successful_images": successful,
        "failed_images": failed,
        "torch_version": str(torch.__version__),
        "mmseg_version": str(mmseg.__version__),
        "opencv_version": str(cv2.__version__),
        "numpy_version": str(np.__version__),
        "pandas_version": str(pd.__version__),
        "python_version": platform.python_version(),
    }
    with metadata_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)

    print("\n" + "=" * 60)
    print("PSPNET CONFIDENCE EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Total images: {len(dataframe)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    if successful:
        scores = dataframe["confidence"].dropna()
        print(f"Mean confidence: {scores.mean():.8f}")
        print(f"Minimum confidence: {scores.min():.8f}")
        print(f"Maximum confidence: {scores.max():.8f}")
    print(f"Saved CSV: {output_csv}")
    print(f"Saved metadata: {metadata_path}")

    if failed:
        print("Some images failed. Review the CSV error column.", file=sys.stderr)
        return 2
    print("All images processed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
