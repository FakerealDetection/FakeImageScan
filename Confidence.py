
import argparse
import hashlib
import json
import random
import platform
from pathlib import Path
from collections.abc import Mapping

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
    """Calculate SHA-256 hash for reproducibility."""

    sha = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


# ============================================================
# 3. EXTRACT CHECKPOINT WEIGHTS
# ============================================================

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Checkpoint must contain a model state_dict."
        )

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]

    else:
        state = checkpoint

    if not isinstance(state, Mapping) or not state:
        raise ValueError("Invalid or empty state_dict.")

    state = dict(state)

    if not all(
        isinstance(k, str) and torch.is_tensor(v)
        for k, v in state.items()
    ):
        raise ValueError(
            "State_dict must contain parameter tensors."
        )

    # Remove DataParallel prefixes if present
    if all(k.startswith("module.") for k in state):
        state = {
            k[len("module."):]: v
            for k, v in state.items()
        }

    # Require decoder parameters
    if not any(
        k.startswith("decoder.")
        for k in state
    ):
        raise ValueError(
            "Checkpoint does not contain PSPNet decoder weights."
        )

    # Require segmentation head parameters
    if not any(
        k.startswith("segmentation_head.")
        for k in state
    ):
        raise ValueError(
            "Checkpoint does not contain segmentation-head weights."
        )

    return state


# ============================================================
# 4. LOAD FULLY TRAINED PSPNET
# ============================================================

def load_pspnet(
    checkpoint_path,
    device,
    encoder_name="resnet34",
    encoder_depth=3,
    psp_out_channels=512,
    classes=21
):

    print("\nLoading PSPNet model...")

    # Build the exact architecture expected by the checkpoint
    model = smp.PSPNet(
        encoder_name=encoder_name,
        encoder_weights=None,
        encoder_depth=encoder_depth,
        psp_out_channels=psp_out_channels,
        in_channels=3,
        classes=classes,
        activation=None,
        upsampling=2 ** encoder_depth
    )

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    state_dict = extract_state_dict(checkpoint)

    # Strict loading: all model weights must match
    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)
    model.eval()

    checkpoint_hash = sha256_file(checkpoint_path)

    print("PSPNet checkpoint loaded successfully.")
    print("Decoder and segmentation-head parameters loaded.")
    print("Checkpoint SHA-256:", checkpoint_hash)

    return model, checkpoint_hash


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(
    image_path,
    image_size=512,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
):

    # Read image
    img_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if img_bgr is None:
        raise ValueError(
            f"Cannot load image: {image_path}"
        )

    # Standardized image size
    img_bgr = cv2.resize(
        img_bgr,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR
    )

    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Convert to [0,1]
    image = img_rgb.astype(np.float32) / 255.0

    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    # Normalize according to checkpoint training procedure
    image = (image - mean) / std

    # HWC -> CHW
    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.ascontiguousarray(image)

    tensor = torch.from_numpy(image).unsqueeze(0)

    return tensor


# ============================================================
# 6. COMPUTE PSPNET SEGMENTATION CONFIDENCE
# ============================================================

@torch.inference_mode()
def compute_pspnet_confidence(
    model,
    image_path,
    device,
    image_size=512,
    classes=21,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
):

    x = preprocess_image(
        image_path,
        image_size=image_size,
        mean=mean,
        std=std
    ).to(device)

    # Forward pass
    output = model(x)

    if isinstance(output, (tuple, list)):
        logits = output[0]
    else:
        logits = output

    expected_shape = (
        1,
        classes,
        image_size,
        image_size
    )

    if tuple(logits.shape) != expected_shape:
        raise ValueError(
            f"Unexpected output shape: {tuple(logits.shape)}. "
            f"Expected: {expected_shape}"
        )

    if not torch.isfinite(logits).all().item():
        raise ValueError(
            "PSPNet produced non-finite logits."
        )

    # Convert segmentation logits to class probabilities
    probs = torch.softmax(
        logits,
        dim=1
    )

    # Maximum probability at each pixel
    max_prob = probs.max(
        dim=1
    ).values

    # Image-level segmentation confidence
    confidence = float(
        max_prob.mean().item()
    )

    if not np.isfinite(confidence):
        raise ValueError(
            "Invalid confidence value."
        )

    if not (0.0 <= confidence <= 1.0):
        raise ValueError(
            "Confidence outside [0,1]."
        )

    return confidence


# ============================================================
# 7. COLLECT IMAGES
# ============================================================

def collect_images(input_dir):

    root = Path(input_dir)

    paths = sorted(
        [
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.relative_to(root).as_posix().lower()
    )

    return paths


# ============================================================
# 8. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Reproducible PSPNet confidence extraction "
            "for FakeImageScan"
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
        "--checkpoint",
        required=True,
        type=Path,
        help="Complete trained PSPNet checkpoint"
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"]
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--encoder_name",
        default="resnet34"
    )

    parser.add_argument(
        "--encoder_depth",
        type=int,
        default=3
    )

    parser.add_argument(
        "--psp_out_channels",
        type=int,
        default=512
    )

    parser.add_argument(
        "--classes",
        type=int,
        default=21
    )

    parser.add_argument(
        "--mean",
        type=float,
        nargs=3,
        default=IMAGENET_MEAN
    )

    parser.add_argument(
        "--std",
        type=float,
        nargs=3,
        default=IMAGENET_STD
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if not args.input_dir.is_dir():
        parser.error(
            f"Input directory not found: {args.input_dir}"
        )

    if args.image_size <= 0:
        parser.error("image_size must be positive")

    if args.image_size % (2 ** args.encoder_depth) != 0:
        parser.error(
            "image_size must be divisible by "
            "2**encoder_depth"
        )

    if args.classes <= 1:
        parser.error("classes must be greater than 1")

    if any(s <= 0 for s in args.std):
        parser.error("std values must be positive")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    set_seed(args.seed)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    print("Device:", device)

    # --------------------------------------------------------
    # Load PSPNet
    # --------------------------------------------------------

    model, checkpoint_hash = load_pspnet(
        checkpoint_path=args.checkpoint,
        device=device,
        encoder_name=args.encoder_name,
        encoder_depth=args.encoder_depth,
        psp_out_channels=args.psp_out_channels,
        classes=args.classes
    )

    # --------------------------------------------------------
    # Collect images
    # --------------------------------------------------------

    image_paths = collect_images(
        args.input_dir
    )

    print("Total images:", len(image_paths))

    if len(image_paths) == 0:
        raise ValueError(
            "No supported images found."
        )

    root = args.input_dir.resolve()

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    rows = []
    failures = 0

    for image_path in tqdm(
        image_paths,
        desc="Extracting PSPNet confidence"
    ):

        relative_path = (
            image_path.relative_to(root).as_posix()
        )

        row = {
            "image_name": image_path.name,
            "relative_path": relative_path,
            "image_sha256": sha256_file(image_path),
            "confidence": np.nan,
            "error": ""
        }

        try:

            conf = compute_pspnet_confidence(
                model=model,
                image_path=image_path,
                device=device,
                image_size=args.image_size,
                classes=args.classes,
                mean=args.mean,
                std=args.std
            )

            row["confidence"] = conf

        except Exception as e:

            failures += 1
            row["error"] = (
                f"{type(e).__name__}: {e}"
            )

        rows.append(row)

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    args.output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(rows)

    df.to_csv(
        args.output_csv,
        index=False,
        float_format="%.12f"
    )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {
        "model": "PSPNet",
        "implementation": "segmentation_models_pytorch",
        "encoder": args.encoder_name,
        "encoder_depth": args.encoder_depth,
        "psp_out_channels": args.psp_out_channels,
        "classes": args.classes,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "image_size": args.image_size,
        "resize_interpolation": "cv2.INTER_LINEAR",
        "mean": list(args.mean),
        "std": list(args.std),
        "seed": args.seed,
        "device": str(device),
        "total_images": len(df),
        "successful_images": len(df) - failures,
        "failed_images": failures,
        "feature_column": "confidence",
        "feature_definition": (
            "mean of maximum softmax class probability "
            "across image pixels"
        ),
        "dataset_minmax_normalization": False,
        "torch_version": torch.__version__,
        "smp_version": getattr(
            smp, "__version__", "unknown"
        ),
        "opencv_version": cv2.__version__,
        "python_version": platform.python_version()
    }

    metadata_path = (
        args.output_csv.with_suffix(".metadata.json")
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            default=str
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PSPNET CONFIDENCE EXTRACTION COMPLETED")
    print("=" * 70)

    print("Total images:", len(df))
    print("Successful:", len(df) - failures)
    print("Failed:", failures)

    print("\nOutput CSV:")
    print(args.output_csv)

    print("\nMetadata:")
    print(metadata_path)

    if len(df) - failures > 0:

        valid = df["confidence"].dropna()

        print("\nConfidence statistics:")
        print("Mean:", valid.mean())
        print("SD:", valid.std())
        print("Minimum:", valid.min())
        print("Maximum:", valid.max())

    if failures:
        raise RuntimeError(
            f"{failures} images failed. "
            "Review the error column before using this dataset."
        )


if __name__ == "__main__":
    main()
