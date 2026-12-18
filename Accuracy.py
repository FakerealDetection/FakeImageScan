import argparse
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage
from skimage.metrics import structural_similarity

IMAGE_SIZE = 512
CROP_SIZE = 162
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rgb_8bit(path: Path) -> np.ndarray:
    """Read an 8-bit, three-channel color image without silent conversion."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit image, got {img.dtype}: {path}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel RGB color image (no alpha), got shape {img.shape}: {path}"
        )
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} preprocessed image; "
            f"got {img.shape[1]}x{img.shape[0]}: {path}"
        )
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def center_crop(image: np.ndarray) -> np.ndarray:
    """Return exactly 162x162 pixels centered in a 512x512 image."""
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Unexpected image shape: {image.shape}")
    y0 = (IMAGE_SIZE - CROP_SIZE) // 2
    x0 = (IMAGE_SIZE - CROP_SIZE) // 2
    return image[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE, :]


def calculate_ssim(original_rgb: np.ndarray, completed_rgb: np.ndarray) -> float:
    """Compute paper-configured SSIM on corresponding center RGB crops."""
    original_crop = center_crop(original_rgb)
    completed_crop = center_crop(completed_rgb)
    # These settings reproduce the stated Wang-style configuration.
    # The Gaussian window size is derived from sigma by scikit-image.
    value = structural_similarity(
        original_crop,
        completed_crop,
        data_range=255,
        channel_axis=-1,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("SSIM returned a nonfinite value")
    return value


def run(original_dir: Path, completed_dir: Path, output_dir: Path) -> int:
    for folder, label in ((original_dir, "original_dir"), (completed_dir, "completed_dir")):
        if not folder.is_dir():
            raise NotADirectoryError(f"{label} does not exist or is not a directory: {folder}")

    output_dir.mkdir(parents=True, exist_ok=True)
    original_files = sorted(
        (p for p in original_dir.iterdir()
         if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: p.name.casefold(),
    )
    if not original_files:
        raise ValueError(f"No supported image files found directly in {original_dir}")

    print(f"Found {len(original_files)} original image(s)")
    print(f"Image shape: {IMAGE_SIZE}x{IMAGE_SIZE}, central crop: {CROP_SIZE}x{CROP_SIZE}")
    print("SSIM: Gaussian=True, sigma=1.5, sample covariance=False, data_range=255, RGB")

    records = []
    started = time.perf_counter()
    for index, original_path in enumerate(original_files, 1):
        completed_path = completed_dir / original_path.name
        record = {
            "Image": original_path.name,
            "SSIM": np.nan,
            "Status": "",
            "Error": "",
            "Original_SHA256": "",
            "Completed_SHA256": "",
        }

        if not completed_path.is_file():
            record["Status"] = "missing_completed"
            record["Error"] = f"No matching completed image: {completed_path.name}"
        else:
            try:
                original_rgb = load_rgb_8bit(original_path)
                completed_rgb = load_rgb_8bit(completed_path)
                # Same size and channel count have both been strictly enforced.
                score = calculate_ssim(original_rgb, completed_rgb)
                record["SSIM"] = score
                record["Original_SHA256"] = sha256_file(original_path)
                record["Completed_SHA256"] = sha256_file(completed_path)
                record["Status"] = "ok"
            except Exception as exc:
                record["Status"] = "error"
                record["Error"] = str(exc)

        records.append(record)
        if record["Status"] == "ok":
            print(f"[{index}/{len(original_files)}] {original_path.name}: {record['SSIM']:.6f}")
        else:
            print(f"[{index}/{len(original_files)}] {original_path.name}: "
                  f"{record['Status']} | {record['Error']}", file=sys.stderr)

    results = pd.DataFrame(records)
    successful = results.loc[results["Status"] == "ok", "SSIM"]
    success_count = int(successful.count())
    failure_count = len(results) - success_count

    protocol = pd.DataFrame([
        ("input_type", "Original and reconstructed 8-bit, 3-channel color images"),
        ("color_order", "RGB (converted from cv2.imread BGR)"),
        ("image_size", f"{IMAGE_SIZE}x{IMAGE_SIZE}; must be preprocessed before evaluation"),
        ("measurement_region", f"Centered {CROP_SIZE}x{CROP_SIZE} crop"),
        ("crop_area_fraction", (CROP_SIZE ** 2) / (IMAGE_SIZE ** 2)),
        ("ssim_function", "skimage.metrics.structural_similarity"),
        ("gaussian_weights", True),
        ("sigma", 1.5),
        ("use_sample_covariance", False),
        ("data_range", 255),
        ("channel_axis", -1),
        ("skimage_version", skimage.__version__),
        ("opencv_version", cv2.__version__),
        ("num_original_images", len(results)),
        ("num_successful_pairs", success_count),
        ("num_missing_or_errors", failure_count),
        ("mean_ssim_successful", float(successful.mean()) if success_count else np.nan),
        ("elapsed_seconds", round(time.perf_counter() - started, 3)),
        ("matching_policy", "Exact filename in original_dir and completed_dir; nonrecursive"),
        ("note", "Crop SSIM, not full-image SSIM on zero-masked arrays"),
    ], columns=["Setting", "Value"])

    out_file = output_dir / "SSIM_results.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="SSIM_results", index=False)
        protocol.to_excel(writer, sheet_name="Protocol", index=False)

    print("\nSummary")
    print(f"Images attempted : {len(results)}")
    print(f"Valid pairs      : {success_count}")
    print(f"Missing/errors   : {failure_count}")
    print(f"Average SSIM     : {successful.mean():.6f}" if success_count else "Average SSIM     : N/A")
    print(f"Saved            : {out_file}")
    print(f"Elapsed time     : {time.perf_counter() - started:.2f}s")
    if failure_count:
        print("WARNING: Check Status/Error columns; some rows have no valid SSIM.", file=sys.stderr)
        return 2
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calculate reproducible FakeImageScan SSIM on 162x162 central RGB crops."
    )
    parser.add_argument("--original_dir", required=True, type=Path,
                        help="Directory containing preprocessed 512x512 original images")
    parser.add_argument("--completed_dir", required=True, type=Path,
                        help="Directory containing matching 512x512 inpainting outputs")
    parser.add_argument("--output_dir", required=True, type=Path,
                        help="Directory for SSIM_results.xlsx")
    args = parser.parse_args()
    try:
        return run(args.original_dir, args.completed_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
