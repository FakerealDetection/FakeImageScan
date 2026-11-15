from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_SIZE = 512
CENTER_FRACTION = 0.10       # Area fraction of the centered square Omega
LOCAL_PATCH_SIZE = 16        # SReC-compatible patch containing the 3x3 context
LOCAL_MASK_FILL = 127        # Neutral fill outside the observed 3x3 neighborhood
LAMBDA = 0.5
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_image(path: Path, image_size: int) -> np.ndarray:
    """Read RGB uint8 and resize to the configured square size if necessary."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.uint8).copy()
    expected = (image_size, image_size, 3)
    if array.shape != expected:
        raise ValueError(f"Expected RGB image shape {expected}, got {array.shape}")
    return array


def load_srec(checkpoint_path: Path, device: torch.device, args):
    """Load the official caoscott/SReC Compressor and its checkpoint."""
    try:
        from src import configs, network
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import SReC. Run this script from the root of the official "
            "caoscott/SReC repository."
        ) from exc

    configs.n_feats = args.n_feats
    configs.resblocks = args.resblocks
    configs.scale = args.scale
    configs.K = args.K
    configs.log_likelihood = False
    configs.collect_probs = True

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            str(checkpoint_path), map_location="cpu", weights_only=True
        )
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch version does not support weights_only=True. "
            "Upgrade PyTorch before loading the checkpoint."
        ) from exc

    if not isinstance(checkpoint, dict) or "nets" not in checkpoint:
        raise ValueError("Expected an official SReC checkpoint containing 'nets'.")

    model = network.Compressor()
    model.nets.load_state_dict(checkpoint["nets"], strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    if not hasattr(model, "loss_fn"):
        raise RuntimeError("The SReC model does not expose the expected loss_fn.")
    return model


def pixel_index(row: int, col: int) -> int:
    """SReC 2x2 order: 0=(even,even), 1=(even,odd), 2=(odd,even), 3=(odd,odd)."""
    return (row % 2) * 2 + (col % 2)


def select_coordinates(
    image_size: int, center_fraction: float, max_locations: int = 0
) -> List[Tuple[int, int]]:
    """Create Omega from a centered square; center_fraction denotes area."""
    if not 0.0 < center_fraction <= 1.0:
        raise ValueError("center_fraction must be in (0,1].")
    side = max(1, min(image_size, int(round(image_size * math.sqrt(center_fraction)))))
    start = (image_size - side) // 2
    stop = start + side
    coords = []
    for row in range(start, stop):
        for col in range(start, stop):
            # A complete 3x3 neighborhood must fit inside the image.
            if row < 1 or col < 1 or row >= image_size - 1 or col >= image_size - 1:
                continue
            # SReC supplies explicit mixture distributions for indices 0, 1, 2.
            # Index 3 is the deterministic residual in the official decoder.
            if pixel_index(row, col) != 3:
                coords.append((row, col))
    if max_locations > 0 and len(coords) > max_locations:
        ids = np.linspace(0, len(coords) - 1, num=max_locations, dtype=int)
        coords = [coords[int(i)] for i in ids]
    if not coords:
        raise ValueError("No locations selected; increase center_fraction or image_size.")
    return coords


def group_coordinates(coords: Sequence[Tuple[int, int]]):
    groups = {0: [], 1: [], 2: []}
    for out_idx, (row, col) in enumerate(coords):
        idx = pixel_index(row, col)
        if idx == 3:
            raise ValueError("SReC index 3 has no explicit mixture distribution.")
        groups[idx].append((out_idx, row, col))
    return groups


def find_mixture(bits, scale: int, idx: int):
    """For scale=3, select the finest decoder mixtures eval/2_0, eval/2_1, eval/2_2."""
    expected = f"{scale - 1}_{idx}"
    found = [
        mixture for (_targets, mixture, _other) in bits.probs
        if mixture is not None
        and mixture.name.rsplit("/", 1)[-1] == expected
        and mixture.pixel_index == idx
    ]
    if len(found) != 1:
        available = [
            (m.name, m.pixel_index)
            for (_targets, m, _other) in bits.probs if m is not None
        ]
        raise RuntimeError(
            f"Expected one SReC mixture '{expected}', found {len(found)}. "
            f"Available mixtures: {available}"
        )
    return found[0]


def gather_mixture_parameters(probs, batch_idx, rows, cols):
    if probs.ndim != 4:
        raise RuntimeError(f"Expected [B,C,H,W] mixture tensor, got {tuple(probs.shape)}")
    height, width = probs.shape[-2:]
    if (torch.any(rows < 0) or torch.any(cols < 0)
            or torch.any(rows >= height) or torch.any(cols >= width)):
        raise IndexError(f"Requested mixture position is outside {height}x{width}.")
    selected = probs[batch_idx, :, rows, cols]
    if selected.ndim != 2:
        raise RuntimeError(f"Unexpected gathered tensor shape: {tuple(selected.shape)}")
    return selected.unsqueeze(-1).unsqueeze(-1).contiguous()


def rgb_probability(model, targets, mixture_parameters):
    """Joint discrete RGB PMF from SReC's per-channel negative log-likelihoods."""
    if targets.ndim != 4 or tuple(targets.shape[1:]) != (3, 1, 1):
        raise ValueError(f"Expected RGB targets [B,3,1,1], got {tuple(targets.shape)}")
    channel_nll = model.loss_fn(targets, mixture_parameters)
    if channel_nll.shape != targets.shape:
        raise RuntimeError(f"Unexpected SReC loss shape: {tuple(channel_nll.shape)}")
    joint_nll = channel_nll.sum(dim=1).reshape(-1).to(torch.float64)
    pmf = torch.exp(-joint_nll)
    if not torch.isfinite(pmf).all():
        raise ValueError("SReC returned a non-finite RGB probability.")
    if torch.any(pmf < -1e-10) or torch.any(pmf > 1.000001):
        raise ValueError("SReC RGB probability is outside [0,1].")
    return pmf.clamp(0.0, 1.0)


@torch.inference_mode()
def calculate_global_probabilities(model, image, coords, device, scale):
    """Use the full image as the global contextual input to SReC."""
    x = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device=device, dtype=torch.float32)
    bits = model(x)
    output = np.full(len(coords), np.nan, dtype=np.float64)

    for idx, items in group_coordinates(coords).items():
        if not items:
            continue
        mixture = find_mixture(bits, scale, idx)
        rows = torch.tensor([r // 2 for _, r, _ in items], dtype=torch.long, device=device)
        cols = torch.tensor([c // 2 for _, _, c in items], dtype=torch.long, device=device)
        batch_idx = torch.zeros(len(items), dtype=torch.long, device=device)
        params = gather_mixture_parameters(mixture.probs, batch_idx, rows, cols)
        rgb = np.stack([image[r, c, :] for _, r, c in items], axis=0)
        targets = torch.as_tensor(rgb, dtype=torch.float32, device=device).view(-1, 3, 1, 1)
        values = rgb_probability(model, targets, params).cpu().numpy()
        for (out_idx, _r, _c), value in zip(items, values):
            output[out_idx] = float(value)

    if not np.isfinite(output).all():
        raise RuntimeError("Some global probabilities were not calculated.")
    return output


def make_local_patches(image, coords, patch_size: int, mask_fill: int):
    """Place a target-hidden 3x3 neighborhood in a neutral-filled SReC patch."""
    center = patch_size // 2
    patches = torch.full((len(coords), 3, patch_size, patch_size),
                         float(mask_fill), dtype=torch.float32)
    for i, (row, col) in enumerate(coords):
        target_row = center + (row % 2)
        target_col = center + (col % 2)
        neighborhood = image[row - 1:row + 2, col - 1:col + 2, :].copy()
        if neighborhood.shape != (3, 3, 3):
            raise ValueError(f"Invalid 3x3 neighborhood at ({row},{col}).")
        # Mask the target itself; preserve the surrounding eight pixels.
        neighborhood[1, 1, :] = np.uint8(mask_fill)
        patches[i, :, target_row - 1:target_row + 2,
                target_col - 1:target_col + 2] = (
            torch.from_numpy(neighborhood).permute(2, 0, 1).float()
        )
    return patches


@torch.inference_mode()
def calculate_local_probabilities(model, image, coords, device, args):
    """Use the target-hidden 3x3 neighborhood as the local SReC observation context."""
    output = np.full(len(coords), np.nan, dtype=np.float64)
    center = args.local_patch_size // 2

    for idx, items in group_coordinates(coords).items():
        if not items:
            continue
        for start in range(0, len(items), args.local_batch_size):
            subset = items[start:start + args.local_batch_size]
            subset_coords = [(r, c) for _, r, c in subset]
            patches = make_local_patches(
                image, subset_coords, args.local_patch_size, args.mask_fill
            ).to(device)
            bits = model(patches)
            mixture = find_mixture(bits, args.scale, idx)

            target_rows = torch.tensor(
                [center + (r % 2) for _, r, _ in subset],
                dtype=torch.long, device=device
            )
            target_cols = torch.tensor(
                [center + (c % 2) for _, _, c in subset],
                dtype=torch.long, device=device
            )
            map_rows, map_cols = target_rows // 2, target_cols // 2
            batch_idx = torch.arange(len(subset), dtype=torch.long, device=device)
            params = gather_mixture_parameters(
                mixture.probs, batch_idx, map_rows, map_cols
            )
            rgb = np.stack([image[r, c, :] for _, r, c in subset], axis=0)
            targets = torch.as_tensor(rgb, dtype=torch.float32, device=device).view(-1, 3, 1, 1)
            values = rgb_probability(model, targets, params).cpu().numpy()
            for (out_idx, _r, _c), value in zip(subset, values):
                output[out_idx] = float(value)

    if not np.isfinite(output).all():
        raise RuntimeError("Some local probabilities were not calculated.")
    return output


def calculate_naturalness(global_p, local_p, lmbda: float):
    """Apply the paper's weighted global/local probability and mean equations."""
    if len(global_p) == 0 or len(global_p) != len(local_p):
        raise ValueError("Global/local probability arrays must be nonempty and equal length.")
    if not np.isfinite(global_p).all() or not np.isfinite(local_p).all():
        raise ValueError("Global/local probabilities contain non-finite values.")
    if (np.any(global_p < 0) or np.any(global_p > 1)
            or np.any(local_p < 0) or np.any(local_p > 1)):
        raise ValueError("Global/local probabilities must be within [0,1].")
    p_lambda = lmbda * global_p + (1.0 - lmbda) * local_p
    naturalness = float(np.mean(p_lambda))
    if not 0.0 <= naturalness <= 1.0:
        raise ValueError(f"Naturalness outside [0,1]: {naturalness}")
    return naturalness, float(np.mean(global_p)), float(np.mean(local_p))


def discover_images(input_dir: Path, recursive: bool = True):
    input_dir = input_dir.expanduser().resolve(strict=True)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {input_dir}")
    iterator = input_dir.rglob("*") if recursive else input_dir.glob("*")
    paths = [p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    paths.sort(key=lambda p: p.relative_to(input_dir).as_posix().casefold())
    if not paths:
        raise ValueError(f"No supported images found in {input_dir}")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract FakeImageScan Naturalness using frozen SReC global and local context."
    )
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--load", type=Path, required=True,
                        help="Official pretrained SReC checkpoint (.pth)")
    parser.add_argument("--output_csv", type=Path, required=True)
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--non_recursive", action="store_true")
    parser.add_argument("--lmbda", type=float, default=LAMBDA)
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--center_fraction", type=float, default=CENTER_FRACTION,
                        help="Area fraction of the centered square defining Omega")
    parser.add_argument("--max_locations", type=int, default=0,
                        help="0 evaluates all selected locations; positive values subsample Omega")
    parser.add_argument("--local_patch_size", type=int, default=LOCAL_PATCH_SIZE)
    parser.add_argument("--local_batch_size", type=int, default=16)
    parser.add_argument("--mask_fill", type=int, default=LOCAL_MASK_FILL)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--resblocks", type=int, default=3)
    parser.add_argument("--n_feats", type=int, default=64)
    parser.add_argument("--K", type=int, default=10)
    args = parser.parse_args()

    if not 0.0 <= args.lmbda <= 1.0:
        parser.error("--lmbda must be in [0,1].")
    if not 0.0 < args.center_fraction <= 1.0:
        parser.error("--center_fraction must be in (0,1].")
    if args.scale < 1 or args.image_size < 8 or args.image_size % (2 ** args.scale):
        parser.error("image_size must be >=8 and divisible by 2**scale.")
    if (args.local_patch_size < 2 ** args.scale
            or args.local_patch_size % (2 ** args.scale)
            or args.local_patch_size % 4):
        parser.error("local_patch_size must be divisible by 2**scale and by 4.")
    if args.local_batch_size <= 0 or args.max_locations < 0:
        parser.error("local_batch_size must be positive; max_locations cannot be negative.")
    if not 0 <= args.mask_fill <= 255:
        parser.error("mask_fill must be in [0,255].")
    if args.gpu_id is not None:
        if not torch.cuda.is_available():
            parser.error("--gpu_id requires CUDA.")
        if args.gpu_id < 0 or args.gpu_id >= torch.cuda.device_count():
            parser.error(f"Invalid GPU ID: {args.gpu_id}")

    if torch.cuda.is_available():
        device = (torch.device(f"cuda:{args.gpu_id}") if args.gpu_id is not None
                  else torch.device("cuda"))
    else:
        if args.gpu_id is not None:
            parser.error("CUDA is unavailable; omit --gpu_id to use CPU.")
        device = torch.device("cpu")

    input_dir = args.input_dir.expanduser().resolve(strict=True)
    checkpoint_path = args.load.expanduser().resolve(strict=True)
    output_path = args.output_csv.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths = discover_images(input_dir, recursive=not args.non_recursive)
    coords = select_coordinates(args.image_size, args.center_fraction, args.max_locations)
    counts = {i: sum(pixel_index(r, c) == i for r, c in coords) for i in (0, 1, 2)}

    print("=" * 68)
    print("FAKEIMAGESCAN NATURALNESS FEATURE EXTRACTION")
    print("=" * 68)
    print(f"Images found         : {len(image_paths)}")
    print(f"Device               : {device}")
    print(f"Image size           : {args.image_size}x{args.image_size}")
    print(f"Center area fraction : {args.center_fraction}")
    print(f"Evaluated locations  : {len(coords)}")
    print(f"SReC pixel indices   : {counts}")
    print(f"Lambda               : {args.lmbda}")
    print(f"Finest decoder scale : {args.scale - 1}")
    print(f"Local patch size     : {args.local_patch_size}")
    print(f"Local mask fill      : {args.mask_fill}")
    print("=" * 68)

    model = load_srec(checkpoint_path, device, args)
    checkpoint_hash = sha256_file(checkpoint_path)

    columns = [
        "Image", "Image_Name", "Naturalness", "Naturalness_raw",
        "Naturalness_norm_0_1", "P_global_mean", "P_local_mean",
        "N_locations", "N_pixel_index_0", "N_pixel_index_1", "N_pixel_index_2",
        "Lambda", "Image_Size", "Center_Fraction", "SReC_Scale",
        "Finest_Decoder_Scale", "Local_Patch_Size", "Mask_Fill",
        "Local_Method", "Image_SHA256", "Checkpoint_SHA256", "Status", "Error"
    ]

    started = time.perf_counter()
    successes = failures = 0

    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()

        for number, path in enumerate(image_paths, 1):
            record = {
                "Image": path.relative_to(input_dir).as_posix(),
                "Image_Name": path.name,
                "Naturalness": "", "Naturalness_raw": "",
                "Naturalness_norm_0_1": "", "P_global_mean": "",
                "P_local_mean": "", "N_locations": len(coords),
                "N_pixel_index_0": counts[0], "N_pixel_index_1": counts[1],
                "N_pixel_index_2": counts[2], "Lambda": args.lmbda,
                "Image_Size": args.image_size, "Center_Fraction": args.center_fraction,
                "SReC_Scale": args.scale, "Finest_Decoder_Scale": args.scale - 1,
                "Local_Patch_Size": args.local_patch_size, "Mask_Fill": args.mask_fill,
                "Local_Method": "target_hidden_masked_3x3_context",
                "Image_SHA256": "", "Checkpoint_SHA256": checkpoint_hash,
                "Status": "", "Error": ""
            }

            try:
                image = read_image(path, args.image_size)
                p_global = calculate_global_probabilities(
                    model, image, coords, device, args.scale
                )
                p_local = calculate_local_probabilities(
                    model, image, coords, device, args
                )
                score, global_mean, local_mean = calculate_naturalness(
                    p_global, p_local, args.lmbda
                )

                record["Naturalness"] = score
                record["Naturalness_raw"] = score
                # Same value: the weighted probability mean is already in [0,1].
                record["Naturalness_norm_0_1"] = score
                record["P_global_mean"] = global_mean
                record["P_local_mean"] = local_mean
                record["Image_SHA256"] = sha256_file(path)
                record["Status"] = "ok"
                successes += 1

                print(
                    f"[{number}/{len(image_paths)}] {path.name}: "
                    f"Naturalness={score:.8f} "
                    f"(global={global_mean:.8g}, local={local_mean:.8g})"
                )
            except Exception as exc:
                record["Status"] = "error"
                record["Error"] = f"{type(exc).__name__}: {exc}"
                failures += 1
                print(
                    f"[{number}/{len(image_paths)}] {path.name}: "
                    f"ERROR - {record['Error']}",
                    file=sys.stderr
                )

            writer.writerow(record)
            stream.flush()

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 68)
    print("NATURALNESS EXTRACTION SUMMARY")
    print("=" * 68)
    print(f"Images attempted : {len(image_paths)}")
    print(f"Successful       : {successes}")
    print(f"Failed           : {failures}")
    print(f"Output CSV       : {output_path}")
    print(f"Elapsed time     : {elapsed:.2f} seconds")
    print("Naturalness, Naturalness_raw, and Naturalness_norm_0_1 are identical.")

    if failures:
        print("Check the Status and Error columns before using this feature sheet.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
