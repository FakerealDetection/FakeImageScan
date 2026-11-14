from __future__ import annotations
import argparse
import csv
import hashlib
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image


def load_srec(path: Path, device: torch.device, args):
    try:
        from src import configs, network
    except ImportError as exc:
        raise RuntimeError(
            "Run inside official caoscott/SReC root so 'src.network' is importable"
        ) from exc

    configs.n_feats = args.n_feats
    configs.resblocks = args.resblocks
    configs.scale = args.scale
    configs.K = args.K
    configs.log_likelihood = False   # Do not calculate/store full-image NLL
    configs.collect_probs = True     # Capture actual per-pixel mixture params

    if not path.is_file():
        raise FileNotFoundError(f"Missing pretrained SReC checkpoint: {path}")
    # Use only user-trusted checkpoints; weights_only avoids general pickle loading.
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "nets" not in checkpoint:
        raise ValueError("Expected official SReC checkpoint containing 'nets'")

    model = network.Compressor()
    model.nets.load_state_dict(checkpoint["nets"], strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    print(f"Loaded official frozen SReC model from {path}")
    return model


def read_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        out = np.asarray(im, dtype=np.uint8).copy()
    return out


def selected_coordinates(size: int, frac: float, max_locations: int = 0) -> List[Tuple[int,int]]:
    """Even/even coordinates within central square; exclude 1-pixel border."""
    side = max(3, min(size, int(round(size * math.sqrt(frac)))))
    start = (size - side) // 2
    stop = start + side
    first = max(2, start + (start % 2))
    last_exclusive = min(size-1, stop)
    coords = [(r, c) for r in range(first, last_exclusive, 2)
                     for c in range(first, last_exclusive, 2)]
    if max_locations > 0 and len(coords) > max_locations:
        idx = np.linspace(0, len(coords)-1, max_locations, dtype=int)
        coords = [coords[int(i)] for i in idx]
    if not coords:
        raise ValueError("No evaluated coordinates; increase image_size or center_fraction")
    return coords


def require_finest_first_mixture(bits):
    """Return true SReC mixture distribution for the first 2x2 pixel (0,0)."""
    found = [lm_params for (_targets, lm_params, _other) in bits.probs
             if lm_params is not None
             and lm_params.name.endswith("/0_0")
             and lm_params.pixel_index == 0]
    if len(found) != 1:
        raise RuntimeError(
            f"Expected exactly one finest-scale SReC /0_0 mixture; found {len(found)}. "
            "Check SReC version and collect_probs settings."
        )
    return found[0]


def probability_of_rgb(model, rgb: torch.Tensor, mixture_logits: torch.Tensor) -> torch.Tensor:
    """RGB joint pmf, [B], from true SReC discretized logistic mixture.

    rgb:          [B,3,1,1] in 0..255
    mixture_logits:[B,4*3*K,1,1] (official SReC rgb-scale mixture)
    """
    if mixture_logits.ndim != 4 or rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected [B, channels, 1, 1] logits and RGB tensors")
    nll_channels = model.loss_fn(rgb, mixture_logits)  # [B,3,1,1]
    if nll_channels.shape != rgb.shape:
        raise RuntimeError(f"Unexpected likelihood output {nll_channels.shape}")
    # Sum RGB negative log-probabilities, not RGB mean.
    p = torch.exp(-nll_channels.sum(dim=1).flatten())
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite SReC pixel likelihood")
    if torch.any(p < -1e-6) or torch.any(p > 1.000001):
        raise ValueError("SReC pixel probability mass outside [0,1]")
    return p.clamp_(0.0, 1.0)


@torch.inference_mode()
def global_pixel_probabilities(model, img: np.ndarray,
                               coords: List[Tuple[int,int]], device: torch.device) -> np.ndarray:
    """Evaluate global pmfs at evenly aligned finest-scale pixel sites."""
    x = torch.from_numpy(img.copy()).permute(2,0,1).unsqueeze(0).float().to(device)
    bits = model(x)
    distribution = require_finest_first_mixture(bits)

    rows = torch.tensor([r // 2 for r, _ in coords], dtype=torch.long, device=device)
    cols = torch.tensor([c // 2 for _, c in coords], dtype=torch.long, device=device)
    # [1,D,M] -> [M,D,1,1]; sample only evaluated pixels (not full loss map).
    logits = distribution.probs[0, :, rows, cols].transpose(0,1).unsqueeze(-1).unsqueeze(-1)
    targets = x[0, :, rows * 2, cols * 2].transpose(0,1).unsqueeze(-1).unsqueeze(-1)
    pmf = probability_of_rgb(model, targets, logits)
    return pmf.detach().cpu().numpy().astype(np.float64)


def make_masked_local_batch(img: np.ndarray, coords: List[Tuple[int,int]],
                            patch_size: int, fill: float) -> torch.Tensor:
    """Fixed 3x3 observed neighborhood, center hidden; all else neutral.

    A 16x16 patch is used only to meet SReC's multi-scale divisibility and
    provide room for the center location. It does NOT make the observed
    neighborhood wider than 3x3.
    """
    center = patch_size // 2
    batch = torch.full((len(coords),3,patch_size,patch_size), fill,
                       dtype=torch.float32)
    for i, (row, col) in enumerate(coords):
        neighbors = img[row-1:row+2, col-1:col+2, :].copy()
        if neighbors.shape != (3,3,3):
            raise ValueError(f"Invalid local neighborhood at ({row},{col})")
        neighbors[1,1,:] = np.uint8(round(fill))  # prevent target-label leakage
        batch[i,:,center-1:center+2,center-1:center+2] = (
            torch.from_numpy(neighbors).permute(2,0,1).float()
        )
    return batch


@torch.inference_mode()
def local_pixel_probabilities_experimental(model, img: np.ndarray,
                                           coords: List[Tuple[int,int]],
                                           device: torch.device, args) -> np.ndarray:
    """SReC masked-context proxy, NOT genuine p(x|3x3) under SReC."""
    patch_size = args.local_patch_size
    center = patch_size // 2
    result = np.empty(len(coords), dtype=np.float64)
    for start in range(0,len(coords),args.local_batch_size):
        subset = coords[start:start+args.local_batch_size]
        patch = make_masked_local_batch(img, subset, patch_size, args.mask_fill).to(device)
        bits = model(patch)
        distribution = require_finest_first_mixture(bits)
        # target (center, center) corresponds to first 2x2 site since center even
        logits = distribution.probs[:, :, center//2:center//2+1,
                                           center//2:center//2+1]
        pixels = torch.from_numpy(np.array([img[r,c,:] for r,c in subset], dtype=np.uint8))
        pixels = pixels.to(device=device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
        pmf = probability_of_rgb(model, pixels, logits)
        result[start:start+len(subset)] = pmf.detach().cpu().numpy()
    return result


def naturalness_value(pg: np.ndarray, pl: np.ndarray, lam: float) -> float:
    if len(pg) == 0 or len(pg) != len(pl):
        raise ValueError("Must have equal-length, nonempty global and local scores")
    if not np.isfinite(pg).all() or not np.isfinite(pl).all():
        raise ValueError("Probabilities must be finite")
    if not np.all((pg >= 0) & (pg <= 1)) or not np.all((pl >= 0) & (pl <= 1)):
        raise ValueError("Probabilities must be in [0,1]")
    val = float(np.mean(lam * pg + (1 - lam) * pl))
    assert 0 <= val <= 1
    return val


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})


def discover_images(root: Path, recursive: bool = True) -> List[Path]:
    """Return stable, deduplicated original-image paths from a directory."""
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"--input_dir is not a directory: {root}")
    iterator = root.rglob("*") if recursive else root.glob("*")
    paths = [p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    paths.sort(key=lambda p: p.relative_to(root).as_posix())
    if not paths:
        suffixes = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(f"No supported images in {root}. Supported extensions: {suffixes}")
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_dir", type=Path, required=True,
                   help="Directory containing original images (searches subfolders by default)")
    p.add_argument("--load", required=True, help="Matching official SReC .pth checkpoint")
    p.add_argument("--output_csv", required=True)
    p.add_argument("--gpu_id", type=int, default=None,
                   help="GPU number, e.g. 0 (omit to use CUDA automatically if available)")
    p.add_argument("--non_recursive", action="store_true",
                   help="Read only files directly in --input_dir")
    p.add_argument("--lmbda", type=float, default=0.5)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--center_fraction", type=float, default=0.10)
    p.add_argument("--local_patch_size", type=int, default=16)
    p.add_argument("--local_batch_size", type=int, default=16)
    p.add_argument("--mask_fill", type=float, default=127.0)
    p.add_argument("--max_locations", type=int, default=0,
                   help="0 means all aligned central coordinates; positive limits the number")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--resblocks", type=int, default=3)
    p.add_argument("--n_feats", type=int, default=64)
    p.add_argument("--K", type=int, default=10)
    args = p.parse_args()

    if not 0.0 <= args.lmbda <= 1.0:
        p.error("--lmbda must be in [0,1]")
    if not 0.0 < args.center_fraction <= 1.0:
        p.error("--center_fraction must be in (0,1]")
    if args.image_size < 8 or args.image_size % (2 ** args.scale):
        p.error("--image_size must be >=8 and divisible by 2**scale")
    if args.local_patch_size < (2**args.scale) or args.local_patch_size % (2**args.scale):
        p.error("--local_patch_size must be >= 2**scale and divisible by it")
    if args.local_patch_size % 2 or (args.local_patch_size//2) % 2:
        p.error("--local_patch_size must be a multiple of four for first-pixel alignment")
    if args.local_batch_size <= 0 or args.max_locations < 0:
        p.error("Batch size must be positive; max_locations cannot be negative")
    if not 0 <= args.mask_fill <= 255 or args.mask_fill != round(args.mask_fill):
        p.error("--mask_fill must be an integer in [0,255]")
    if args.gpu_id is not None and not torch.cuda.is_available():
        p.error("--gpu_id requires CUDA")
    device = (torch.device(f"cuda:{args.gpu_id}") if args.gpu_id is not None
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    input_root = args.input_dir.expanduser().resolve(strict=True)
    paths = discover_images(input_root, recursive=not args.non_recursive)

    coords = selected_coordinates(args.image_size, args.center_fraction, args.max_locations)
    print(f"Found {len(paths)} images in {input_root} (recursive={not args.non_recursive})")
    print(f"Evaluating {len(coords)} aligned central sites per image on device={device}.")
    print(f"Settings: lambda={args.lmbda}, size={args.image_size}, "
          f"center_fraction={args.center_fraction}, batch={args.local_batch_size}")
    print("NOTICE: local probability is an experimental masked-context proxy, ")
    print("NOT a validated SReC p(pixel|3x3) conditional.")
    model = load_srec(Path(args.load), device, args)

    output = Path(args.output_csv).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = hashlib.sha256(Path(args.load).read_bytes()).hexdigest()
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Image Path", "Relative_Path", "Image_Name",
            "Naturalness_raw", "Naturalness_norm_0_1",
            "P_global_mean", "P_local_mean", "N_locations", "Lambda",
            "Image_Size", "Center_Fraction", "Local_method",
            "Image_SHA256", "Checkpoint_SHA256",
        ])
        for i,path in enumerate(paths, 1):
            img = read_image(path, args.image_size)
            global_pmfs = global_pixel_probabilities(model, img, coords, device)
            local_pmfs = local_pixel_probabilities_experimental(model, img, coords, device, args)
            n = naturalness_value(global_pmfs, local_pmfs, args.lmbda)
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            writer.writerow([
                str(path), path.relative_to(input_root).as_posix(), path.name,
                n, n, float(global_pmfs.mean()), float(local_pmfs.mean()),
                len(coords), args.lmbda, args.image_size, args.center_fraction,
                "masked_3x3_experimental", checksum, checkpoint_sha256,
            ])
            f.flush()
            print(f"[{i}/{len(paths)}] {path.name}: N={n:.8f} "
                  f"(global={global_pmfs.mean():.7g}, local={local_pmfs.mean():.7g})")
    print(f"Saved {output}")
    print("Do not claim strict paper-method reproduction without validating local conditioning.")


if __name__ == "__main__":
    main()
