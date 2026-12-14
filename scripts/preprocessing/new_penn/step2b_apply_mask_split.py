"""Step 2b: mask + canonicalize + split into L/R + crop/pad to (H, W, D).

Mirrors ``scripts/preprocessing/penn-preprocessed/run_new_pipeline.py`` (image
x mask, split L/R, breast-localized crop, pad to fixed shape) but adapted for
the new_penn layout:

    - masks live under ``MASK_DIR`` as ``<newaccession>.npz`` with key ``'data'``
      and have the same shape as the volumes;
    - we reuse ``get_breast_crop_transform`` from
      ``penn-preprocessed/step2b_crop_or_pad.py`` instead of duplicating it.

For each kept exam this writes::

    <OUT_ROOT>/<PatientID>_<side>/<image>.nii.gz

only for laterality rows in the keep list (default: current train splits) and
only for ``--images`` (default ``sub``; training never reads pre/post).

L/R split uses the valley between the two peaks of the mask's W-axis
pixel-count profile (smoothed). Falls back to geometric midline ``W // 2``
when two peaks cannot be found or the valley sits too close to an edge.
Use ``--lr-split midline`` to force the old geometric split.

Writes ``crop_coordinates.csv`` under the output root with per-(patient, side)
voxel ranges in the step1 ``pre.nii.gz`` space (TorchIO ``W, H, D``), so crops
can be reproduced on the preprocessed (or upstream) volumes.

Three depth-handling modes are supported:

* **slice mode (default)** — contiguous center crop/pad to ``(H, W, D)``.
  Output folder: ``final_cropped_and_masked_data`` (or ``..._d{D}`` when D != 32).
* **slab mode (``--slabs``)** — each output slice is a MIP of ``--slab_size``
  adjacent slices. Mask is applied **before** MIP. Short volumes are padded
  with zeros (``--slab_pad zero``, folder suffix ``_pad0``) or edge slabs.
  Output: ``final_cropped_and_masked_slabs_n{N}_s{S}_o{O}[_pad0]``.
* **gaussian mode (``--gauss``)** — ``--depth`` raw slices sampled from a
  Normal(center, ``--gauss_sigma``) along D via quantile ``ppf``, clipped
  away from the outer ``--gauss_edge`` fraction, then sorted so order is
  anatomical. Ties from rounding are filled from unused central indices.
  Output: ``final_cropped_and_masked_gauss_d{D}``. Sigma/edge stay in
  ``gauss_stats.csv`` and ``crop_coordinates.csv``, not the folder name.
"""

from __future__ import annotations

import argparse
import functools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchio as tio
from scipy.ndimage import gaussian_filter1d, rotate
from scipy.signal import find_peaks
from scipy.stats import norm
from tqdm import tqdm

# Reuse the robust breast-crop helper from the existing penn-preprocessed pipeline.
sys.path.append(str(Path(__file__).resolve().parents[1] / "penn-preprocessed"))
from step2b_crop_or_pad import (  # noqa: E402
    MASK_CC_MIN_FRACTION,
    _keep_largest_3d_component,
    build_crop_coordinate_record,
    crop_transform_from_bounds,
    get_breast_crop_bounds_from_mask,
)

# ---- Configurable paths and parameters --------------------------------------
OUT_ROOT_BASE = Path(r"D:\Users\arthur\Data\MST_birads4")
IN_DATA_ROOT = OUT_ROOT_BASE / "preprocessed" / "data"  # output of step2a
MASK_DIR = Path(r"\\10.156.155.77\mccarthy_lab\shared\mri_masks\breast")

# Defaults — overridable via CLI. The 32-slice default keeps the existing
# OUT_ROOT name unsuffixed for backward compatibility.
DEFAULT_TARGET_SHAPE = (224, 224, 32)
TARGET_SHAPE = DEFAULT_TARGET_SHAPE
TARGET_HEIGHT = TARGET_SHAPE[0]
OUT_ROOT = OUT_ROOT_BASE / "final_cropped_and_masked_data"

# Slab-mode defaults. Activated when SLAB_PARAMS is not None (driven by --slabs).
DEFAULT_SLAB_PARAMS = dict(num_slabs=32, slab_size=3, overlap=0, pad_mode="zero")
SLAB_PAD_MODES = ("zero", "edge")
DEFAULT_GAUSS_PARAMS = dict(sigma=20.0, edge_threshold=0.1)

IMAGE_CHOICES = ("pre", "post", "sub")
DEFAULT_IMAGES = ("sub",)

# Post-filter exam lists actually used in training (not the raw step1 mapping).
DEFAULT_KEEP_CSVS = (
    OUT_ROOT_BASE / "new_penn_datasplit_v5_noBenHR.csv",
    OUT_ROOT_BASE / "old_penn_datasplit_noNewPenn.csv",
)

MASK_KEY = "data"  # key inside the mask .npz
ROTATE_MASK_DEG = 0  # set to 90 if mask orientation differs from the volume

# Mirror step1's ROT90_K constant directly to avoid pulling step1_npz2nifti
# (and therefore torch) into worker spawn-time. If you change ROT90_K in
# step1, mirror it here.
STEP1_ROT90_K = 1

# Number of parallel workers. Each worker imports torch/torchio/scipy at
# spawn time on Windows, which is heavy; do not use Pool() (= one per core).
NUM_WORKERS = 2

# Debug: process only the first case
DEBUG_SINGLE = False


def _uid_patient_side(uid: str) -> tuple[str, str] | None:
    uid = str(uid).strip()
    for side in ("left", "right"):
        suffix = f"_{side}"
        if uid.endswith(suffix) and len(uid) > len(suffix):
            return uid[: -len(suffix)], side
    return None


def _normalize_lat(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower()
    if s in {"left", "l", "1"}:
        return "left"
    if s in {"right", "r", "2"}:
        return "right"
    return None


def load_keep_uids(csv_paths: list[Path]) -> set[str]:
    """UIDs ``<PatientID>_<left|right>`` from split or mapping CSVs."""
    keep: set[str] = set()
    for path in csv_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Keep-list CSV not found: {path}")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        n_before = len(keep)
        if "UID" in df.columns:
            for uid in df["UID"]:
                parsed = _uid_patient_side(uid)
                if parsed:
                    keep.add(f"{parsed[0]}_{parsed[1]}")
        else:
            pid_col = next((c for c in ("PatientID", "newaccession", "dummy_acc") if c in df.columns), None)
            lat_col = next((c for c in ("lat", "laterality") if c in df.columns), None)
            if pid_col is None or lat_col is None:
                raise KeyError(
                    f"{path.name} needs a UID column, or PatientID/newaccession plus lat/laterality."
                )
            for _, row in df.iterrows():
                side = _normalize_lat(row[lat_col])
                pid = str(row[pid_col]).strip()
                if side and pid:
                    keep.add(f"{pid}_{side}")
        print(f"  {path.name}: +{len(keep) - n_before} exams (running total {len(keep)})")
    return keep


def _load_mask_npz(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.asarray(np.load(path, allow_pickle=True))
        return (arr >= 0.5).astype(np.uint8)
    with np.load(path, allow_pickle=True) as npz:
        if MASK_KEY in npz.files:
            arr = np.asarray(npz[MASK_KEY])
            # Binarize at load time (matches the convention used in step2a:
            # ``(mask > 0.5).astype(uint8)``). TorchIO uses nearest-neighbor
            # for LabelMap transforms, so this stays binary downstream.
            return (arr > 0.5).astype(np.uint8)
        raise KeyError(f"Key '{MASK_KEY}' not found in {path}; got {list(npz.files)}")


def _compute_slabs(volume_3d: np.ndarray, num_slabs: int, slab_size: int, overlap: int,
                   pad_mode: str = "zero"):
    """Compute MIP slabs along the last axis.

    Each output slab is ``volume_3d[..., a:a+slab_size].max(axis=-1)``. The
    window of slabs is centered on the depth axis. If the source depth ``D``
    cannot fit ``num_slabs`` slabs at the requested overlap, we compute as
    many as fit (still centered) and pad the output up to ``num_slabs`` with
    zero slabs (``pad_mode='zero'``) or first/last-slab repeats (``'edge'``).

    Returns
    -------
    out : np.ndarray of shape ``volume_3d.shape[:-1] + (num_slabs,)``,
          or ``None`` when ``D < slab_size`` (cannot build a single slab).
    record : dict with keys ``status`` ('ok' | 'padded_zero' | 'padded_edges'
             | 'too_shallow'), ``depth`` (source D), ``k_native`` (slabs
             computed from the volume), ``pre_pad`` and ``post_pad`` (padded
             slab counts).
    """
    if pad_mode not in SLAB_PAD_MODES:
        raise ValueError(f"pad_mode must be one of {SLAB_PAD_MODES}; got {pad_mode!r}")
    S, N, O = int(slab_size), int(num_slabs), int(overlap)
    stride = S - O
    if stride < 1:
        raise ValueError(f"overlap must be < slab_size; got slab_size={S}, overlap={O}")

    D = int(volume_3d.shape[-1])
    record = {"depth": D, "k_native": 0, "pre_pad": 0, "post_pad": 0, "status": "ok"}

    if D < S:
        record["status"] = "too_shallow"
        return None, record

    # max_fit is how many slabs of size S, stride `stride`, fit in D slices.
    max_fit = (D - S) // stride + 1
    k = min(N, max_fit)

    # window_len is the span the k slabs occupy together, i.e. from the first
    # slice of slab 0 to the last slice of slab k-1 inclusive. With overlap >= 0
    # the slabs are contiguous, so window_len equals the number of unique
    # source slices touched.
    window_len = (k - 1) * stride + S

    # Center the WHOLE window in [0, D) -- not just the first slab. Leftover
    # slices are split as evenly as possible: floor((D-window_len)/2) on the
    # left and ceil((D-window_len)/2) on the right.
    start = (D - window_len) // 2

    wh = volume_3d.shape[:-1]
    native = np.empty(wh + (k,), dtype=volume_3d.dtype)
    for i in range(k):
        a = start + i * stride
        native[..., i] = volume_3d[..., a : a + S].max(axis=-1)

    record["k_native"] = k
    if k < N:
        # Fewer slabs fit than requested. Keep the native slabs centered and
        # split the padding as evenly as possible around them, so the final
        # stack of N slabs stays centered.
        n_missing = N - k
        pre = n_missing // 2
        post = n_missing - pre
        out = np.zeros(wh + (N,), dtype=native.dtype)
        out[..., pre : pre + k] = native
        if pad_mode == "edge":
            out[..., :pre] = native[..., :1]
            out[..., pre + k :] = native[..., -1:]
        record.update(
            status="padded_edges" if pad_mode == "edge" else "padded_zero",
            pre_pad=pre,
            post_pad=post,
        )
        return out, record

    return native, record


def _slab_source_depth_span(D: int, num_slabs: int, slab_size: int, overlap: int,
                            pad_mode: str = "zero") -> dict:
    """Source D indices covered by the centered native slab window (before padding)."""
    S, N, O = int(slab_size), int(num_slabs), int(overlap)
    stride = S - O
    record = {"source_depth_D": int(D), "slab_stride": stride, "slab_size": S}
    if D < S:
        record.update(source_d_start=None, source_d_end=None, slab_window_len=0)
        return record

    max_fit = (D - S) // stride + 1
    k = min(N, max_fit)
    window_len = (k - 1) * stride + S
    start = (D - window_len) // 2
    record.update(
        source_d_start=int(start),
        source_d_end=int(start + window_len),
        slab_window_len=int(window_len),
        slab_k_native=int(k),
    )
    return record


def gaussian_quantile_indices(
    D: int,
    n: int,
    sigma: float = 20.0,
    edge_threshold: float = 0.1,
) -> tuple[np.ndarray, str]:
    """Deterministic Normal-quantile slice indices along a depth of ``D``.

    Samples ``n`` quantiles of N(D//2, sigma), clips to the inner
    ``(1-2*edge_threshold)`` of the volume, unique-sorts. If rounding collapsed
    some hits, unused indices in that window (then the full ``[0, D)``) are
    filled from the center outward. Always returns increasing anatomical order.
    """
    D, n = int(D), int(n)
    if D <= 0 or n <= 0:
        return np.zeros(0, dtype=int), "empty"
    if n >= D:
        return np.arange(D, dtype=int), "all"

    center = D // 2
    low = max(0, int(D * edge_threshold))
    high = min(D - 1, int(D * (1 - edge_threshold)))
    if high < low:
        low, high = 0, D - 1

    q = np.clip(np.linspace(edge_threshold, 1.0 - edge_threshold, n), 1e-6, 1.0 - 1e-6)
    z = np.clip(np.round(norm.ppf(q) * sigma + center), low, high).astype(int)
    z = np.unique(z)
    status = "ok"

    def _fill(from_lo: int, from_hi: int, current: np.ndarray, needed: int) -> np.ndarray:
        missing = np.setdiff1d(np.arange(from_lo, from_hi + 1), current)
        if missing.size == 0 or needed <= 0:
            return current
        if missing.size > needed:
            mid = missing.size // 2
            start = max(0, mid - needed // 2)
            missing = missing[start : start + needed]
        return np.unique(np.concatenate([current, missing]))

    if z.size < n:
        z = _fill(low, high, z, n - z.size)
        status = "filled"
    if z.size < n:
        z = _fill(0, D - 1, z, n - z.size)
        status = "expanded"
    if z.size > n:
        mid = z.size // 2
        start = max(0, mid - n // 2)
        z = z[start : start + n]
        status = "trimmed"
    return z.astype(int), status


def _sample_gaussian_slices(
    volume_3d: np.ndarray,
    num_slices: int,
    sigma: float,
    edge_threshold: float,
) -> tuple[np.ndarray | None, dict]:
    """Take ``num_slices`` along the last axis; zero-pad if the volume is thinner."""
    D = int(volume_3d.shape[-1])
    record = {
        "status": "ok",
        "depth": D,
        "gauss_sigma": float(sigma),
        "gauss_edge": float(edge_threshold),
        "n_requested": int(num_slices),
        "pre_pad": 0,
        "post_pad": 0,
        "gauss_z": "",
    }
    if D < 1:
        record["status"] = "too_shallow"
        return None, record

    z, idx_status = gaussian_quantile_indices(D, num_slices, sigma, edge_threshold)
    record["gauss_z"] = ",".join(str(int(i)) for i in z)
    native = np.ascontiguousarray(volume_3d[..., z])
    k = native.shape[-1]
    record["k_native"] = k
    record["status"] = idx_status
    if k < num_slices:
        pre = (num_slices - k) // 2
        post = num_slices - k - pre
        out = np.zeros(volume_3d.shape[:-1] + (num_slices,), dtype=native.dtype)
        out[..., pre : pre + k] = native
        record.update(status="padded_zero", pre_pad=pre, post_pad=post)
        return out, record
    return native, record


def _side_subject_with_mask(side_subject: tio.Subject, mask_np: np.ndarray) -> tio.Subject:
    """Return a copy of ``side_subject`` with the mask tensor replaced."""
    return tio.Subject(
        image=side_subject.image,
        mask=tio.LabelMap(
            tensor=torch.from_numpy(np.asarray(mask_np, dtype=np.uint8)).unsqueeze(0),
            affine=side_subject.mask.affine,
        ),
    )


def find_interbreast_split_w(
    mask_3d: np.ndarray,
    *,
    min_edge_frac: float = 0.15,
) -> tuple[int, str]:
    """Split index along W from the valley between the two breast-mask peaks.

    ``mask_3d`` is TorchIO spatial layout ``(W, H, D)``. The profile is the
    foreground voxel count along W (a 1-D histogram of laterality). After
    Gaussian smoothing, the two tallest peaks are taken and the split is the
    argmin of the profile between them. Returns ``(split_w, method)`` where
    ``method`` is ``"valley"`` or ``"midline_fallback"``. The right breast
    starts at ``split_w`` (left keeps ``[0, split_w)``).
    """
    arr = np.asarray(mask_3d)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"mask_3d must be (W, H, D), got shape {arr.shape}")

    width = int(arr.shape[0])
    midline = width // 2
    if width < 16:
        return midline, "midline_fallback"

    profile = arr.astype(np.float64).sum(axis=(1, 2))
    peak = float(profile.max())
    if peak <= 0:
        return midline, "midline_fallback"

    profile = profile / peak
    sigma = max(2.0, width / 128.0)
    smoothed = gaussian_filter1d(profile, sigma=sigma)
    min_distance = max(10, width // 10)
    peaks, _ = find_peaks(smoothed, height=0.25, distance=min_distance)
    if len(peaks) < 2:
        peaks, _ = find_peaks(smoothed, distance=min_distance)
    if len(peaks) < 2:
        return midline, "midline_fallback"

    top_two = np.argsort(smoothed[peaks])[-2:]
    left_peak, right_peak = sorted(int(peaks[i]) for i in top_two)
    # A mask profile is often a flat zero gap, not a sharp V. argmin would
    # snap to the left edge of that plateau; take the median of near-floor
    # samples so the cut sits in the inter-mammary cleft.
    segment = smoothed[left_peak : right_peak + 1]
    floor = float(segment.min())
    span = float(segment.max()) - floor
    tol = max(1e-6, 0.05 * span) if span > 0 else 1e-6
    near = np.flatnonzero(segment <= floor + tol)
    valley = left_peak + int(np.round(float(np.median(near))))

    lo = int(round(min_edge_frac * width))
    hi = width - lo
    if valley < lo or valley > hi:
        return midline, "midline_fallback"

    return max(1, min(valley, width - 1)), "valley"


def _lr_split_crop_amounts(width: int, split_w: int) -> dict[str, tuple[int, int, int, int, int, int]]:
    """TorchIO Crop tuples: left keeps ``[0, split_w)``, right keeps ``[split_w, W)``."""
    split_w = max(1, min(int(split_w), int(width) - 1))
    return {
        "left": (0, int(width) - split_w, 0, 0, 0, 0),
        "right": (split_w, 0, 0, 0, 0, 0),
    }


def _process_case(
    path_dir: Path,
    in_root_str: str,
    mask_dir_str: str,
    out_root_str: str,
    target_shape: tuple = TARGET_SHAPE,
    target_height: int = TARGET_HEIGHT,
    slab_params: dict = None,
    gauss_params: dict = None,
    force: bool = False,
    mask_cc_min_fraction: float = MASK_CC_MIN_FRACTION,
    keep_uids: frozenset | None = None,
    images: tuple = DEFAULT_IMAGES,
    lr_split: str = "valley",
) -> list:
    """Process a single case. Returns a list of per-(image, side) stats records.

    Depth mode: slice (default contiguous CropOrPad), slab (MIP), or gauss
    (Normal-quantile raw slices). ``slab_params`` and ``gauss_params`` are
    mutually exclusive.
    """
    in_root = Path(in_root_str)  # noqa: F841 (reserved for future relative-path use)
    mask_dir = Path(mask_dir_str)
    out_root = Path(out_root_str)
    patient_id = path_dir.name
    stats_out: list = []
    crop_records: list = []
    sides = ("left", "right")
    if keep_uids is not None:
        sides = tuple(s for s in ("left", "right") if f"{patient_id}_{s}" in keep_uids)
        if not sides:
            return crop_records, stats_out

    needed_names = [f"{name}.nii.gz" for name in images]

    # Skip if requested outputs already exist (unless force / DEBUG_SINGLE).
    if needed_names and not force and not DEBUG_SINGLE:
        if all(
            (out_root / f"{patient_id}_{side}" / name).is_file()
            for side in sides
            for name in needed_names
        ):
            return crop_records, stats_out

    mask_path = mask_dir / f"{patient_id}.npz"
    if not mask_path.is_file():
        mask_path = mask_dir / f"{patient_id}.npy"
    if not mask_path.is_file():
        return crop_records, stats_out

    try:
        mask_arr = _load_mask_npz(mask_path)
        if mask_arr.size == 0:
            return crop_records, stats_out

        # Use pre.nii.gz as the geometric reference for the mask.
        pre_path = path_dir / "pre.nii.gz"
        if not pre_path.exists():
            return crop_records, stats_out
        pre_img = tio.ScalarImage(pre_path)
        ref_shape = tuple(int(s) for s in pre_img.shape[1:4])  # W, H, D

        # Step1 wrote NIfTIs with identity-direction affines and applied a
        # torch.rot90(k=ROT90_K, dims=(0,1)) to the volume. Masks come from
        # the original .npz layout, so we apply the same rotation to keep
        # them aligned with the image. We do NOT call tio.ToCanonical here:
        # our affines are already RAS-with-spacing, and a redundant
        # canonicalization on only the mask was causing it to end up rotated
        # 90 degrees relative to the image (the cause of empty-side cases
        # like 59206900_left).
        if STEP1_ROT90_K:
            mask_arr = np.rot90(mask_arr, k=STEP1_ROT90_K, axes=(0, 1)).copy()
        if ROTATE_MASK_DEG:
            mask_arr = rotate(mask_arr, angle=ROTATE_MASK_DEG, axes=(0, 1), reshape=False)
        mask_data = mask_arr.astype(np.uint8)
        del mask_arr

        # ---- Per-side vertical crop: largest 3D mask CC + optional pre top extension ----
        width = pre_img.shape[1]
        if lr_split == "midline" or mask_data.shape[0] != width:
            split_w, split_method = width // 2, "midline"
        else:
            split_w, split_method = find_interbreast_split_w(mask_data)
        split_transforms = {
            side: tio.Crop(crop)
            for side, crop in _lr_split_crop_amounts(width, split_w).items()
        }
        mask_label = tio.LabelMap(
            tensor=torch.from_numpy(mask_data).unsqueeze(0), affine=pre_img.affine
        )
        crop_transforms = {}
        vertical_bounds = {}
        cleaned_side_masks = {}
        for side in sides:
            side_pre = split_transforms[side](pre_img)
            side_mask = split_transforms[side](mask_label)
            side_mask_np = side_mask.data.squeeze().numpy()
            side_pre_np = side_pre.data.squeeze().numpy()
            cleaned_side_masks[side] = _keep_largest_3d_component(
                side_mask_np, min_fraction=mask_cc_min_fraction
            )
            vertical_bounds[side] = get_breast_crop_bounds_from_mask(
                cleaned_side_masks[side],
                image_height=side_pre.shape[2],
                target_height=target_height,
                image_3d=side_pre_np,
                min_cc_fraction=0,
            )
            crop_transforms[side] = crop_transform_from_bounds(vertical_bounds[side])
            if slab_params is not None:
                mode = "slab"
                final_target = (
                    int(target_shape[0]), int(target_shape[1]), int(slab_params["num_slabs"])
                )
            elif gauss_params is not None:
                mode = "gauss"
                final_target = (
                    int(target_shape[0]), int(target_shape[1]), int(gauss_params["num_slices"])
                )
            else:
                mode = "slice"
                final_target = tuple(int(x) for x in target_shape)
            record = build_crop_coordinate_record(
                patient_id=patient_id,
                side=side,
                ref_shape=ref_shape,
                vertical_bounds=vertical_bounds[side],
                target_shape=final_target,
                processing_mode=mode,
                step1_rot90_k=STEP1_ROT90_K,
                split_w_index=split_w,
                split_method=split_method,
            )
            if slab_params is not None:
                slab_span = _slab_source_depth_span(ref_shape[2], **slab_params)
                record.update(slab_span)
                if slab_span.get("source_d_start") is not None:
                    record["full_d_start"] = slab_span["source_d_start"]
                    record["full_d_end"] = slab_span["source_d_end"]
            elif gauss_params is not None:
                z, idx_status = gaussian_quantile_indices(
                    ref_shape[2],
                    int(gauss_params["num_slices"]),
                    float(gauss_params["sigma"]),
                    float(gauss_params["edge_threshold"]),
                )
                record.update(
                    gauss_sigma=float(gauss_params["sigma"]),
                    gauss_edge=float(gauss_params["edge_threshold"]),
                    gauss_status=idx_status,
                    gauss_z=",".join(str(int(i)) for i in z),
                    gauss_z_min=int(z[0]) if z.size else "",
                    gauss_z_max=int(z[-1]) if z.size else "",
                )
                if z.size:
                    record["source_d_start"] = int(z[0])
                    record["source_d_end"] = int(z[-1]) + 1
                    record["full_d_start"] = int(z[0])
                    record["full_d_end"] = int(z[-1]) + 1
            crop_records.append(record)
        del pre_img, mask_label

        if slab_params is None and gauss_params is None:
            pad_transform = tio.CropOrPad(target_shape, padding_mode=0)
            inplane_pad = None
        else:
            pad_transform = None
            n_out = (
                int(slab_params["num_slabs"])
                if slab_params is not None
                else int(gauss_params["num_slices"])
            )
            inplane_target = (int(target_shape[0]), int(target_shape[1]), n_out)
            inplane_pad = tio.CropOrPad(inplane_target, padding_mode=0)

        # ---- Save only requested image types (default: sub) ----
        for image_name in images:
            path_img = path_dir / f"{image_name}.nii.gz"
            if not path_img.is_file():
                continue
            img = tio.ScalarImage(path_img)
            if img.shape[1] < 100:
                del img
                continue

            subject = tio.Subject(
                image=tio.ScalarImage(tensor=img.data, affine=img.affine),
                mask=tio.LabelMap(
                    tensor=torch.from_numpy(mask_data).unsqueeze(0), affine=img.affine
                ),
            )
            del img

            for side in sides:
                side_subject = _side_subject_with_mask(
                    split_transforms[side](subject),
                    cleaned_side_masks[side],
                )

                if slab_params is None and gauss_params is None:
                    final_transform = tio.Compose([crop_transforms[side], pad_transform])
                    processed = final_transform(side_subject)
                    del side_subject

                    masked = (
                        processed.image.data.squeeze().numpy()
                        * processed.mask.data.squeeze().numpy()
                    )
                    out_dir = out_root / f"{patient_id}_{side}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    tio.ScalarImage(
                        tensor=torch.from_numpy(masked).unsqueeze(0),
                        affine=processed.image.affine,
                    ).save(out_dir / path_img.name)
                    del processed, masked
                else:
                    # Breast-crop H only; depth stays at the source D.
                    breast_cropped = crop_transforms[side](side_subject)
                    del side_subject

                    img_arr = breast_cropped.image.data.squeeze().numpy().astype(np.float32)
                    msk_arr = breast_cropped.mask.data.squeeze().numpy().astype(np.float32)
                    masked_vol = img_arr * msk_arr
                    del img_arr, msk_arr

                    if slab_params is not None:
                        stacked, record = _compute_slabs(masked_vol, **slab_params)
                    else:
                        stacked, record = _sample_gaussian_slices(
                            masked_vol,
                            int(gauss_params["num_slices"]),
                            float(gauss_params["sigma"]),
                            float(gauss_params["edge_threshold"]),
                        )
                    record.update(patient_id=patient_id, side=side, image=path_img.name)
                    stats_out.append(record)
                    del masked_vol

                    if stacked is None:
                        del breast_cropped
                        continue

                    stacked_tensor = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0)
                    stacked_subject = tio.Subject(
                        image=tio.ScalarImage(
                            tensor=stacked_tensor, affine=breast_cropped.image.affine
                        )
                    )
                    del breast_cropped, stacked

                    processed = inplane_pad(stacked_subject)
                    out_dir = out_root / f"{patient_id}_{side}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    tio.ScalarImage(
                        tensor=processed.image.data,
                        affine=processed.image.affine,
                    ).save(out_dir / path_img.name)
                    del stacked_subject, processed
            del subject

    except Exception as e:
        print(f"Error processing {patient_id}: {e}")

    return crop_records, stats_out


CROP_COORD_FIELDNAMES = [
    "patient_id",
    "side",
    "output_uid",
    "processing_mode",
    "coordinate_space",
    "step1_rot90_k",
    "ref_shape_W",
    "ref_shape_H",
    "ref_shape_D",
    "split_crop_left",
    "split_crop_right",
    "split_w_index",
    "split_method",
    "split_shape_W",
    "split_shape_H",
    "split_shape_D",
    "crop_method",
    "mask_bbox_h",
    "mask_bbox_h_top",
    "mask_bbox_h_bottom",
    "vertical_top_crop",
    "vertical_bottom_crop",
    "vertical_h_start",
    "vertical_h_end",
    "after_vertical_shape_W",
    "after_vertical_shape_H",
    "after_vertical_shape_D",
    "crop_or_pad_w_input_start",
    "crop_or_pad_w_input_end",
    "crop_or_pad_w_pad_before",
    "crop_or_pad_w_pad_after",
    "crop_or_pad_h_input_start",
    "crop_or_pad_h_input_end",
    "crop_or_pad_h_pad_before",
    "crop_or_pad_h_pad_after",
    "crop_or_pad_d_input_start",
    "crop_or_pad_d_input_end",
    "crop_or_pad_d_pad_before",
    "crop_or_pad_d_pad_after",
    "target_shape_H",
    "target_shape_W",
    "target_shape_D",
    "full_w_start",
    "full_w_end",
    "full_h_start",
    "full_h_end",
    "full_d_start",
    "full_d_end",
    "source_d_start",
    "source_d_end",
    "slab_window_len",
    "slab_k_native",
    "slab_stride",
    "slab_size",
    "gauss_sigma",
    "gauss_edge",
    "gauss_status",
    "gauss_z_min",
    "gauss_z_max",
    "gauss_z",
]


def _write_crop_coordinates_csv(records: list, out_csv: Path) -> None:
    import csv

    if not records:
        print("[crop] no crop coordinate records produced.")
        return

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CROP_COORD_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(records, key=lambda x: (x["patient_id"], x["side"])):
            row = {k: r.get(k, "") for k in CROP_COORD_FIELDNAMES}
            writer.writerow(row)

    print(f"[crop] wrote {len(records)} rows ({len(records) // 2} cases × 2 sides): {out_csv}")


def _summarize_slab_stats(records: list, out_csv: Path, slab_params: dict) -> None:
    """Write a per-(image, side) CSV and print a one-screen summary."""
    import csv
    from statistics import median, mean

    if not records:
        print("[slab] no slab records produced (nothing to summarize).")
        return

    fieldnames = ["patient_id", "side", "image", "depth", "status", "k_native", "pre_pad", "post_pad"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    ok = sum(1 for r in records if r["status"] == "ok")
    padded = sum(1 for r in records if r["status"] in ("padded_edges", "padded_zero"))
    pad_desc = "first/last slab repeated" if slab_params["pad_mode"] == "edge" else "zero slabs added"
    too_shallow = sum(1 for r in records if r["status"] == "too_shallow")
    depths = [r["depth"] for r in records]
    stride = slab_params["slab_size"] - slab_params["overlap"]
    primary_req = (slab_params["num_slabs"] - 1) * stride + slab_params["slab_size"]

    print(
        "\n[slab summary] (image, side) records:"
        f"\n  total:        {len(records)}"
        f"\n  ok:           {ok}    (D >= {primary_req})"
        f"\n  padded:       {padded} (D < {primary_req}; {pad_desc})"
        f"\n  too_shallow:  {too_shallow} (D < {slab_params['slab_size']}; skipped)"
        f"\n  source depth: min={min(depths)}, median={median(depths):.1f}, "
        f"mean={mean(depths):.1f}, max={max(depths)}"
        f"\n  details:      {out_csv}"
    )


def _summarize_gauss_stats(records: list, out_csv: Path, gauss_params: dict) -> None:
    import csv
    from statistics import median, mean

    if not records:
        print("[gauss] no gaussian-sample records produced (nothing to summarize).")
        return

    fieldnames = [
        "patient_id", "side", "image", "depth", "status",
        "k_native", "pre_pad", "post_pad", "gauss_z",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    by_status = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    depths = [r["depth"] for r in records]
    n = int(gauss_params["num_slices"])
    status_line = ", ".join(f"{k}={v}" for k, v in sorted(by_status.items()))
    print(
        "\n[gauss summary] (image, side) records:"
        f"\n  total:        {len(records)}"
        f"\n  n_requested:  {n}  sigma={gauss_params['sigma']}  "
        f"edge={gauss_params['edge_threshold']}"
        f"\n  status:       {status_line}"
        f"\n  source depth: min={min(depths)}, median={median(depths):.1f}, "
        f"mean={mean(depths):.1f}, max={max(depths)}"
        f"\n  details:      {out_csv}"
    )


def _gauss_folder_name(num_slices: int) -> str:
    return f"final_cropped_and_masked_gauss_d{int(num_slices)}"


def main(
    target_shape: tuple = TARGET_SHAPE,
    out_root: Path = OUT_ROOT,
    slab_params: dict = None,
    gauss_params: dict = None,
    num_workers: int = NUM_WORKERS,
    pool_chunksize: int = 1,
    force: bool = False,
    mask_cc_min_fraction: float = MASK_CC_MIN_FRACTION,
    keep_uids: set[str] | None = None,
    images: tuple = DEFAULT_IMAGES,
    lr_split: str = "valley",
) -> None:
    if not IN_DATA_ROOT.is_dir():
        raise FileNotFoundError(f"Input data root not found: {IN_DATA_ROOT}")
    if not MASK_DIR.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {MASK_DIR}")

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    keep_uids_fs = frozenset(keep_uids) if keep_uids is not None else None
    patient_dirs = [p for p in IN_DATA_ROOT.iterdir() if p.is_dir()]
    n_on_disk = len(patient_dirs)
    if keep_uids_fs is not None:
        keep_patients = {uid.rsplit("_", 1)[0] for uid in keep_uids_fs}
        patient_dirs = [p for p in patient_dirs if p.name in keep_patients]
        print(
            f"Keep list: {len(keep_uids_fs)} exams / {len(keep_patients)} accessions; "
            f"{len(patient_dirs)}/{n_on_disk} folders on disk match."
        )
    if DEBUG_SINGLE:
        patient_dirs = [p for p in patient_dirs if p.name == "73032737"] # Specify the case to process
        # patient_dirs = patient_dirs[:1]
        print(f"[DEBUG_SINGLE] only processing: {[p.name for p in patient_dirs]}")
    if slab_params is not None:
        mode_desc = (
            f"slab mode (N={slab_params['num_slabs']}, S={slab_params['slab_size']}, "
            f"O={slab_params['overlap']}, pad={slab_params['pad_mode']})"
        )
    elif gauss_params is not None:
        mode_desc = (
            f"gauss mode (n={gauss_params['num_slices']}, "
            f"sigma={gauss_params['sigma']}, edge={gauss_params['edge_threshold']})"
        )
    else:
        mode_desc = f"slice mode (target_shape={target_shape})"
    n_workers = max(1, int(num_workers))
    print(
        f"Processing {len(patient_dirs)} cases. Output: {out_root}  [{mode_desc}]  "
        f"(workers={n_workers}, chunksize={max(1, int(pool_chunksize))}, "
        f"images={','.join(images)}, "
        f"mask_cc_min_fraction={mask_cc_min_fraction}, lr_split={lr_split})"
    )

    # Bind the depth-dependent shape into the worker via partial so it survives
    # process spawn on Windows (workers re-import the module without running __main__).
    processor = functools.partial(
        _process_case,
        in_root_str=str(IN_DATA_ROOT),
        mask_dir_str=str(MASK_DIR),
        out_root_str=str(out_root),
        target_shape=tuple(target_shape),
        target_height=int(target_shape[0]),
        slab_params=slab_params,
        gauss_params=gauss_params,
        force=force,
        mask_cc_min_fraction=mask_cc_min_fraction,
        keep_uids=keep_uids_fs,
        images=tuple(images),
        lr_split=lr_split,
    )
    chunksize = max(1, int(pool_chunksize))

    all_stats: list = []
    all_crop_records: list = []
    if DEBUG_SINGLE:
        for p in patient_dirs:
            crop_recs, case_stats = processor(p) or ([], [])
            all_crop_records.extend(crop_recs or [])
            all_stats.extend(case_stats or [])
    else:
        with Pool(processes=n_workers) as pool:
            for crop_recs, case_stats in tqdm(
                pool.imap_unordered(processor, patient_dirs, chunksize=chunksize),
                total=len(patient_dirs),
            ):
                all_crop_records.extend(crop_recs or [])
                all_stats.extend(case_stats or [])

    _write_crop_coordinates_csv(all_crop_records, out_root / "crop_coordinates.csv")

    if slab_params is not None:
        _summarize_slab_stats(all_stats, out_root / "slab_stats.csv", slab_params)
    elif gauss_params is not None:
        _summarize_gauss_stats(all_stats, out_root / "gauss_stats.csv", gauss_params)

    print("Mask + crop/split done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Mask + canonicalize + split L/R + crop/pad new_penn volumes.')
    parser.add_argument('--height', type=int, default=DEFAULT_TARGET_SHAPE[0], help='Target H (in-plane).')
    parser.add_argument('--width', type=int, default=DEFAULT_TARGET_SHAPE[1], help='Target W (in-plane).')
    parser.add_argument('--depth', type=int, default=DEFAULT_TARGET_SHAPE[2],
                        help='Target D (number of slices). Used in slice and gauss modes; '
                             'ignored in slab mode (D = --num_slabs).')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Override output directory. Defaults: slice '
                             'final_cropped_and_masked_data[_d{D}]; slab '
                             'final_cropped_and_masked_slabs_n{N}_s{S}_o{O}[_pad0]; '
                             'gauss final_cropped_and_masked_gauss_d{D}.')
    # --- Slab mode ---
    parser.add_argument('--slabs', action='store_true', default=False,
                        help='Activate slab (MIP) mode along the depth axis.')
    parser.add_argument('--num_slabs', type=int, default=DEFAULT_SLAB_PARAMS['num_slabs'],
                        help='Number of MIP slabs to produce along D. Output depth = num_slabs.')
    parser.add_argument('--slab_size', type=int, default=DEFAULT_SLAB_PARAMS['slab_size'],
                        help='Slab thickness (number of consecutive slices MIP-ed together).')
    parser.add_argument('--overlap', type=int, default=DEFAULT_SLAB_PARAMS['overlap'],
                        help='Slice overlap between consecutive slabs. Must be < slab_size. '
                             'Stride between slabs = slab_size - overlap.')
    parser.add_argument('--slab_pad', choices=SLAB_PAD_MODES, default=DEFAULT_SLAB_PARAMS['pad_mode'],
                        help="How to fill slabs beyond the source depth: 'zero' (default; folder suffix "
                             "_pad0) or 'edge' (repeat first/last slab; original, unsuffixed folders).")
    parser.add_argument('--gauss', action='store_true', default=False,
                        help='Sample --depth raw slices from a Normal around the volume center '
                             '(quantile ppf). Mutually exclusive with --slabs.')
    parser.add_argument('--gauss_sigma', type=float, default=DEFAULT_GAUSS_PARAMS['sigma'],
                        help='Std-dev (in slices) of the Normal used for quantile sampling.')
    parser.add_argument('--gauss_edge', type=float, default=DEFAULT_GAUSS_PARAMS['edge_threshold'],
                        help='Fraction of D excluded at each end (default 0.1).')
    parser.add_argument(
        '--num_workers',
        type=int,
        default=NUM_WORKERS,
        help='Parallel case workers (default: 2). Try 4–8 on local SSD; keep 2 on network drives.',
    )
    parser.add_argument(
        '--pool_chunksize',
        type=int,
        default=4,
        help='Cases per Pool task batch (default: 4). Reduces scheduling overhead on large runs.',
    )
    parser.add_argument(
        '--images',
        nargs='+',
        choices=IMAGE_CHOICES,
        default=list(DEFAULT_IMAGES),
        help="Image types to write (default: sub). Training uses subtraction only.",
    )
    parser.add_argument(
        '--keep_csv',
        nargs='+',
        default=None,
        help=(
            "CSV(s) of exams to process (UID, or PatientID+lat). Default: "
            "new_penn_datasplit_v5_noBenHR.csv and old_penn_datasplit_noNewPenn.csv."
        ),
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process every folder in the step2a output (ignore keep_csv).',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Reprocess even when output NIfTIs already exist.',
    )
    parser.add_argument(
        '--lr-split',
        choices=('valley', 'midline'),
        default='valley',
        help=(
            "How to cut L/R along W. 'valley' (default) uses the trough "
            "between the two peaks of the breast-mask pixel-count profile; "
            "'midline' is geometric W//2. Valley falls back to midline when "
            "two peaks cannot be found."
        ),
    )
    parser.add_argument(
        '--mask-cc-min-fraction',
        type=float,
        default=MASK_CC_MIN_FRACTION,
        help=(
            'Per-side 3D mask cleanup before crop and image×mask: drop connected '
            'components smaller than this fraction of the largest component '
            f'(default: {MASK_CC_MIN_FRACTION}). Use 1.0 to keep only the single '
            'largest blob; 0 disables the size cutoff (all components compete, '
            'largest wins).'
        ),
    )
    cli_args = parser.parse_args()

    if cli_args.slabs and cli_args.gauss:
        parser.error('choose one of --slabs or --gauss.')
    if cli_args.slabs and cli_args.overlap >= cli_args.slab_size:
        parser.error(f'--overlap ({cli_args.overlap}) must be < --slab_size ({cli_args.slab_size}).')
    if cli_args.gauss and not (0.0 <= cli_args.gauss_edge < 0.5):
        parser.error('--gauss_edge must be in [0, 0.5).')

    cli_target_shape = (int(cli_args.height), int(cli_args.width), int(cli_args.depth))
    cli_slab_params = None
    cli_gauss_params = None

    if cli_args.slabs:
        cli_slab_params = dict(
            num_slabs=int(cli_args.num_slabs),
            slab_size=int(cli_args.slab_size),
            overlap=int(cli_args.overlap),
            pad_mode=cli_args.slab_pad,
        )
        if cli_args.out_dir is not None:
            cli_out_root = Path(cli_args.out_dir)
        else:
            cli_out_root = OUT_ROOT_BASE / (
                f"final_cropped_and_masked_slabs"
                f"_n{cli_slab_params['num_slabs']}"
                f"_s{cli_slab_params['slab_size']}"
                f"_o{cli_slab_params['overlap']}"
                f"{'_pad0' if cli_slab_params['pad_mode'] == 'zero' else ''}"
            )
    elif cli_args.gauss:
        cli_gauss_params = dict(
            num_slices=int(cli_args.depth),
            sigma=float(cli_args.gauss_sigma),
            edge_threshold=float(cli_args.gauss_edge),
        )
        cli_out_root = (
            Path(cli_args.out_dir)
            if cli_args.out_dir is not None
            else OUT_ROOT_BASE / _gauss_folder_name(cli_gauss_params["num_slices"])
        )
    else:
        if cli_args.out_dir is not None:
            cli_out_root = Path(cli_args.out_dir)
        elif cli_target_shape[2] != DEFAULT_TARGET_SHAPE[2]:
            cli_out_root = OUT_ROOT_BASE / f"final_cropped_and_masked_data_d{cli_target_shape[2]}"
        else:
            cli_out_root = OUT_ROOT  # unsuffixed default for backward compatibility

    if cli_args.all:
        keep_uids = None
        print("Processing all step2a folders (--all).")
    else:
        keep_paths = [Path(p) for p in cli_args.keep_csv] if cli_args.keep_csv else list(DEFAULT_KEEP_CSVS)
        print("Keep-list CSVs:")
        keep_uids = load_keep_uids(keep_paths)

    main(
        target_shape=cli_target_shape,
        out_root=cli_out_root,
        slab_params=cli_slab_params,
        gauss_params=cli_gauss_params,
        num_workers=cli_args.num_workers,
        pool_chunksize=cli_args.pool_chunksize,
        force=bool(cli_args.force),
        mask_cc_min_fraction=float(cli_args.mask_cc_min_fraction),
        keep_uids=keep_uids,
        images=tuple(cli_args.images),
        lr_split=cli_args.lr_split,
    )
