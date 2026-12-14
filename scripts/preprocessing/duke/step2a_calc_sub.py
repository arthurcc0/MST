"""Step 2a (DUKE): write per-case ``sub.nii.gz`` = post - (pre * breast_mask).

Mirrors ``scripts/preprocessing/new_penn/step2a_calc_sub.py`` with DUKE's
``.npy`` float16 breast masks (binarized at ``>= 0.5``).
"""

from __future__ import annotations

import argparse
import functools
import logging
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

DEFAULT_OUT_ROOT = Path(r"D:\Users\arthur\Data\DUKE")
DEFAULT_MASK_DIR = DEFAULT_OUT_ROOT / "duke_masks_all" / "breast"
STEP1_ROT90_K = 1
MASK_THRESHOLD = 0.5
NUM_WORKERS = 2

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_mask(patient_id: str, mask_dir: Path, rot90_k: int) -> np.ndarray | None:
    mask_path = mask_dir / f"{patient_id}.npy"
    if not mask_path.is_file():
        return None
    arr = np.asarray(np.load(mask_path, allow_pickle=True))
    arr = (arr >= MASK_THRESHOLD).astype(np.int32)
    if rot90_k:
        arr = np.rot90(arr, k=rot90_k, axes=(0, 1)).copy()
    return arr


def _process_one(path_patient: Path, mask_dir: Path, rot90_k: int, force: bool) -> str:
    patient_id = path_patient.name
    path_pre = path_patient / "pre.nii.gz"
    path_post = path_patient / "post.nii.gz"
    path_sub = path_patient / "sub.nii.gz"

    if not force and path_sub.is_file():
        return "skipped"
    if not path_pre.is_file() or not path_post.is_file():
        logger.warning(f"{patient_id}: missing pre or post")
        return "missing"

    try:
        mask_arr = _load_mask(patient_id, mask_dir, rot90_k)
        if mask_arr is None:
            logger.warning(f"{patient_id}: no .npy mask found; skipping")
            return "missing"

        pre_nii = sitk.ReadImage(str(path_pre), sitk.sitkInt32)
        post_nii_orig = sitk.ReadImage(str(path_post), sitk.sitkInt32)
        post_nii = sitk.Resample(
            post_nii_orig, pre_nii, sitk.Transform(), sitk.sitkLinear, 0, pre_nii.GetPixelID()
        )
        del post_nii_orig

        pre_arr = sitk.GetArrayFromImage(pre_nii)   # (D, H, W)
        post_arr = sitk.GetArrayFromImage(post_nii)
        # numpy (W, H, D) -> SITK (D, H, W) via transpose(2, 1, 0)
        mask_sitk = np.transpose(mask_arr, (2, 1, 0))
        if mask_sitk.shape != pre_arr.shape:
            logger.warning(f"{patient_id}: mask shape {mask_sitk.shape} != pre shape {pre_arr.shape}")
            return "error"

        sub_arr = post_arr - (pre_arr * mask_sitk)
        sub_nii = sitk.GetImageFromArray(sub_arr)
        sub_nii.CopyInformation(pre_nii)
        sitk.WriteImage(sub_nii, str(path_sub))
        return "ok"
    except Exception as exc:
        logger.error(f"{patient_id}: failed ({exc})")
        return "error"


def main() -> None:
    parser = argparse.ArgumentParser(description="DUKE step 2a: compute sub.nii.gz = post - (pre * mask).")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--rot90-k", type=int, default=STEP1_ROT90_K)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--debug-single", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = args.out_root / "preprocessed" / "data"
    patient_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    if args.debug_single:
        patient_dirs = patient_dirs[:1]

    worker = functools.partial(_process_one, mask_dir=args.mask_dir, rot90_k=args.rot90_k, force=args.force)
    counts = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    if args.workers <= 1 or len(patient_dirs) <= 1:
        for p in tqdm(patient_dirs, desc="DUKE step2a sub"):
            counts[worker(p)] += 1
    else:
        with Pool(processes=args.workers) as pool:
            for res in tqdm(pool.imap_unordered(worker, patient_dirs), total=len(patient_dirs), desc="DUKE step2a sub"):
                counts[res] += 1

    logger.info(f"Done: {counts}")


if __name__ == "__main__":
    main()
