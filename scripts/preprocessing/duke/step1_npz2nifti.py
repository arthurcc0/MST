"""Step 1 (DUKE): convert per-case .npz volumes to per-case NIfTI files.

Mirrors ``scripts/preprocessing/new_penn/step1_npz2nifti.py``.
Reads ``D:\\Users\\arthur\\Data\\DUKE\\duke_mapping.csv`` and writes::

    <OUT_ROOT>/preprocessed/data/<PatientID>/pre.nii.gz
    <OUT_ROOT>/preprocessed/data/<PatientID>/post.nii.gz
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from multiprocessing import Pool
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torchio as tio
from tqdm import tqdm

DEFAULT_OUT_ROOT = Path(r"D:\Users\arthur\Data\DUKE")
DEFAULT_MAPPING_CSV = DEFAULT_OUT_ROOT / "duke_mapping.csv"

PRE_KEY = "pre"
POST_KEY = "post"
DIC_PRE_KEY = "dic_pre"

DEFAULT_SPACING: Tuple[float, float, float] = (1.0, 1.0, 1.0)
ROT90_K = 1
NUM_WORKERS = 2

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


def _save_with_timeout(img: tio.ScalarImage, path: Path, timeout: int = 60) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(img.save, path)
        try:
            future.result(timeout=timeout)
        except TimeoutError:
            raise Exception(f"Save operation timed out after {timeout} seconds for {path}")


def _spacing_from_dic(dic: dict) -> Tuple[float, float, float]:
    sx, sy, sz = DEFAULT_SPACING
    try:
        ps = dic.get("PixelSpacing")
        if ps is not None and len(ps) >= 2:
            sx, sy = float(ps[0]), float(ps[1])
        st = dic.get("SpacingBetweenSlices") or dic.get("SliceThickness")
        if st is not None:
            sz = float(st)
    except Exception:
        pass
    return (sx, sy, sz)


def _to_scalar_image(arr: np.ndarray, spacing: Tuple[float, float, float], rot90_k: int) -> tio.ScalarImage:
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    if rot90_k:
        t = torch.rot90(t, k=rot90_k, dims=(0, 1))
    t = t.unsqueeze(0)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    return tio.ScalarImage(tensor=t, affine=affine)


def _process_one(task: Tuple[str, str], out_data_dir: Path, rot90_k: int, force: bool) -> str:
    pid, npz_path_str = task
    out_dir = out_data_dir / pid
    pre_out = out_dir / "pre.nii.gz"
    post_out = out_dir / "post.nii.gz"
    if not force and pre_out.is_file() and post_out.is_file():
        return "skipped"

    try:
        with np.load(npz_path_str, allow_pickle=True) as z:
            pre = z[PRE_KEY]
            post = z[POST_KEY]
            dic_raw = z[DIC_PRE_KEY].item() if DIC_PRE_KEY in z.files else {}
        spacing = _spacing_from_dic(dic_raw if isinstance(dic_raw, dict) else {})

        out_dir.mkdir(parents=True, exist_ok=True)
        _save_with_timeout(_to_scalar_image(pre, spacing, rot90_k), pre_out)
        _save_with_timeout(_to_scalar_image(post, spacing, rot90_k), post_out)
        return "ok"
    except Exception as exc:
        logger.error(f"{pid}: failed ({exc})\n{traceback.format_exc()}")
        return "error"


def main() -> None:
    parser = argparse.ArgumentParser(description="DUKE step 1: convert .npz volumes to NIfTI.")
    parser.add_argument("--mapping-csv", type=Path, default=DEFAULT_MAPPING_CSV)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--rot90-k", type=int, default=ROT90_K)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--debug-single", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.mapping_csv)
    tasks = list(zip(df["PatientID"].astype(str), df["npz_path"].astype(str)))
    if args.debug_single:
        tasks = tasks[:1]
        logger.info(f"[debug-single] only processing {tasks[0][0]}")

    out_data_dir = args.out_root / "preprocessed" / "data"
    out_data_dir.mkdir(parents=True, exist_ok=True)

    worker = functools.partial(_process_one, out_data_dir=out_data_dir, rot90_k=args.rot90_k, force=args.force)
    counts = {"ok": 0, "skipped": 0, "error": 0}
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tqdm(tasks, desc="DUKE step1 npz->nii"):
            counts[worker(t)] += 1
    else:
        with Pool(processes=args.workers) as pool:
            for res in tqdm(pool.imap_unordered(worker, tasks), total=len(tasks), desc="DUKE step1 npz->nii"):
                counts[res] += 1

    logger.info(f"Done: {counts}")


if __name__ == "__main__":
    main()
