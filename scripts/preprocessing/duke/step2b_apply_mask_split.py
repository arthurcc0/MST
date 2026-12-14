"""Step 2b (DUKE): mask, L/R split (finding hemibreast only), vertical crop, and slice/slab/gauss output.

Thin DUKE launcher around ``scripts/preprocessing/new_penn/step2b_apply_mask_split.py``
so all options (``--mode slice|slab|gauss``, ``-N/-S/-O``, ``--lr-split valley|midline``,
``--height/--width/--depth``, ``--workers``, ``--debug-single``, ``--force``) behave
identically to ``new_penn``.

Examples
--------
    # 32 MIP slabs (matches frozen P3_staged_v3_b input):
    python scripts/preprocessing/duke/step2b_apply_mask_split.py --mode slab -N 32 -S 3 -O 0 --lr-split valley

    # Smoke test on 1 case:
    python scripts/preprocessing/duke/step2b_apply_mask_split.py --mode slab -N 32 -S 3 -O 0 --debug-single
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PENN_PREPROC_DIR = PROJECT_ROOT / "scripts" / "preprocessing" / "penn-preprocessed"
NEW_PENN_DIR = PROJECT_ROOT / "scripts" / "preprocessing" / "new_penn"
for p in (PROJECT_ROOT, NEW_PENN_DIR, PENN_PREPROC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import step2b_apply_mask_split as base  # noqa: E402

DUKE_ROOT = Path(r"D:\Users\arthur\Data\DUKE")
DUKE_IN_DATA_ROOT = DUKE_ROOT / "preprocessed" / "data"
DUKE_MASK_DIR = DUKE_ROOT / "duke_masks_all" / "breast"
DUKE_MAPPING_CSV = DUKE_ROOT / "duke_mapping.csv"


def load_duke_keep_uids(csv_paths: list[Path]) -> set[str]:
    """Build {PatientID}_{side} set from duke_mapping.csv (handles left, right, bilateral)."""
    keep: set[str] = set()
    for p in csv_paths:
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            pid = str(r["PatientID"]).strip()
            lat = str(r["laterality"]).strip().lower()
            if lat == "left":
                keep.add(f"{pid}_left")
            elif lat == "right":
                keep.add(f"{pid}_right")
            elif lat == "bilateral":
                keep.add(f"{pid}_left")
                keep.add(f"{pid}_right")
    return keep


def main() -> None:
    # Point the shared new_penn step2b module at DUKE's paths before parsing CLI args.
    base.OUT_ROOT_BASE = DUKE_ROOT
    base.IN_DATA_ROOT = DUKE_IN_DATA_ROOT
    base.MASK_DIR = DUKE_MASK_DIR
    base.OUT_ROOT = DUKE_ROOT / "final_cropped_and_masked_data"
    base.DEFAULT_KEEP_CSVS = (DUKE_MAPPING_CSV,)

    # Delegate directly to new_penn's CLI entry block via argparse.
    import argparse

    parser = argparse.ArgumentParser(
        description="DUKE step 2b: mask, L/R split (tumor hemibreast), crop, and slice/slab/gauss."
    )
    parser.add_argument("--mode", choices=["slice", "slab", "gauss"], default="slab")
    parser.add_argument("-N", "--num-slabs", type=int, default=32)
    parser.add_argument("-S", "--slab-size", type=int, default=3)
    parser.add_argument("-O", "--overlap", type=int, default=0)
    parser.add_argument("--pad-mode", choices=["zero", "edge"], default="zero")
    parser.add_argument("--gauss-slices", type=int, default=32)
    parser.add_argument("--gauss-sigma", type=float, default=20.0)
    parser.add_argument("--gauss-edge-threshold", type=float, default=0.1)
    parser.add_argument("--height", type=int, default=base.DEFAULT_TARGET_SHAPE[0])
    parser.add_argument("--width", type=int, default=base.DEFAULT_TARGET_SHAPE[1])
    parser.add_argument("--depth", type=int, default=base.DEFAULT_TARGET_SHAPE[2])
    parser.add_argument("--lr-split", choices=["midline", "valley"], default="valley")
    parser.add_argument("--images", nargs="+", default=list(base.DEFAULT_IMAGES))
    parser.add_argument("--keep-csv", type=Path, nargs="+", default=[DUKE_MAPPING_CSV])
    parser.add_argument("--all", action="store_true", help="Process all cases regardless of duke_mapping.csv.")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--debug-single", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    target_shape = (int(args.height), int(args.width), int(args.depth))
    slab_params = None
    gauss_params = None
    if args.mode == "slab":
        slab_params = dict(
            num_slabs=int(args.num_slabs),
            slab_size=int(args.slab_size),
            overlap=int(args.overlap),
            pad_mode=str(args.pad_mode),
        )
        default_out = DUKE_ROOT / (
            f"final_cropped_and_masked_slabs_n{args.num_slabs}_s{args.slab_size}_o{args.overlap}"
        )
    elif args.mode == "gauss":
        gauss_params = dict(
            num_slices=int(args.gauss_slices),
            sigma=float(args.gauss_sigma),
            edge_threshold=float(args.gauss_edge_threshold),
        )
        default_out = DUKE_ROOT / base._gauss_folder_name(int(args.gauss_slices))
    else:
        default_out = DUKE_ROOT / f"final_cropped_and_masked_data_d{args.depth}"

    out_root = args.out_root if args.out_root is not None else default_out
    keep_uids = None if args.all else load_duke_keep_uids(list(args.keep_csv))

    base.DEBUG_SINGLE = bool(args.debug_single)
    base.NUM_WORKERS = int(args.workers)
    base.main(
        target_shape=target_shape,
        out_root=out_root,
        slab_params=slab_params,
        gauss_params=gauss_params,
        images=tuple(args.images),
        keep_uids=keep_uids,
        force=bool(args.force),
        lr_split=str(args.lr_split),
    )


if __name__ == "__main__":
    main()
