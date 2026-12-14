"""Build ``duke_mapping.csv`` from DUKE Clinical_and_Other_Features.xlsx.

Mirrors ``scripts/preprocessing/new_penn/new_penn_mapping.py`` so downstream
steps (step1_npz2nifti -> step2a_calc_sub -> step2b_apply_mask_split) follow
the exact same contract as ``new_penn``.

Filtering rules
---------------
- Patient ID is in column 0 (row 2 = header, row 3 = value descriptions,
  data starts at row 4).
- Keeps only cases where:
    1. ``Tumor Location`` is stated as ``L`` or ``R``.
    2. A matching ``<PatientID>.npz`` exists in ``NPZ_DIR``.
    3. A matching ``<PatientID>.npy`` breast mask exists in ``MASK_DIR``.
- All DUKE cases are malignant (``label = 'malignant'``, ``GT = 1``).
- Preserves ``Histologic type`` (numeric code + decoded string) and
  ``For Other Side If Bilateral`` for future stratification.
- ``laterality`` follows the new_penn convention: ``'left'``, ``'right'``,
  or ``'bilateral'`` (if ``For Other Side If Bilateral`` is also L/R).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

DEFAULT_OUT_ROOT = Path(r"D:\Users\arthur\Data\DUKE")
DEFAULT_NPZ_DIR = DEFAULT_OUT_ROOT / "DUKE_biascorrected" / "n4bc"
DEFAULT_MASK_DIR = DEFAULT_OUT_ROOT / "duke_masks_all" / "breast"
DEFAULT_CLINICAL_XLSX = DEFAULT_OUT_ROOT / "Clinical_and_Other_Features.xlsx"
DEFAULT_OUT_CSV = DEFAULT_OUT_ROOT / "duke_mapping.csv"

HISTOLOGIC_TYPE_MAP = {
    0: "DCIS",
    1: "ductal",
    2: "lobular",
    3: "metaplastic",
    4: "LCIS",
    5: "tubular",
    6: "mixed",
    7: "micropapillary",
    8: "colloid",
    9: "mucinous",
    10: "medullary",
}


def _decode_histologic(val) -> tuple[int | None, str]:
    if pd.isna(val):
        return None, ""
    try:
        code = int(float(val))
    except (TypeError, ValueError):
        return None, str(val).strip()
    return code, HISTOLOGIC_TYPE_MAP.get(code, f"code_{code}")


def build_mapping(
    clinical_xlsx: Path = DEFAULT_CLINICAL_XLSX,
    npz_dir: Path = DEFAULT_NPZ_DIR,
    mask_dir: Path = DEFAULT_MASK_DIR,
    out_csv: Path = DEFAULT_OUT_CSV,
    seed: int = 42,
) -> pd.DataFrame:
    # Row 2 (index 1) = column names; row 3 (index 2) = value descriptions; data starts at row 4.
    df = pd.read_excel(clinical_xlsx, header=1).iloc[1:].reset_index(drop=True)
    rng = random.Random(seed)

    id_col = df.columns[0]
    loc_col = "Tumor Location"
    bilat_col = "For Other Side If Bilateral"
    hist_col = "Histologic type"

    rows = []
    skipped_no_lat = 0
    skipped_no_npz = 0
    skipped_no_mask = 0

    for _, r in df.iterrows():
        pid = str(r[id_col]).strip()
        if not pid or pid.lower() == "nan":
            continue

        loc = str(r[loc_col]).strip().upper() if pd.notna(r[loc_col]) else ""
        if loc not in {"L", "R"}:
            skipped_no_lat += 1
            continue

        other = str(r[bilat_col]).strip().upper() if pd.notna(r.get(bilat_col)) else ""
        is_bilateral = other in {"L", "R"} and other != loc
        if is_bilateral:
            laterality = rng.choice(["left", "right"])
        else:
            laterality = "left" if loc == "L" else "right"

        npz_path = npz_dir / f"{pid}.npz"
        if not npz_path.is_file():
            skipped_no_npz += 1
            continue

        mask_path = mask_dir / f"{pid}.npy"
        if not mask_path.is_file():
            skipped_no_mask += 1
            continue

        hist_code, hist_name = _decode_histologic(r.get(hist_col))
        rows.append(
            {
                "UID": f"{pid}_{laterality}",
                "PatientID": pid,
                "npz_path": str(npz_path),
                "mask_path": str(mask_path),
                "tumor_location": loc,
                "other_side_if_bilateral": other if other in {"L", "R"} else "",
                "is_bilateral": is_bilateral,
                "laterality": laterality,
                "histologic_type_code": hist_code if hist_code is not None else "",
                "histologic_type": hist_name,
                "label": "malignant",
                "GT": 1,
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    print(f"Total rows in Excel:        {len(df)}")
    print(f"Skipped (no L/R location):  {skipped_no_lat}")
    print(f"Skipped (missing .npz):     {skipped_no_npz}")
    print(f"Skipped (missing .npy mask):{skipped_no_mask}")
    print(f"Kept cases:                 {len(out_df)}")
    if not out_df.empty:
        print("Laterality counts:", out_df["laterality"].value_counts().to_dict())
        print("Histologic type counts:", out_df["histologic_type"].value_counts(dropna=False).to_dict())
    print(f"Wrote {out_csv}")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build duke_mapping.csv from Clinical_and_Other_Features.xlsx.")
    parser.add_argument("--clinical-xlsx", type=Path, default=DEFAULT_CLINICAL_XLSX)
    parser.add_argument("--npz-dir", type=Path, default=DEFAULT_NPZ_DIR)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bilateral side selection.")
    args = parser.parse_args()
    build_mapping(args.clinical_xlsx, args.npz_dir, args.mask_dir, args.out_csv, seed=args.seed)


if __name__ == "__main__":
    main()
