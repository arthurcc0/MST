"""Step 3 (DUKE): create an all-test datasplit CSV compatible with ``PENN_Dataset3D``.

All 626 DUKE cases in ``duke_mapping.csv`` are malignant external-test cases,
so every row is assigned ``Fold = 0``, ``Split = 'test'``, ``Malignant = 1``.
Verifies that ``<FINAL_DATA_DIR>/<UID>/sub.nii.gz`` exists on disk.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_DUKE_ROOT = Path(r"D:\Users\arthur\Data\DUKE")
DEFAULT_MAPPING_CSV = DEFAULT_DUKE_ROOT / "duke_mapping.csv"
DEFAULT_FINAL_DIR = DEFAULT_DUKE_ROOT / "final_cropped_and_masked_slabs_n32_s3_o0"
DEFAULT_OUT_CSV = DEFAULT_DUKE_ROOT / "duke_test_datasplit.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create all-test datasplit CSV for DUKE.")
    parser.add_argument("--mapping-csv", type=Path, default=DEFAULT_MAPPING_CSV)
    parser.add_argument("--final-dir", type=Path, default=DEFAULT_FINAL_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    args = parser.parse_args()

    df = pd.read_csv(args.mapping_csv)
    rows = []
    missing = 0
    for _, r in df.iterrows():
        uid = str(r["UID"]).strip()
        sub_path = args.final_dir / uid / "sub.nii.gz"
        if not sub_path.is_file():
            missing += 1
            continue
        rows.append(
            {
                "Fold": 0,
                "Split": "test",
                "UID": uid,
                "PatientID": str(r["PatientID"]).strip(),
                "Malignant": 1,
                "label": "malignant",
                "laterality": str(r["laterality"]).strip(),
                "is_bilateral": bool(r["is_bilateral"]),
                "histologic_type_code": r.get("histologic_type_code", ""),
                "histologic_type": r.get("histologic_type", ""),
            }
        )

    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Verified on disk: {len(out_df)} / {len(df)} (missing: {missing})")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
