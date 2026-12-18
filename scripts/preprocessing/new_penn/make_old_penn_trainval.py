"""Old-Penn train/val only (no test): more data for stage 1 and the joint graft.

Uses unique exams from ``old_penn_datasplit_noNewPenn.csv`` (new-Penn patients
already dropped). Patient-grouped 5-fold inner CV (no held-out old-Penn test):
for each ``Fold=k``, ``Split=val`` is inner group ``k`` and the rest are train.
Fold 0 matches the historical single-split CSV (inner group 0 = val).
``make_joint_datasplit --old-source-fold 0`` should keep reusing fold 0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3_create_split import (
    COL_LABEL,
    COL_PATIENT,
    N_FOLDS,
    RANDOM_STATE_INNER,
    _cv_stratum,
    _greedy_group_folds,
)

OUT_ROOT = Path(r"D:\Users\arthur\Data\MST_birads4")
SOURCE_CSV = OUT_ROOT / "old_penn_datasplit_noNewPenn.csv"
OUTPUT_CSV = OUT_ROOT / "old_penn_datasplit_trainval.csv"


def make_old_penn_trainval(
    source_csv: Path = SOURCE_CSV,
    output_csv: Path = OUTPUT_CSV,
) -> pd.DataFrame:
    src = pd.read_csv(source_csv, dtype=str)
    df = src.drop_duplicates("UID").copy()
    df["Malignant"] = pd.to_numeric(df["Malignant"])
    lab = COL_LABEL if COL_LABEL in df.columns else "label"
    df["_stratum"] = [
        _cv_stratum(lab_i, mal) for lab_i, mal in zip(df[lab], df["Malignant"])
    ]
    inner = _greedy_group_folds(
        df,
        COL_PATIENT,
        "_stratum",
        n_splits=N_FOLDS,
        random_state=RANDOM_STATE_INNER,
    )
    df["_inner"] = df[COL_PATIENT].astype(str).str.strip().map(inner)

    parts: list[pd.DataFrame] = []
    for fold in range(N_FOLDS):
        part = df.drop(columns=["_stratum"]).copy()
        part["Split"] = "train"
        part.loc[part["_inner"] == fold, "Split"] = "val"
        part["Fold"] = fold
        parts.append(part.drop(columns=["_inner"]))
    out = pd.concat(parts, ignore_index=True)
    out["Malignant"] = pd.to_numeric(out["Malignant"]).astype("Int64")

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)

    print(f"Source:  {source_csv}")
    print(f"Wrote:   {output_csv}  ({out['UID'].nunique()} unique exams × {N_FOLDS} folds)")
    print(out.groupby(["Fold", "Split"]).size().to_string())
    print("\nLabels by fold/split:")
    print(pd.crosstab([out["Fold"], out["Split"]], out[lab], margins=True).to_string())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, default=SOURCE_CSV)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    args = parser.parse_args()
    make_old_penn_trainval(args.source_csv, args.output_csv)


if __name__ == "__main__":
    main()
