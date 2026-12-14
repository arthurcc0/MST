"""Render native-resolution DUKE pre-contrast slices with GT Annotation_Boxes.

Duke ``Annotation_Boxes.xlsx`` indices are 1-based (MATLAB-style) on the original
NPZ grid ``(row, col, slice)``. Step1 writes NIfTI after ``rot90_k=1`` on axes
(0, 1), so this script loads ``pre.nii.gz`` (unmasked) and undoes that rotation
before drawing boxes. Prefer ``pre`` over ``post``: post may be breast-masked.

Example::

    python scripts/analysis/render_duke_gt_boxes.py --limit 5
    python scripts/analysis/render_duke_gt_boxes.py --limit 5 --with-attention
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from tqdm import tqdm

DEFAULT_ANN_XLSX = Path(r"D:\Users\arthur\Data\DUKE\Annotation_Boxes.xlsx")
DEFAULT_DATA_ROOT = Path(r"D:\Users\arthur\Data\DUKE\preprocessed\data")
DEFAULT_SPLIT_CSV = Path(r"D:\Users\arthur\Data\DUKE\duke_test_datasplit.csv")
DEFAULT_ATTN_DIR = Path(
    r"D:\Users\arthur\Data\DUKE\predictions_stage1"
    r"\results-pretrained-oldpenn-on-newpenn\PENN"
    r"\P3_stage1_oldpenn_b_f0_vitb_reg\attention-rotated"
)
DEFAULT_OUT_DIR = Path(
    r"D:\Users\arthur\Data\DUKE\predictions_stage1"
    r"\results-pretrained-oldpenn-on-newpenn\PENN"
    r"\P3_stage1_oldpenn_b_f0_vitb_reg\gt_bbox_native"
)
# Matches scripts/preprocessing/duke/step1_npz2nifti.py ROT90_K default.
DEFAULT_UNDO_ROT90_K = 1
DEFAULT_SERIES = "pre"

_ATTN_STEM_RE = re.compile(
    r"^(?P<uid>Breast_MRI_\d+_(?:left|right))_(?P<label>\w+)_(?P<score>\d+\.\d+)_overlay\.png$",
    re.IGNORECASE,
)


def _box_0based(row: pd.Series) -> dict[str, int]:
    """Convert 1-based Annotation_Boxes row to inclusive 0-based indices."""
    return {
        "row0": int(row["Start Row"]) - 1,
        "row1": int(row["End Row"]) - 1,
        "col0": int(row["Start Column"]) - 1,
        "col1": int(row["End Column"]) - 1,
        "sl0": int(row["Start Slice"]) - 1,
        "sl1": int(row["End Slice"]) - 1,
    }


def _window_slice(sl: np.ndarray) -> tuple[float, float]:
    lo = float(np.percentile(sl, 1))
    hi = float(np.percentile(sl, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(sl)), float(np.max(sl) + 1e-6)
    return lo, hi


def load_volume_annotation_space(
    nifti_path: Path,
    *,
    undo_rot90_k: int = DEFAULT_UNDO_ROT90_K,
) -> np.ndarray:
    """Load NIfTI and undo step1 rot90 so axes match Annotation_Boxes (row, col, slice)."""
    vol = nib.load(str(nifti_path)).get_fdata(dtype=np.float32)
    if undo_rot90_k:
        # step1 used np/torch rot90(k=+undo, axes=(0,1)); invert with negative k.
        vol = np.ascontiguousarray(np.rot90(vol, k=-int(undo_rot90_k), axes=(0, 1)))
    return vol


def _display_xy(vol_rcs: np.ndarray, z: int) -> np.ndarray:
    """Return (row, col) image for imshow; vol axes are (row, col, slice)."""
    return np.asarray(vol_rcs[:, :, z], dtype=np.float32)


def _add_box(ax, box: dict[str, int], *, color: str = "lime", lw: float = 1.5) -> None:
    ax.add_patch(
        Rectangle(
            (box["col0"], box["row0"]),
            box["col1"] - box["col0"],
            box["row1"] - box["row0"],
            fill=False,
            edgecolor=color,
            linewidth=lw,
        )
    )


def _box_fits(vol: np.ndarray, box: dict[str, int]) -> bool:
    """True if box fits volume with axes (row, col, slice)."""
    return bool(
        0 <= box["row0"] <= box["row1"] < vol.shape[0]
        and 0 <= box["col0"] <= box["col1"] < vol.shape[1]
        and 0 <= box["sl0"] <= box["sl1"] < vol.shape[2]
    )


def render_mid_slice(
    vol: np.ndarray,
    box: dict[str, int],
    *,
    patient_id: str,
    series: str,
    out_path: Path,
    dpi: int = 140,
) -> int:
    """Save native mid-box axial slice with GT rectangle. Returns z used."""
    z = int((box["sl0"] + box["sl1"]) // 2)
    z = int(np.clip(z, 0, vol.shape[2] - 1))
    sl = _display_xy(vol, z)
    vmin, vmax = _window_slice(sl)

    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
    _add_box(ax, box)
    ax.set_title(
        f"{patient_id}  {series}  z={z + 1}/{vol.shape[2]}  "
        f"shape={vol.shape[0]}x{vol.shape[1]}x{vol.shape[2]}",
        fontsize=10,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return z


def render_box_montage(
    vol: np.ndarray,
    box: dict[str, int],
    *,
    patient_id: str,
    series: str = "pre",
    out_path: Path,
    n_panels: int = 5,
    dpi: int = 120,
) -> None:
    """Save a few native slices spanning the annotated box extent."""
    zs = np.unique(
        np.linspace(box["sl0"], box["sl1"], num=max(int(n_panels), 1), dtype=int)
    )
    zs = [int(np.clip(z, 0, vol.shape[2] - 1)) for z in zs]
    n = len(zs)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
    if n == 1:
        axes = [axes]
    for ax, z in zip(axes, zs):
        sl = _display_xy(vol, z)
        vmin, vmax = _window_slice(sl)
        ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
        _add_box(ax, box, lw=1.2)
        ax.set_title(f"z={z + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{patient_id}  GT box slices (native {series})", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _index_attention_overlays(attn_dir: Path) -> dict[str, Path]:
    """Map UID -> product attention overlay PNG."""
    out: dict[str, Path] = {}
    if not attn_dir.is_dir():
        return out
    for p in attn_dir.glob("*_overlay.png"):
        m = _ATTN_STEM_RE.match(p.name)
        if m:
            out[m.group("uid")] = p
    return out


def render_compare(
    vol: np.ndarray,
    box: dict[str, int],
    *,
    uid: str,
    patient_id: str,
    series: str = "pre",
    attn_png: Path,
    out_path: Path,
    score: float | None = None,
    hit: bool | None = None,
    dpi: int = 130,
) -> None:
    """Side-by-side: native pre+GT box | Stage1 attention overlay."""
    z = int(np.clip((box["sl0"] + box["sl1"]) // 2, 0, vol.shape[2] - 1))
    sl = _display_xy(vol, z)
    vmin, vmax = _window_slice(sl)
    attn = plt.imread(str(attn_png))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
    axes[0].imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
    _add_box(axes[0], box)
    axes[0].set_title(
        f"Native {series} + GT box\n{patient_id}  z={z + 1}  "
        f"{vol.shape[0]}x{vol.shape[1]}",
        fontsize=10,
    )
    axes[0].axis("off")

    axes[1].imshow(attn)
    tag = ""
    if hit is not None:
        tag = "  HIT" if hit else "  MISS"
    sc = f"  score={score:.3f}" if score is not None and np.isfinite(score) else ""
    axes[1].set_title(f"Stage1 attention (model slab){sc}{tag}\n{uid}", fontsize=10)
    axes[1].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _patient_id_from_uid(uid: str) -> str:
    return uid.rsplit("_", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw Duke Annotation_Boxes on native pre-contrast volumes."
    )
    parser.add_argument("--ann-xlsx", type=Path, default=DEFAULT_ANN_XLSX)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--series",
        type=str,
        default=DEFAULT_SERIES,
        choices=("pre", "post"),
        help="NIfTI series basename under each patient folder (default: pre).",
    )
    parser.add_argument(
        "--undo-rot90-k",
        type=int,
        default=DEFAULT_UNDO_ROT90_K,
        help="Undo this many rot90 steps from step1_npz2nifti (default: 1).",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=DEFAULT_SPLIT_CSV,
        help="If set, only render PatientIDs / UIDs present in this split.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--attn-dir", type=Path, default=DEFAULT_ATTN_DIR)
    parser.add_argument(
        "--with-attention",
        action="store_true",
        help="Also write side-by-side native+box vs attention overlay panels.",
    )
    parser.add_argument(
        "--montage",
        action="store_true",
        help="Also write a multi-slice montage through each GT box.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max patients (0 = all).")
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many patients after sorting (use with --limit to page).",
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
        help="Optional results_test.csv for HIT/MISS + score on compare panels.",
    )
    args = parser.parse_args()

    ann = pd.read_excel(args.ann_xlsx)
    ann = ann.set_index("Patient ID", drop=False)

    patient_ids: list[str]
    uid_by_patient: dict[str, str] = {}
    if args.split_csv is not None and Path(args.split_csv).is_file():
        split = pd.read_csv(args.split_csv)
        if "UID" in split.columns:
            for uid in split["UID"].astype(str):
                pid = _patient_id_from_uid(uid)
                uid_by_patient.setdefault(pid, uid)
            patient_ids = sorted(uid_by_patient.keys())
        elif "PatientID" in split.columns:
            patient_ids = sorted(split["PatientID"].astype(str).unique().tolist())
        else:
            raise SystemExit(f"Split CSV missing UID/PatientID: {args.split_csv}")
    else:
        patient_ids = sorted(ann["Patient ID"].astype(str).unique().tolist())

    offset = max(int(args.offset), 0)
    if offset:
        patient_ids = patient_ids[offset:]
    if args.limit and args.limit > 0:
        patient_ids = patient_ids[: int(args.limit)]

    scores: dict[str, float] = {}
    hits: dict[str, bool] = {}
    results_csv = args.results_csv
    if results_csv is None:
        cand = args.attn_dir.parent / "results_test.csv"
        if cand.is_file():
            results_csv = cand
    if results_csv is not None and Path(results_csv).is_file():
        rdf = pd.read_csv(results_csv)
        for _, r in rdf.iterrows():
            uid = str(r["UID"])
            scores[uid] = float(r["NN_pred"])
            if "NN" in rdf.columns:
                hits[uid] = int(r["NN"]) == 1

    attn_map = _index_attention_overlays(args.attn_dir) if args.with_attention else {}

    out_mid = args.out_dir / "mid_slice"
    out_mont = args.out_dir / "montage"
    out_cmp = args.out_dir / "compare_attention"
    out_mid.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_miss_vol = 0
    n_miss_ann = 0
    n_cmp = 0
    series = str(args.series)
    for pid in tqdm(patient_ids, desc="GT boxes"):
        if pid not in ann.index:
            n_miss_ann += 1
            continue
        vol_path = args.data_root / pid / f"{series}.nii.gz"
        if not vol_path.is_file():
            n_miss_vol += 1
            continue

        row = ann.loc[pid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        box = _box_0based(row)
        vol = load_volume_annotation_space(
            vol_path, undo_rot90_k=int(args.undo_rot90_k)
        )

        if not _box_fits(vol, box):
            print(
                f"Warning: box out of bounds for {pid}: box={box} shape={vol.shape}"
            )
            continue

        render_mid_slice(
            vol,
            box,
            patient_id=pid,
            series=series,
            out_path=out_mid / f"{pid}_{series}_gtbox.png",
        )
        if args.montage:
            render_box_montage(
                vol,
                box,
                patient_id=pid,
                series=series,
                out_path=out_mont / f"{pid}_{series}_gtbox_montage.png",
            )

        if args.with_attention:
            uid = uid_by_patient.get(pid)
            if uid and uid in attn_map:
                render_compare(
                    vol,
                    box,
                    uid=uid,
                    patient_id=pid,
                    series=series,
                    attn_png=attn_map[uid],
                    out_path=out_cmp / f"{uid}_native_vs_attention.png",
                    score=scores.get(uid),
                    hit=hits.get(uid),
                )
                n_cmp += 1

        n_ok += 1

    meta = {
        "n_requested": len(patient_ids),
        "n_rendered": n_ok,
        "n_missing_annotation": n_miss_ann,
        "n_missing_volume": n_miss_vol,
        "n_compare_attention": n_cmp,
        "ann_xlsx": str(args.ann_xlsx),
        "data_root": str(args.data_root),
        "series": series,
        "undo_rot90_k": int(args.undo_rot90_k),
        "out_dir": str(args.out_dir),
        "index_convention": "1-based inclusive (Duke Annotation_Boxes) -> 0-based numpy",
        "volume_axes": "(row, col, slice) after undoing step1 rot90",
    }
    import json

    with open(args.out_dir / "render_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Rendered {n_ok}/{len(patient_ids)} native GT-box mid-slices -> {out_mid}"
    )
    if args.with_attention:
        print(f"Attention compare panels: {n_cmp} -> {out_cmp}")
    if args.montage:
        print(f"Montages -> {out_mont}")


if __name__ == "__main__":
    main()
