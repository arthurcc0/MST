"""DeLong tests for key plan.yaml pairs on shared val (and holdout test if present).

Discovers per-fold ``results_{val|test}.csv`` under a predict-results root by experiment
id (``{exp}_f{fold}`` or ``{exp}_f{fold}_*``). Reports:

- Per-fold AUCs and DeLong-combined p-value (same as ``compare_cv_models`` case-level)
- Optional ensemble DeLong on test (mean ``NN_pred`` per UID across folds)

Example::

    python scripts/analysis/plan_delong_tests.py
    python scripts/analysis/plan_delong_tests.py --results-root D:\\path\\to\\MST_results\\PENN
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parents[1]
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compare_cv_models import case_level, delong_paired, load_paired  # noqa: E402
from mst.utils.delong import delong_roc_test  # noqa: E402

DEFAULT_RESULTS_ROOT = (
    PROJECT_ROOT / "results-pretrained-oldpenn-on-newpenn" / "PENN"
)
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "results-pretrained-oldpenn-on-newpenn"
    / "reports"
    / "P3_staged_v3_b"
)

# Appropriate plan pairs: same datasplit / same fold UIDs when CSVs exist.
PLAN_PAIRS: list[dict] = [
    {
        "phase": "Phase 1",
        "label": "Staged vs joint",
        "a": "P1_staged_s",
        "b": "P1_joint_s",
        "split": "val",
    },
    {
        "phase": "Phase 1",
        "label": "Staged vs stage-1-only transfer",
        "a": "P1_staged_s",
        "b": "P1_stage1_on_newpenn",
        "split": "val",
    },
    {
        "phase": "Phase 3",
        "label": "DINOv3-B vs DINOv2-S (staged)",
        "a": "P3_staged_v3_b",
        "b": "P1_staged_s",
        "split": "val",
    },
    {
        "phase": "Phase 4",
        "label": "Balanced CE vs unweighted CE",
        "a": "P3_staged_v3_b",
        "b": "P4_staged_v3_b_ceNoWeight",
        "split": "val",
    },
    {
        "phase": "Phase 4",
        "label": "Balanced CE vs focal (gamma=2)",
        "a": "P3_staged_v3_b",
        "b": "P4_staged_v3_b_focal_g2.0_abalanced",
        "split": "val",
    },
    {
        "phase": "Phase 7",
        "label": "Both stages vs stage-1-only",
        "a": "P3_staged_v3_b",
        "b": "P8_stage1_only_v3_b",
        "split": "val",
    },
    {
        "phase": "Phase 7",
        "label": "Both stages vs stage-2-only",
        "a": "P3_staged_v3_b",
        "b": "P8_stage2_only_v3_b",
        "split": "val",
    },
    # Locked holdout (P7 naming) for the frozen recipe vs stage-1-only if predicted.
    {
        "phase": "Holdout F0 test",
        "label": "Staged (P7 eval) vs stage-1-only",
        "a": "P7_staged_v3_b_holdoutF0",
        "b": "P8_stage1_only_v3_b",
        "split": "test",
        "ensemble": True,
    },
]


def find_exp_fold_csvs(
    results_root: Path,
    exp_id: str,
    folds: list[int],
    split: str,
) -> list[Path] | None:
    """Return per-fold results CSVs or None if any fold is missing."""
    paths: list[Path] = []
    for fold in folds:
        exact = results_root / f"{exp_id}_f{fold}" / f"results_{split}.csv"
        if exact.is_file():
            paths.append(exact)
            continue
        matches = sorted(results_root.glob(f"{exp_id}_f{fold}_*"))
        found = None
        for d in matches:
            cand = d / f"results_{split}.csv"
            if cand.is_file():
                found = cand
                break
        if found is None:
            return None
        paths.append(found)
    return paths


def ensemble_from_fold_csvs(paths: list[Path]) -> pd.DataFrame:
    parts = []
    for i, p in enumerate(paths):
        df = pd.read_csv(p)[["UID", "GT", "NN_pred"]].drop_duplicates("UID")
        df["fold"] = i
        parts.append(df)
    pool = pd.concat(parts, ignore_index=True)
    return (
        pool.groupby("UID", as_index=False)
        .agg(y=("GT", "first"), score=("NN_pred", "mean"))
    )


def run_pair(
    pair: dict,
    results_root: Path,
    folds: list[int],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    out = {
        "phase": pair["phase"],
        "comparison": pair["label"],
        "exp_a": pair["a"],
        "exp_b": pair["b"],
        "split": pair["split"],
        "status": "missing_csvs",
        "n_folds": 0,
        "n_cases": 0,
        "auc_a_mean": float("nan"),
        "auc_b_mean": float("nan"),
        "delta_auc_mean": float("nan"),
        "p_delong_combined": float("nan"),
        "p_bootstrap": float("nan"),
        "ci_lo": float("nan"),
        "ci_hi": float("nan"),
        "ensemble_auc_a": float("nan"),
        "ensemble_auc_b": float("nan"),
        "ensemble_delta": float("nan"),
        "p_delong_ensemble": float("nan"),
        "note": "",
    }
    paths_a = find_exp_fold_csvs(results_root, pair["a"], folds, pair["split"])
    paths_b = find_exp_fold_csvs(results_root, pair["b"], folds, pair["split"])
    if paths_a is None or paths_b is None:
        missing = []
        if paths_a is None:
            missing.append(pair["a"])
        if paths_b is None:
            missing.append(pair["b"])
        out["note"] = f"Missing fold CSVs for: {', '.join(missing)}"
        return out

    fold_dfs = load_paired(paths_a, paths_b)
    auc_a = np.array([roc_auc_score(f["y"], f["a"]) for f in fold_dfs])
    auc_b = np.array([roc_auc_score(f["y"], f["b"]) for f in fold_dfs])
    cl = case_level(fold_dfs, n_boot=n_boot, seed=seed)
    out.update(
        {
            "status": "ok",
            "n_folds": len(fold_dfs),
            "n_cases": int(cl["n_cases"]),
            "auc_a_mean": float(auc_a.mean()),
            "auc_b_mean": float(auc_b.mean()),
            "delta_auc_mean": float(cl["mean_diff"]),
            "p_delong_combined": float(cl["p_delong"]),
            "p_bootstrap": float(cl["p_boot"]),
            "ci_lo": float(cl["ci"][0]),
            "ci_hi": float(cl["ci"][1]),
            "note": "DeLong combined across folds (paired UIDs); bootstrap CI on mean fold ΔAUC",
        }
    )

    if pair.get("ensemble") or pair["split"] == "test":
        ea = ensemble_from_fold_csvs(paths_a)
        eb = ensemble_from_fold_csvs(paths_b)
        m = ea.merge(eb, on="UID", suffixes=("_a", "_b"))
        if (m["y_a"] != m["y_b"]).any():
            out["note"] += "; ensemble skipped (GT mismatch)"
            return out
        y = m["y_a"].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            out["note"] += "; ensemble skipped (single class)"
            return out
        aucs, p = delong_roc_test(
            y,
            m["score_a"].to_numpy(dtype=float),
            m["score_b"].to_numpy(dtype=float),
        )
        # delong_roc_test returns (aucs array, pvalue array-like)
        pa, pb = float(aucs[0]), float(aucs[1])
        p_val = float(np.asarray(p).reshape(-1)[0])
        out["ensemble_auc_a"] = pa
        out["ensemble_auc_b"] = pb
        out["ensemble_delta"] = pa - pb
        out["p_delong_ensemble"] = p_val
        out["note"] += "; ensemble = mean NN_pred per UID"
    return out


def write_delong_docx(df: pd.DataFrame, out_path: Path) -> None:
    from docx import Document
    from docx.shared import Pt
    from docx.oxml.ns import qn

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(10)
    style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")

    p = doc.add_paragraph()
    r = p.add_run("Table. DeLong tests for plan ablation pairs (paired cases).")
    r.bold = True
    r.font.name = "Arial"
    r.font.size = Pt(11)

    doc.add_paragraph(
        "Primary test: DeLong per fold, combined for the mean fold-AUC difference "
        "(same UIDs within each fold). Ensemble DeLong (holdout test) uses mean "
        "NN_pred per UID across folds when both models have results_test.csv. "
        "Pairs marked missing need synced predict CSVs under the results root."
    )

    cols = [
        "phase",
        "comparison",
        "split",
        "status",
        "auc_a_mean",
        "auc_b_mean",
        "delta_auc_mean",
        "p_delong_combined",
        "ensemble_auc_a",
        "ensemble_auc_b",
        "p_delong_ensemble",
        "note",
    ]
    show = df[cols].copy()
    table = doc.add_table(rows=1 + len(show), cols=len(cols))
    table.style = "Table Grid"
    for j, c in enumerate(cols):
        table.rows[0].cells[j].text = c
    for i, row in enumerate(show.itertuples(index=False), start=1):
        for j, val in enumerate(row):
            if isinstance(val, float):
                if np.isnan(val):
                    text = "—"
                elif cols[j].startswith("p_"):
                    text = f"{val:.4g}"
                else:
                    text = f"{val:.4f}"
            else:
                text = str(val)
            table.rows[i].cells[j].text = text

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_root = Path(args.results_root)
    rows = [
        run_pair(
            pair,
            results_root,
            list(args.folds),
            n_boot=int(args.bootstrap),
            seed=int(args.seed),
        )
        for pair in PLAN_PAIRS
    ]
    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "plan_delong_tests.csv"
    json_path = out_dir / "plan_delong_tests.json"
    docx_path = out_dir / "plan_delong_tests.docx"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    write_delong_docx(df, docx_path)

    n_ok = int((df["status"] == "ok").sum())
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {docx_path}")
    print(f"DeLong pairs ok={n_ok}/{len(df)} (results-root={results_root})")
    for row in rows:
        if row["status"] == "ok":
            print(
                f"  OK  {row['comparison']}: ΔAUC={row['delta_auc_mean']:+.4f} "
                f"p_DeLong={row['p_delong_combined']:.4g}"
            )
        else:
            note = str(row["note"]).encode("ascii", "replace").decode("ascii")
            print(f"  --  {row['comparison']}: {note}")


if __name__ == "__main__":
    main()
