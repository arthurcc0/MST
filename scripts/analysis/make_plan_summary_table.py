"""Generate a publication-ready Word table (.docx) and reduced CSV from cluster summary.xlsx.

Reads ``D:\\Users\\arthur\\Data\\MST_birads4\\cluster_summary\\summary.xlsx`` and writes:
  - ``plan_results_paper_table.docx`` (booktabs-style academic table, Arial)
  - ``plan_results_paper_table.csv``  (reduced flat table)

into the same output directory as ``make_p3_winner_report.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_XLSX = Path(r"D:\Users\arthur\Data\MST_birads4\cluster_summary\summary.xlsx")
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "results-pretrained-oldpenn-on-newpenn"
    / "reports"
    / "P3_staged_v3_b"
)

FONT_NAME = "Arial"
FONT_SIZE_BODY = 9.0
FONT_SIZE_HEADER = 9.5
FONT_SIZE_TITLE = 11.0


def _fmt_mean_ci(
    mean: float | None,
    std: float | None,
    n: int = 5,
    *,
    decimals: int = 3,
    z: float = 1.959963984540054,
) -> str:
    """Format mean [95% CI] for a mean over ``n`` fold/seed AUCs (normal approx)."""
    if mean is None or pd.isna(mean):
        return "—"
    m = float(mean)
    if std is None or pd.isna(std) or n <= 1:
        return f"{m:.{decimals}f}"
    half = z * float(std) / np.sqrt(float(n))
    return f"{m:.{decimals}f} [{m - half:.{decimals}f}-{m + half:.{decimals}f}]"


def _set_run_font(run, *, size: float = FONT_SIZE_BODY, bold: bool = False, italic: bool = False, color: tuple[int, int, int] | None = None) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), FONT_NAME)
    rfonts.set(qn("w:hAnsi"), FONT_NAME)
    rfonts.set(qn("w:eastAsia"), FONT_NAME)


def _set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_cell_borders(cell, **kwargs) -> None:
    """Set specific borders on a cell: top, bottom, left, right as (val, sz, color)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right"):
        if edge not in kwargs:
            continue
        spec = kwargs[edge]
        el = tc_borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tc_borders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def _clear_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is not None:
        tbl_pr.remove(borders)
    tbl_borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="nil"/>'
        '  <w:left w:val="nil"/>'
        '  <w:bottom w:val="nil"/>'
        '  <w:right w:val="nil"/>'
        '  <w:insideH w:val="nil"/>'
        '  <w:insideV w:val="nil"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(tbl_borders)


def _get_row(df: pd.DataFrame, exp: str) -> pd.Series:
    sub = df[df["experiment"] == exp]
    if sub.empty:
        raise KeyError(f"Experiment {exp!r} not found in summary.xlsx")
    return sub.iloc[0]


def build_structured_rows(df: pd.DataFrame) -> list[dict]:
    """Assemble ordered, paper-friendly phase sections and rows from summary.xlsx."""
    out: list[dict] = []

    def banner(title: str) -> None:
        out.append({"kind": "banner", "title": title})

    def add(
        phase: str,
        config: str,
        details: str,
        val_mean: float | None,
        val_std: float | None,
        notes: str = "",
        *,
        highlight: bool = False,
        exp_id: str = "",
    ) -> None:
        out.append(
            {
                "kind": "row",
                "phase": phase,
                "experiment": exp_id,
                "config": config,
                "details": details,
                "val_auc_mean": val_mean,
                "val_auc_std": val_std,
                "val_auc_str": _fmt_mean_ci(val_mean, val_std, n=5, decimals=3),
                "notes": notes,
                "highlight": highlight,
            }
        )

    def from_exp(phase: str, exp: str, config: str, details: str, notes: str = "", *, highlight: bool = False) -> None:
        r = _get_row(df, exp)
        add(
            phase,
            config,
            details,
            r["val_auc_mean"],
            r["val_auc_std"],
            notes,
            highlight=highlight,
            exp_id=exp,
        )

    # Phase 1 — Training strategy
    banner("Phase 1 — Training Strategy (DINOv2-S, 32 MIP slabs)")
    from_exp("Phase 1", "P1_stage1_on_newpenn", "Stage 1 only (pretraining → BI-RADS 4 val)", "No BI-RADS 4 fine-tuning", "Baseline transfer")
    from_exp("Phase 1", "P1_joint_s", "Joint training (pretraining + BI-RADS 4)", "Single stage, pooled train", "Higher fold variance")
    from_exp("Phase 1", "P1_staged_s", "Staged training (pretraining → BI-RADS 4)", "Unfreeze 2, LR 1e-5 / 1e-6", "Selected", highlight=True)

    # Phase 2 — Input representation & tissue weighting
    banner("Phase 2 — Input Representation & Tissue Weighting (DINOv2-S, Staged)")
    from_exp("Phase 2", "P1_staged_s", "32 MIP slabs, tissue weight ON", "3 slices/slab (96 z-span)", "Selected (from P1)", highlight=True)
    from_exp("Phase 2", "P2b_staged_s_mip_weightOff", "32 MIP slabs, tissue weight OFF", "3 slices/slab (96 z-span)", "Ties; weight ON kept")
    from_exp("Phase 2", "P2_staged_s_slabs40", "40 MIP slabs, tissue weight ON", "3 slices/slab (120 z-span)", "")
    from_exp("Phase 2", "P2_staged_s_raw96", "96 contiguous raw slices, weight ON", "Matches 32-slab z-span", "")
    from_exp("Phase 2", "P2b_staged_s_raw96_weightOff", "96 contiguous raw slices, weight OFF", "Matches 32-slab z-span", "")
    from_exp("Phase 2", "P2_staged_s_raw120", "120 contiguous raw slices, weight ON", "Matches 40-slab z-span", "")
    from_exp("Phase 2", "P2_staged_s_gauss32", "32 Gaussian-sampled slices, weight ON", "N(center, σ=20)", "")
    from_exp("Phase 2", "P2b_staged_s_gauss32_weightOff", "32 Gaussian-sampled slices, weight OFF", "N(center, σ=20)", "")

    # Phase 3 — Backbone family & size
    banner("Phase 3 — Backbone Family & Size (Staged, 32 MIP slabs)")
    from_exp("Phase 3", "P1_staged_s", "DINOv2-S", "ViT-Small (from P1)", "")
    from_exp("Phase 3", "P3_staged_b", "DINOv2-B", "ViT-Base", "")
    from_exp("Phase 3", "P3_staged_l", "DINOv2-L", "ViT-Large", "")
    from_exp("Phase 3", "P3_staged_v3_s", "DINOv3-S", "ViT-Small", "")
    from_exp("Phase 3", "P3_staged_v3_b", "DINOv3-B", "ViT-Base", "Selected (lowest SD)", highlight=True)
    from_exp("Phase 3", "P3_staged_v3_l", "DINOv3-L", "ViT-Large", "")

    # Phase 4 — Loss function
    banner("Phase 4 — Loss Function (DINOv3-B, Staged, 32 MIP slabs)")
    from_exp("Phase 4", "P3_staged_v3_b", "Balanced cross-entropy", "Inverse class weights", "Selected (from P3)", highlight=True)
    from_exp("Phase 4", "P4_staged_v3_b_ceNoWeight", "Unweighted cross-entropy", "No class weights", "")
    from_exp("Phase 4", "P4_staged_v3_b_focal_g2.0_abalanced", "Focal loss", "γ = 2.0, balanced α", "")

    # Phase 5 — Fine-tuning depth & learning rate
    banner("Phase 5 — Fine-Tuning Depth & Learning Rate (DINOv3-B, Balanced CE)")
    p5_specs = [
        ("P5_staged_v3_b_unfrz0_lr1e-05_enc1e-06", "Unfreeze 0 (head only)", "Head 1e-5, Enc frozen", "", False),
        ("P5_staged_v3_b_unfrz0_lr0.0001_enc1e-06", "Unfreeze 0 (head only)", "Head 1e-4, Enc frozen", "", False),
        ("P5_staged_v3_b_unfrz1_lr1e-05_enc1e-06", "Unfreeze 1 block", "Head 1e-5, Enc 1e-6", "Tied → tested in P6", False),
        ("P3_staged_v3_b", "Unfreeze 2 blocks", "Head 1e-5, Enc 1e-6", "Selected (from P3)", True),
        ("P5_staged_v3_b_unfrz2_lr1e-06_enc1e-06", "Unfreeze 2 blocks", "Head 1e-6, Enc 1e-6", "", False),
        ("P5_staged_v3_b_unfrz2_lr1e-05_enc1e-05", "Unfreeze 2 blocks", "Head 1e-5, Enc 1e-5", "", False),
        ("P5_staged_v3_b_unfrz2_lr0.0001_enc1e-06", "Unfreeze 2 blocks", "Head 1e-4, Enc 1e-6", "", False),
        ("P5_staged_v3_b_unfrz2_lr0.0001_enc1e-05", "Unfreeze 2 blocks", "Head 1e-4, Enc 1e-5", "", False),
        ("P5_staged_v3_b_unfrz4_lr1e-05_enc1e-06", "Unfreeze 4 blocks", "Head 1e-5, Enc 1e-6", "", False),
        ("P5_staged_v3_b_unfrz4_lr1e-05_enc1e-05", "Unfreeze 4 blocks", "Head 1e-5, Enc 1e-5", "", False),
        ("P5_staged_v3_b_unfrz4_lr0.0001_enc1e-06", "Unfreeze 4 blocks", "Head 1e-4, Enc 1e-6", "", False),
        ("P5_staged_v3_b_unfrz4_lr0.0001_enc1e-05", "Unfreeze 4 blocks", "Head 1e-4, Enc 1e-5", "", False),
    ]
    for exp, cfg, det, note, hi in p5_specs:
        from_exp("Phase 5", exp, cfg, det, note, highlight=hi)

    # Phase 6 — Seed stability (5 seeds each: 1, 42, 64, 101, 123)
    banner("Phase 6 — Seed Stability Across 5 Seeds (1, 42, 64, 101, 123)")
    u1_exps = [
        "P6_staged_v3_b_unfrz1_lr1e-05_enc1e-06_seed1",
        "P6_staged_v3_b_unfrz1_lr1e-05_enc1e-06_seed42",
        "P6_staged_v3_b_unfrz1_lr1e-05_enc1e-06_seed64",
        "P6_staged_v3_b_unfrz1_lr1e-05_enc1e-06_seed101",
        "P5_staged_v3_b_unfrz1_lr1e-05_enc1e-06",  # seed 123
    ]
    u2_exps = [
        "P6_staged_v3_b_unfrz2_lr1e-05_enc1e-06_seed1",
        "P6_staged_v3_b_unfrz2_lr1e-05_enc1e-06_seed42",
        "P6_staged_v3_b_unfrz2_lr1e-05_enc1e-06_seed64",
        "P6_staged_v3_b_unfrz2_lr1e-05_enc1e-06_seed101",
        "P3_staged_v3_b",  # seed 123
    ]
    for label, exps, hi, note_prefix in (
        ("Unfreeze 1 block (5-seed mean)", u1_exps, False, "Range"),
        ("Unfreeze 2 blocks (5-seed mean)", u2_exps, True, "Frozen; range"),
    ):
        vals = [float(_get_row(df, e)["val_auc_mean"]) for e in exps]
        add(
            "Phase 6",
            label,
            "Head 1e-5, Enc 1e-6 (5 × 5 folds)",
            float(np.mean(vals)),
            float(np.std(vals, ddof=1)),
            f"{note_prefix} {min(vals):.3f}–{max(vals):.3f}",
            highlight=hi,
            exp_id=",".join(exps),
        )

    # Phase 7 — Pretraining ablation (formerly Phase 8 in plan.yaml)
    banner("Phase 7 — Pretraining Ablation (Frozen DINOv3-B Recipe)")
    from_exp(
        "Phase 7",
        "P3_stage1_oldpenn_v3_b",
        "Stage 1 DINOv3-B (old-Penn val)",
        "In-domain pretraining val; not BI-RADS 4",
        "5-fold old-Penn trainval",
    )
    from_exp("Phase 7", "P8_stage2_only_v3_b", "Stage 2 only (hub → BI-RADS 4)", "No pretraining stage", "")
    from_exp("Phase 7", "P8_stage1_only_v3_b", "Stage 1 only (pretraining → BI-RADS 4 val)", "Zero-shot transfer; no BI-RADS 4 FT", "")
    from_exp("Phase 7", "P3_staged_v3_b", "Both stages (pretraining → BI-RADS 4)", "Full staged recipe (from P3)", "Best overall", highlight=True)

    return out


def write_paper_docx(rows: list[dict], out_path: Path) -> None:
    doc = Document()

    # Compact margins so the 4-column table fits comfortably on portrait page
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(FONT_SIZE_BODY)

    # Caption above table (journal convention)
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(6)
    r_lbl = cap.add_run("Table X. ")
    _set_run_font(r_lbl, size=FONT_SIZE_TITLE, bold=True)
    r_txt = cap.add_run(
        "Sequential model-selection and ablation results across experimental phases "
        "(5-fold inner-validation ROC AUC, mean [95% CI])."
    )
    _set_run_font(r_txt, size=FONT_SIZE_TITLE, bold=False)

    headers = ["Configuration / Comparison", "Key Setting(s)", "Val AUC (mean [95% CI])", "Notes / Outcome"]
    col_widths = [Inches(2.35), Inches(2.05), Inches(1.30), Inches(1.50)]

    table = doc.add_table(rows=1 + len(rows), cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _clear_table_borders(table)

    # Header row (booktabs: thick top rule, medium bottom rule)
    hdr_cells = table.rows[0].cells
    # Repeat header across page breaks
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))

    for j, (text, width) in enumerate(zip(headers, col_widths)):
        cell = hdr_cells[j]
        cell.width = width
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        _set_cell_borders(
            cell,
            top=("single", 12, "1A202C"),
            bottom=("single", 8, "1A202C"),
            left=None,
            right=None,
        )
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 2 else WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        _set_run_font(run, size=FONT_SIZE_HEADER, bold=True, color=(26, 32, 44))

    total_rows = len(rows)
    for idx, item in enumerate(rows):
        tr = table.rows[idx + 1]
        is_last = idx == total_rows - 1
        # Prevent splitting a single row across pages
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

        if item["kind"] == "banner":
            merged = tr.cells[0].merge(tr.cells[3])
            merged.width = sum(col_widths, Inches(0))
            merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(merged, "EDF2F7")
            _set_cell_margins(merged, top=65, bottom=65, left=80, right=80)
            _set_cell_borders(
                merged,
                top=("single", 4, "CBD5E0") if idx > 0 else None,
                bottom=("single", 4, "CBD5E0"),
                left=None,
                right=None,
            )
            p = merged.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(item["title"])
            _set_run_font(run, size=FONT_SIZE_BODY, bold=True, color=(26, 32, 44))
            continue

        hi = bool(item.get("highlight"))
        vals = [item["config"], item["details"], item["val_auc_str"], item["notes"]]
        for j, (text, width) in enumerate(zip(vals, col_widths)):
            cell = tr.cells[j]
            cell.width = width
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=48, bottom=48, left=80, right=80)
            if hi:
                _set_cell_shading(cell, "F7FAFC")
            _set_cell_borders(
                cell,
                top=None,
                bottom=("single", 12, "1A202C") if is_last else ("single", 2, "E2E8F0"),
                left=None,
                right=None,
            )
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 2 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            _set_run_font(
                run,
                size=FONT_SIZE_BODY,
                bold=(hi and j in (0, 2)),
                color=(15, 23, 42) if hi else (30, 41, 59),
            )

    # Footnote below table
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    fn.paragraph_format.space_after = Pt(0)
    r_fn = fn.add_run(
        "Notes: All Phase 1–7 configurations were ranked strictly on 5-fold inner-validation "
        "ROC AUC (Folds 1–5) under a locked outer holdout (Fold 1, n = 205); the locked test set "
        "was not used for model selection. Bold rows indicate the configuration carried forward "
        "from each phase. Values are mean [95% CI] of the mean over n = 5 folds "
        "(normal approximation: mean ± 1.96·SD/√n). In Phase 6, the same format is used "
        "across five random seeds (1, 42, 64, 101, 123), each evaluated over 5 inner folds. "
        "Paired DeLong tests for selected phase contrasts (same-fold UIDs) are in "
        "plan_delong_tests.docx / .csv when per-fold predict CSVs are available "
        "(scripts/analysis/plan_delong_tests.py). "
        "Abbreviations: MIP = maximum intensity projection; CE = cross-entropy; LR = learning rate (head / encoder)."
    )
    _set_run_font(r_fn, size=8.0, italic=True, color=(71, 85, 105))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-style summary table from cluster summary.xlsx.")
    parser.add_argument("--summary-xlsx", type=Path, default=DEFAULT_SUMMARY_XLSX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    df = pd.read_excel(args.summary_xlsx, sheet_name="Sheet1")
    rows = build_structured_rows(df)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docx_path = out_dir / "plan_results_paper_table.docx"
    try:
        write_paper_docx(rows, docx_path)
    except PermissionError:
        docx_path = out_dir / "plan_results_paper_table_new.docx"
        write_paper_docx(rows, docx_path)

    csv_rows = [
        {
            "Phase": r["phase"],
            "Configuration": r["config"],
            "Key Settings": r["details"],
            "Val AUC (mean [95% CI])": r["val_auc_str"],
            "Val AUC Mean": round(float(r["val_auc_mean"]), 4) if pd.notna(r["val_auc_mean"]) else "",
            "Val AUC SD": round(float(r["val_auc_std"]), 4) if pd.notna(r["val_auc_std"]) else "",
            "Notes": r["notes"],
            "Selected": "Yes" if r["highlight"] else "",
        }
        for r in rows
        if r["kind"] == "row"
    ]
    csv_path = out_dir / "plan_results_paper_table.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"Wrote {docx_path}")
    print(f"Wrote {csv_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
