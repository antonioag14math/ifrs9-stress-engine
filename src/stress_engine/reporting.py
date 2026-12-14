from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .audit_store import compute_portfolio_hash
from .basel_capital import compute_cet1_impact
from .ifrs9 import ScenarioECL, compute_scenario_ecl, prepare_portfolio
from .schemas import MacroPath, ScenarioResult, Segment, StressTestConfig, StressTestResult

_NAVY = colors.HexColor("#0F3D6E")
_SLATE = colors.HexColor("#1E293B")
_MUTED = colors.HexColor("#475569")
_LIGHT_BG = colors.HexColor("#F1F5F9")
_BORDER = colors.HexColor("#CBD5E1")
_PASS_BG = colors.HexColor("#DCFCE7")
_PASS_FG = colors.HexColor("#166534")
_FAIL_BG = colors.HexColor("#FEE2E2")
_FAIL_FG = colors.HexColor("#991B1B")

_EXCEL_HEADER_FILL = PatternFill(start_color="0F3D6E", end_color="0F3D6E", fill_type="solid")
_EXCEL_SUBHEADER_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_EXCEL_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_EXCEL_BOLD_FONT = Font(name="Calibri", size=11, bold=True, color="1E293B")
_EXCEL_BODY_FONT = Font(name="Calibri", size=10, color="1E293B")


@dataclass(frozen=True, slots=True)
class _ReportContext:
    generated_at: str
    run_id: str
    portfolio_hash: str
    n_loans: int
    total_ead: float
    baseline_path: MacroPath
    worst_path: MacroPath
    worst_result: ScenarioResult
    baseline_detail: ScenarioECL
    worst_detail: ScenarioECL
    stage_summary: pd.DataFrame
    segment_summary: pd.DataFrame
    loan_sample: pd.DataFrame


def _pick_baseline_path(config: StressTestConfig) -> MacroPath:
    for scenario in config.scenarios:
        if scenario.name.strip().lower() == "baseline":
            return scenario
    return max(config.scenarios, key=lambda s: s.weight)


def _build_report_context(
    portfolio_df: pd.DataFrame,
    config: StressTestConfig,
    result: StressTestResult,
    run_id: str | None = None,
    max_loan_sample: int = 500,
) -> _ReportContext:
    book = prepare_portfolio(portfolio_df)
    total_ead = float(book.ead.sum())
    baseline_path = _pick_baseline_path(config)
    worst_result = max(result.scenarios, key=lambda s: s.ecl)
    worst_path = next(
        (s for s in config.scenarios if s.name == worst_result.name),
        config.scenarios[-1],
    )

    baseline_detail = compute_scenario_ecl(book, baseline_path, config)
    worst_detail = compute_scenario_ecl(book, worst_path, config)

    stage_rows: list[dict[str, object]] = []
    for stage in (1, 2, 3):
        mask = worst_detail.stage == stage
        ead_sum = float(book.ead[mask].sum())
        ecl_sum = float(worst_detail.ecl[mask].sum())
        stage_rows.append(
            {
                "stage": f"Stage {stage}",
                "loan_count": int(mask.sum()),
                "ead_eur": ead_sum,
                "ead_share": ead_sum / total_ead if total_ead > 0 else 0.0,
                "ecl_eur": ecl_sum,
                "coverage_ratio": ecl_sum / ead_sum if ead_sum > 0 else 0.0,
            }
        )
    stage_summary = pd.DataFrame(stage_rows)

    segment_rows: list[dict[str, object]] = []
    for seg in Segment:
        mask = book.segment == seg.value
        ead_sum = float(book.ead[mask].sum())
        base_ecl = float(baseline_detail.ecl[mask].sum())
        worst_ecl = float(worst_detail.ecl[mask].sum())
        segment_rows.append(
            {
                "segment": seg.value,
                "loan_count": int(mask.sum()),
                "ead_eur": ead_sum,
                "avg_pd_ttc": float(book.pd_ttc[mask].mean()) if mask.any() else 0.0,
                "avg_lgd_ttc": float(book.lgd_ttc[mask].mean()) if mask.any() else 0.0,
                "baseline_ecl_eur": base_ecl,
                "worst_ecl_eur": worst_ecl,
                "ecl_delta_eur": worst_ecl - base_ecl,
            }
        )
    segment_summary = pd.DataFrame(segment_rows)

    country_col = (
        portfolio_df["country"].astype(str).to_numpy()
        if "country" in portfolio_df.columns
        else np.full(book.size, "UNKNOWN")
    )
    loan_frame = pd.DataFrame(
        {
            "loan_id": book.loan_id,
            "segment": book.segment,
            "country": country_col,
            "ead_eur": book.ead,
            "pd_ttc": book.pd_ttc,
            "lgd_ttc": book.lgd_ttc,
            "initial_stage": book.initial_stage,
            "stressed_stage": worst_detail.stage,
            "pd_pit_1": worst_detail.pd_pit_1,
            "lgd_pit_1": worst_detail.lgd_pit_1,
            "stressed_ecl_eur": worst_detail.ecl,
        }
    )
    loan_sample = (
        loan_frame.sort_values("stressed_ecl_eur", ascending=False)
        .head(max_loan_sample)
        .reset_index(drop=True)
    )

    return _ReportContext(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        run_id=run_id or "ad-hoc-run",
        portfolio_hash=compute_portfolio_hash(portfolio_df)[:16],
        n_loans=book.size,
        total_ead=total_ead,
        baseline_path=baseline_path,
        worst_path=worst_path,
        worst_result=worst_result,
        baseline_detail=baseline_detail,
        worst_detail=worst_detail,
        stage_summary=stage_summary,
        segment_summary=segment_summary,
        loan_sample=loan_sample,
    )


def _fmt_eur(value: float) -> str:
    return f"EUR {value:,.2f}"


def _fmt_pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def _styled_table(
    data: list[list[str]],
    col_widths: list[float] | None = None,
    right_align_from: int = 1,
) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    commands: list[tuple[object, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 1), (-1, -1), _SLATE),
        ("GRID", (0, 0), (-1, -1), 0.4, _BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if right_align_from < len(data[0]):
        commands.append(("ALIGN", (right_align_from, 0), (-1, -1), "RIGHT"))
    table.setStyle(TableStyle(commands))
    return table


def build_executive_pdf_report(
    portfolio_df: pd.DataFrame,
    config: StressTestConfig,
    result: StressTestResult,
    *,
    run_id: str | None = None,
    output_path: str | Path | None = None,
) -> bytes:
    """Generate a board-ready 2-page PDF Stress Test & IFRS 9 Executive Report."""
    ctx = _build_report_context(portfolio_df, config, result, run_id=run_id)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=_NAVY,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=_MUTED,
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=_NAVY,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=_SLATE,
        spaceAfter=6,
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="IFRS 9 & Basel III Executive Stress Test Report",
    )

    cap = config.capital
    delta_ecl_worst = max(ctx.worst_result.ecl - result.baseline_ecl, 0.0)
    cet1_impact = compute_cet1_impact(
        cap.initial_cet1,
        delta_ecl_worst,
        result.stressed_rwa,
        cap.tax_rate,
        cap.srep_threshold,
    )
    srep_status = "BREACH" if result.srep_breached else "PASS"
    headroom_bps = (result.stressed_cet1_ratio - cap.srep_threshold) * 10_000.0

    story: list[object] = [
        Paragraph("IFRS 9 ECL &amp; Basel III IRB Executive Stress Test Report", title_style),
        Paragraph(
            f"Run ID: {ctx.run_id} &nbsp;|&nbsp; Generated: {ctx.generated_at} &nbsp;|&nbsp; "
            f"Portfolio Hash: {ctx.portfolio_hash} &nbsp;|&nbsp; Loans: {ctx.n_loans:,}",
            subtitle_style,
        ),
        Paragraph("1. Executive Summary &amp; Capital Adequacy", section_style),
    ]

    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Total Exposure (EAD)",
            _fmt_eur(ctx.total_ead),
            "Stressed RWA (Binding)",
            _fmt_eur(result.stressed_rwa),
        ],
        [
            "Probability-Weighted ECL",
            _fmt_eur(result.weighted_ecl),
            "Stressed CET1 Capital",
            _fmt_eur(cet1_impact.stressed_cet1),
        ],
        [
            "Baseline Scenario ECL",
            _fmt_eur(result.baseline_ecl),
            "Stressed CET1 Ratio",
            _fmt_pct(result.stressed_cet1_ratio),
        ],
        [
            "Jensen Convexity Uplift",
            _fmt_eur(result.convexity_uplift),
            f"SREP Threshold ({_fmt_pct(cap.srep_threshold)})",
            f"{srep_status} ({headroom_bps:+.0f} bps)",
        ],
    ]
    kpi_table = _styled_table(
        kpi_rows,
        col_widths=[4.8 * cm, 4.1 * cm, 4.8 * cm, 4.1 * cm],
        right_align_from=1,
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (2, 0), (2, -1), "LEFT"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
                (
                    "BACKGROUND",
                    (3, 4),
                    (3, 4),
                    _FAIL_BG if result.srep_breached else _PASS_BG,
                ),
                (
                    "TEXTCOLOR",
                    (3, 4),
                    (3, 4),
                    _FAIL_FG if result.srep_breached else _PASS_FG,
                ),
                ("FONTNAME", (3, 4), (3, 4), "Helvetica-Bold"),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("2. Macroeconomic Scenario Comparison", section_style))
    scen_rows: list[list[str]] = [
        ["Scenario", "Weight", "Total ECL", "ECL / EAD", "Mortgage", "SME Corp.", "Consumer"]
    ]
    for s in result.scenarios:
        scen_rows.append(
            [
                s.name,
                _fmt_pct(s.weight),
                _fmt_eur(s.ecl),
                _fmt_pct(s.ecl / ctx.total_ead if ctx.total_ead > 0 else 0.0),
                _fmt_eur(s.ecl_by_segment.get(Segment.MORTGAGE, 0.0)),
                _fmt_eur(s.ecl_by_segment.get(Segment.SME_CORPORATE, 0.0)),
                _fmt_eur(s.ecl_by_segment.get(Segment.CONSUMER, 0.0)),
            ]
        )
    scen_rows.append(
        [
            "Prob.-Weighted",
            "100.00%",
            _fmt_eur(result.weighted_ecl),
            _fmt_pct(result.weighted_ecl / ctx.total_ead if ctx.total_ead > 0 else 0.0),
            "-",
            "-",
            "-",
        ]
    )
    scen_table = _styled_table(
        scen_rows,
        col_widths=[2.6 * cm, 1.5 * cm, 2.8 * cm, 1.8 * cm, 3.0 * cm, 3.1 * cm, 3.0 * cm],
        right_align_from=1,
    )
    scen_table.setStyle(TableStyle([("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")]))
    story.append(scen_table)

    story.append(PageBreak())
    story.append(
        Paragraph(
            f"3. IFRS 9 Stage Allocation &amp; Migration ({ctx.worst_result.name} Scenario)",
            section_style,
        )
    )
    stage_rows = [["IFRS 9 Stage", "Loans", "EAD", "EAD Share", "ECL", "Coverage Ratio"]]
    for row in ctx.stage_summary.itertuples(index=False):
        stage_rows.append(
            [
                str(row.stage),
                f"{int(row.loan_count):,}",
                _fmt_eur(float(row.ead_eur)),
                _fmt_pct(float(row.ead_share)),
                _fmt_eur(float(row.ecl_eur)),
                _fmt_pct(float(row.coverage_ratio)),
            ]
        )
    story.append(
        _styled_table(
            stage_rows,
            col_widths=[2.8 * cm, 2.0 * cm, 3.7 * cm, 2.3 * cm, 3.7 * cm, 3.3 * cm],
            right_align_from=1,
        )
    )
    story.append(Spacer(1, 8))

    mig_rows = [["From / To", "Stage 1 (12m)", "Stage 2 (Lifetime)", "Stage 3 (Default)"]]
    for idx, probs in enumerate(ctx.worst_result.migration_matrix, start=1):
        mig_rows.append([f"Initial Stage {idx}", *(_fmt_pct(p) for p in probs)])
    story.append(
        _styled_table(
            mig_rows,
            col_widths=[4.6 * cm, 4.4 * cm, 4.4 * cm, 4.4 * cm],
            right_align_from=1,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Segment Risk Breakdown (Baseline vs. Worst)", section_style))
    seg_rows = [["Segment", "Loans", "EAD", "Avg PD TTC", "Baseline ECL", "Worst ECL"]]
    for row in ctx.segment_summary.itertuples(index=False):
        seg_rows.append(
            [
                str(row.segment),
                f"{int(row.loan_count):,}",
                _fmt_eur(float(row.ead_eur)),
                _fmt_pct(float(row.avg_pd_ttc)),
                _fmt_eur(float(row.baseline_ecl_eur)),
                _fmt_eur(float(row.worst_ecl_eur)),
            ]
        )
    story.append(
        _styled_table(
            seg_rows,
            col_widths=[3.0 * cm, 1.8 * cm, 3.6 * cm, 2.2 * cm, 3.6 * cm, 3.6 * cm],
            right_align_from=1,
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("5. Model Risk &amp; Governance Note (EBA / SR 11-7)", section_style))
    story.append(
        Paragraph(
            "Point-in-Time PD paths are derived via the Vasicek single-factor credit model linked "
            "to segment-specific macroeconomic sensitivities (GDP, unemployment, interest rates, "
            "HPI). Downturn LGD is coupled dynamically via the Frye-Jacobs transformation to "
            "preserve (0, 1) bounds under severe shocks. Staging applies IFRS 9 SICR thresholds "
            f"(PD ratio >= {config.sicr_pd_ratio:.2f}x, absolute PD increase >= "
            f"{_fmt_pct(config.sicr_pd_abs_diff)}, or DPD >= 30) and Stage 3 backstop (DPD >= 90 "
            "or default). Capital impact reflects Basel III IRB asset correlations, corporate "
            f"maturity adjustments, and a {_fmt_pct(cap.tax_rate)} corporate tax shield.",
            body_style,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)
    return pdf_bytes


def _style_excel_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    header_row: int = 1,
    currency_cols: set[int] | None = None,
    percent_cols: set[int] | None = None,
    int_cols: set[int] | None = None,
) -> None:
    currency_cols = currency_cols or set()
    percent_cols = percent_cols or set()
    int_cols = int_cols or set()

    for cell in ws[header_row]:
        cell.fill = _EXCEL_HEADER_FILL
        cell.font = _EXCEL_HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in ws.iter_rows(min_row=header_row + 1):
        for cell in row:
            cell.font = _EXCEL_BODY_FONT
            if cell.column in currency_cols and isinstance(cell.value, int | float):
                cell.number_format = "#,##0.00"
            elif cell.column in percent_cols and isinstance(cell.value, int | float):
                cell.number_format = "0.00%"
            elif cell.column in int_cols and isinstance(cell.value, int | float):
                cell.number_format = "#,##0"

    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        max_len = max(
            len(str(ws.cell(row=r, column=col_idx).value or ""))
            for r in range(1, ws.max_row + 1)
        )
        ws.column_dimensions[letter].width = min(max(max_len + 4, 12), 42)


def build_excel_report(
    portfolio_df: pd.DataFrame,
    config: StressTestConfig,
    result: StressTestResult,
    *,
    run_id: str | None = None,
    output_path: str | Path | None = None,
) -> bytes:
    """Generate a 5-sheet Excel (.xlsx) workbook for Risk & Finance committees."""
    ctx = _build_report_context(portfolio_df, config, result, run_id=run_id)
    wb = openpyxl.Workbook()

    # Sheet 1: Executive_Summary
    ws_exec = wb.active
    assert ws_exec is not None
    ws_exec.title = "Executive_Summary"
    cap = config.capital
    delta_ecl_worst = max(ctx.worst_result.ecl - result.baseline_ecl, 0.0)
    cet1_impact = compute_cet1_impact(
        cap.initial_cet1,
        delta_ecl_worst,
        result.stressed_rwa,
        cap.tax_rate,
        cap.srep_threshold,
    )
    exec_rows: list[tuple[str, object, str | None]] = [
        ("Run ID", ctx.run_id, None),
        ("Generated UTC", ctx.generated_at, None),
        ("Portfolio SHA-256 (prefix)", ctx.portfolio_hash, None),
        ("Loan Count", ctx.n_loans, "#,##0"),
        ("Total EAD (EUR)", ctx.total_ead, "#,##0.00"),
        ("Probability-Weighted ECL (EUR)", result.weighted_ecl, "#,##0.00"),
        ("Baseline ECL (EUR)", result.baseline_ecl, "#,##0.00"),
        ("Jensen Convexity Uplift (EUR)", result.convexity_uplift, "#,##0.00"),
        ("Worst Scenario Name", ctx.worst_result.name, None),
        ("Worst Scenario ECL (EUR)", ctx.worst_result.ecl, "#,##0.00"),
        ("Initial CET1 Capital (EUR)", cap.initial_cet1, "#,##0.00"),
        ("Initial RWA (EUR)", cap.initial_rwa, "#,##0.00"),
        ("Stressed CET1 Capital (EUR)", cet1_impact.stressed_cet1, "#,##0.00"),
        ("Stressed RWA (EUR)", result.stressed_rwa, "#,##0.00"),
        ("Stressed CET1 Ratio", result.stressed_cet1_ratio, "0.00%"),
        ("SREP Threshold", cap.srep_threshold, "0.00%"),
        ("SREP Breached", "YES" if result.srep_breached else "NO", None),
    ]
    ws_exec.append(["Metric", "Value"])
    for metric, val, num_fmt in exec_rows:
        ws_exec.append([metric, val])
        cell = ws_exec.cell(row=ws_exec.max_row, column=2)
        if num_fmt is not None:
            cell.number_format = num_fmt
    _style_excel_sheet(ws_exec)

    # Sheet 2: Scenario_Comparison
    ws_scen = wb.create_sheet("Scenario_Comparison")
    ws_scen.append(
        [
            "Scenario",
            "Weight",
            "Total ECL (EUR)",
            "ECL / EAD",
            "Mortgage ECL (EUR)",
            "SME Corporate ECL (EUR)",
            "Consumer ECL (EUR)",
        ]
    )
    for s in result.scenarios:
        ws_scen.append(
            [
                s.name,
                s.weight,
                s.ecl,
                s.ecl / ctx.total_ead if ctx.total_ead > 0 else 0.0,
                s.ecl_by_segment.get(Segment.MORTGAGE, 0.0),
                s.ecl_by_segment.get(Segment.SME_CORPORATE, 0.0),
                s.ecl_by_segment.get(Segment.CONSUMER, 0.0),
            ]
        )
    _style_excel_sheet(ws_scen, currency_cols={3, 5, 6, 7}, percent_cols={2, 4})

    # Sheet 3: Segment_Breakdown
    ws_seg = wb.create_sheet("Segment_Breakdown")
    ws_seg.append(
        [
            "Segment",
            "Loan Count",
            "Total EAD (EUR)",
            "Avg PD TTC",
            "Avg LGD TTC",
            "Baseline ECL (EUR)",
            "Worst ECL (EUR)",
            "ECL Delta (EUR)",
        ]
    )
    for row in ctx.segment_summary.itertuples(index=False):
        ws_seg.append(
            [
                row.segment,
                int(row.loan_count),
                float(row.ead_eur),
                float(row.avg_pd_ttc),
                float(row.avg_lgd_ttc),
                float(row.baseline_ecl_eur),
                float(row.worst_ecl_eur),
                float(row.ecl_delta_eur),
            ]
        )
    _style_excel_sheet(ws_seg, currency_cols={3, 6, 7, 8}, percent_cols={4, 5}, int_cols={2})

    # Sheet 4: Migration_Matrix
    ws_mig = wb.create_sheet("Migration_Matrix")
    ws_mig.append(["Scenario", "Initial Stage", "To Stage 1", "To Stage 2", "To Stage 3"])
    for s in result.scenarios:
        for idx, probs in enumerate(s.migration_matrix, start=1):
            ws_mig.append([s.name, f"Stage {idx}", probs[0], probs[1], probs[2]])
    _style_excel_sheet(ws_mig, percent_cols={3, 4, 5})

    # Sheet 5: Loan_Level_Sample
    ws_loans = wb.create_sheet("Loan_Level_Sample")
    ws_loans.append(
        [
            "Loan ID",
            "Segment",
            "Country",
            "EAD (EUR)",
            "PD TTC",
            "LGD TTC",
            "Initial Stage",
            "Stressed Stage",
            "PD PiT Y1",
            "LGD PiT Y1",
            "Stressed ECL (EUR)",
        ]
    )
    for row in ctx.loan_sample.itertuples(index=False):
        ws_loans.append(
            [
                str(row.loan_id),
                str(row.segment),
                str(row.country),
                float(row.ead_eur),
                float(row.pd_ttc),
                float(row.lgd_ttc),
                int(row.initial_stage),
                int(row.stressed_stage),
                float(row.pd_pit_1),
                float(row.lgd_pit_1),
                float(row.stressed_ecl_eur),
            ]
        )
    _style_excel_sheet(
        ws_loans,
        currency_cols={4, 11},
        percent_cols={5, 6, 9, 10},
        int_cols={7, 8},
    )

    buffer = io.BytesIO()
    wb.save(buffer)
    xlsx_bytes = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(xlsx_bytes)
    return xlsx_bytes


__all__ = ["build_excel_report", "build_executive_pdf_report"]
