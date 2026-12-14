from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from stress_engine import (
    build_excel_report,
    build_executive_pdf_report,
    default_eba_config,
    generate_european_portfolio,
    run_stress_test,
)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "api_audit.duckdb")
    return TestClient(app)


def test_pdf_report_generates_valid_document(tmp_path: Path) -> None:
    portfolio = generate_european_portfolio(n_loans=250, seed=42)
    total_ead = float(portfolio["ead"].sum())
    config = default_eba_config(initial_cet1=0.125 * total_ead, initial_rwa=total_ead)
    result = run_stress_test(portfolio, config)

    out_pdf = tmp_path / "executive_report.pdf"
    pdf_bytes = build_executive_pdf_report(
        portfolio, config, result, run_id="test-run-001", output_path=out_pdf
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2_000
    assert out_pdf.exists()
    assert out_pdf.read_bytes() == pdf_bytes


def test_excel_report_has_all_expected_sheets_and_metrics(tmp_path: Path) -> None:
    portfolio = generate_european_portfolio(n_loans=250, seed=42)
    total_ead = float(portfolio["ead"].sum())
    config = default_eba_config(initial_cet1=0.125 * total_ead, initial_rwa=total_ead)
    result = run_stress_test(portfolio, config)

    out_xlsx = tmp_path / "stress_report.xlsx"
    xlsx_bytes = build_excel_report(
        portfolio, config, result, run_id="test-run-002", output_path=out_xlsx
    )

    assert xlsx_bytes.startswith(b"PK")
    assert out_xlsx.exists()

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True)
    assert wb.sheetnames == [
        "Executive_Summary",
        "Scenario_Comparison",
        "Segment_Breakdown",
        "Migration_Matrix",
        "Loan_Level_Sample",
    ]

    summary = dict(wb["Executive_Summary"].iter_rows(min_row=2, values_only=True))
    assert summary["Loan Count"] == 250
    assert float(summary["Probability-Weighted ECL (EUR)"]) == pytest.approx(
        result.weighted_ecl, rel=1e-9
    )
    assert wb["Scenario_Comparison"].max_row == 4
    assert wb["Segment_Breakdown"].max_row == 4
    assert wb["Migration_Matrix"].max_row == 10
    assert wb["Loan_Level_Sample"].max_row == 251


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "ifrs9-stress-engine"


def test_run_stress_test_and_audit_endpoints(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/stress-test/run",
        json={"n_loans": 300, "seed": 42, "persist_audit": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run_id"]
    assert run_id is not None
    assert body["n_loans"] == 300
    assert body["result"]["weighted_ecl"] > 0.0
    assert len(body["result"]["scenarios"]) == 3

    list_resp = client.get("/api/v1/audit/runs?limit=10")
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["count"] == 1
    assert list_body["runs"][0]["run_id"] == run_id

    detail_resp = client.get(f"/api/v1/audit/runs/{run_id}")
    assert detail_resp.status_code == 200
    detail_body = detail_resp.json()
    assert detail_body["run_id"] == run_id
    assert detail_body["result"]["weighted_ecl"] == pytest.approx(
        body["result"]["weighted_ecl"], rel=1e-9
    )

    missing_resp = client.get("/api/v1/audit/runs/non-existent-id")
    assert missing_resp.status_code == 404


def test_upload_csv_endpoint_valid_and_invalid(client: TestClient) -> None:
    valid_df = generate_european_portfolio(n_loans=120, seed=7)
    valid_csv = valid_df.to_csv(index=False).encode("utf-8")

    ok_resp = client.post(
        "/api/v1/stress-test/upload-csv",
        files={"file": ("portfolio.csv", valid_csv, "text/csv")},
        data={"persist_audit": "true"},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["n_loans"] == 120
    assert ok_body["run_id"] is not None

    dirty_df = valid_df.head(10).copy()
    dirty_df.loc[0, "ead"] = -100.0
    dirty_df.loc[1, "segment"] = "invalid_segment"
    dirty_csv = dirty_df.to_csv(index=False).encode("utf-8")

    err_resp = client.post(
        "/api/v1/stress-test/upload-csv",
        files={"file": ("dirty.csv", dirty_csv, "text/csv")},
    )
    assert err_resp.status_code == 422
    errors = err_resp.json()["detail"]["errors"]
    assert any("ead" in err for err in errors)
    assert any("segment" in err for err in errors)


def test_export_report_endpoints_pdf_and_xlsx(client: TestClient) -> None:
    pdf_resp = client.post(
        "/api/v1/reports/export",
        json={"format": "pdf", "n_loans": 150, "seed": 42},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    xlsx_resp = client.post(
        "/api/v1/reports/export",
        json={"format": "xlsx", "n_loans": 150, "seed": 42},
    )
    assert xlsx_resp.status_code == 200
    assert "spreadsheetml" in xlsx_resp.headers["content-type"]
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.content))
    assert "Executive_Summary" in wb.sheetnames
    assert wb["Loan_Level_Sample"].max_row == 151
