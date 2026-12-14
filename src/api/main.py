from __future__ import annotations

import io
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel, Field, ValidationError

from stress_engine import (
    AuditStore,
    PortfolioValidationError,
    StressTestConfig,
    StressTestResult,
    build_excel_report,
    build_executive_pdf_report,
    default_eba_config,
    generate_european_portfolio,
    load_portfolio_csv,
    run_stress_test,
)


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "ifrs9-stress-engine"
    version: str = "0.1.0"


class RunStressTestRequest(BaseModel):
    n_loans: int = Field(default=1_000, ge=10, le=50_000)
    seed: int = 42
    config: StressTestConfig | None = None
    persist_audit: bool = True


class RunStressTestResponse(BaseModel):
    run_id: str | None = None
    n_loans: int
    total_ead: float
    result: StressTestResult


class ExportReportRequest(BaseModel):
    format: Literal["pdf", "xlsx"] = "pdf"
    n_loans: int = Field(default=500, ge=10, le=25_000)
    seed: int = 42
    config: StressTestConfig | None = None
    persist_audit: bool = False


def get_store(request: Request) -> AuditStore:
    """Resolve the app-scoped DuckDB AuditStore from FastAPI state."""
    store: AuditStore = request.app.state.audit_store
    return store


StoreDep = Annotated[AuditStore, Depends(get_store)]


def _resolve_config(total_ead: float, config: StressTestConfig | None) -> StressTestConfig:
    if config is not None:
        return config
    return default_eba_config(initial_cet1=0.125 * total_ead, initial_rwa=total_ead)


def create_app(db_path: str | Path = "data/audit_runs.duckdb") -> FastAPI:
    """Create and configure the IFRS 9 & Basel III Stress Testing REST API."""
    api = FastAPI(
        title="IFRS 9 & Basel III IRB Stress Testing API",
        description=(
            "Quantitative credit risk API computing Vasicek PiT PD, Frye-Jacobs LGD, "
            "probability-weighted IFRS 9 ECL, Basel III RWA/CET1 waterfalls, DuckDB audit logs, "
            "and executive PDF/Excel reports."
        ),
        version="0.1.0",
    )
    api.state.audit_store = AuditStore(db_path=db_path)

    @api.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        return HealthResponse()

    @api.post(
        "/api/v1/stress-test/run",
        response_model=RunStressTestResponse,
        tags=["Stress Testing"],
    )
    def run_synthetic_stress_test(
        payload: RunStressTestRequest,
        store: StoreDep,
    ) -> RunStressTestResponse:
        portfolio_df = generate_european_portfolio(n_loans=payload.n_loans, seed=payload.seed)
        total_ead = float(portfolio_df["ead"].sum())
        config = _resolve_config(total_ead, payload.config)
        result = run_stress_test(portfolio_df, config)
        run_id = store.log_run(portfolio_df, config, result) if payload.persist_audit else None
        return RunStressTestResponse(
            run_id=run_id,
            n_loans=len(portfolio_df),
            total_ead=total_ead,
            result=result,
        )

    @api.post(
        "/api/v1/stress-test/upload-csv",
        response_model=RunStressTestResponse,
        tags=["Stress Testing"],
    )
    async def upload_csv_stress_test(
        file: Annotated[UploadFile, File(...)],
        store: StoreDep,
        config_json: Annotated[str | None, Form()] = None,
        persist_audit: Annotated[bool, Form()] = True,
    ) -> RunStressTestResponse:
        raw_bytes = await file.read()
        try:
            portfolio_df = load_portfolio_csv(io.BytesIO(raw_bytes))
        except PortfolioValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": "Portfolio validation failed", "errors": exc.errors},
            ) from exc

        parsed_config: StressTestConfig | None = None
        if config_json:
            try:
                parsed_config = StressTestConfig.model_validate_json(config_json)
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail={"message": "Invalid StressTestConfig JSON", "errors": exc.errors},
                ) from exc

        total_ead = float(portfolio_df["ead"].sum())
        config = _resolve_config(total_ead, parsed_config)
        result = run_stress_test(portfolio_df, config)
        run_id = store.log_run(portfolio_df, config, result) if persist_audit else None
        return RunStressTestResponse(
            run_id=run_id,
            n_loans=len(portfolio_df),
            total_ead=total_ead,
            result=result,
        )

    @api.get("/api/v1/audit/runs", tags=["Audit"])
    def list_audit_runs(
        store: StoreDep,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        runs_df = store.list_runs(limit=limit)
        records: list[dict[str, Any]] = []
        for record in runs_df.to_dict(orient="records"):
            created = record.get("created_at_utc")
            if hasattr(created, "isoformat"):
                record["created_at_utc"] = created.isoformat()
            records.append(record)
        return {"count": len(records), "runs": records}

    @api.get("/api/v1/audit/runs/{run_id}", tags=["Audit"])
    def get_audit_run(
        run_id: str,
        store: StoreDep,
    ) -> dict[str, Any]:
        record = store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Audit run '{run_id}' not found")
        created = record.get("created_at_utc")
        if hasattr(created, "isoformat"):
            record["created_at_utc"] = created.isoformat()
        return record

    @api.post("/api/v1/reports/export", tags=["Reports"])
    def export_report(
        payload: ExportReportRequest,
        store: StoreDep,
    ) -> Response:
        portfolio_df = generate_european_portfolio(n_loans=payload.n_loans, seed=payload.seed)
        total_ead = float(portfolio_df["ead"].sum())
        config = _resolve_config(total_ead, payload.config)
        result = run_stress_test(portfolio_df, config)
        run_id = store.log_run(portfolio_df, config, result) if payload.persist_audit else None

        if payload.format == "pdf":
            content = build_executive_pdf_report(portfolio_df, config, result, run_id=run_id)
            return Response(
                content=content,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="stress_test_report.pdf"'},
            )

        content = build_excel_report(portfolio_df, config, result, run_id=run_id)
        return Response(
            content=content,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="stress_test_report.xlsx"'},
        )

    return api


app = create_app()
