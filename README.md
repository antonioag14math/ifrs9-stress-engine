# IFRS 9 Expected Credit Loss & Basel III IRB Stress Testing Engine

[![CI — Quantitative Stress Engine](https://github.com/antonioag14math/ifrs9-stress-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/antonioag14math/ifrs9-stress-engine/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, auditable **Credit Risk & Regulatory Capital Stress Testing Platform** built in Python. It combines a vectorized quantitative core (**Vasicek PiT PD**, **Frye–Jacobs Downturn LGD**, **IFRS 9 Multi-Scenario ECL & SICR Staging**, and **Basel III IRB RWA / CET1 Capital Waterfalls**) with **DuckDB audit persistence**, **board-ready PDF/Excel reporting**, a **FastAPI REST API**, and an interactive **Streamlit + Plotly SaaS interface**.

---

## Key Capabilities

- **Quantitative Credit Risk Core (`src/stress_engine/`):** Pure NumPy/SciPy implementation with strict separation from API and UI layers, verified by 51 automated tests covering mathematical invariants (monotonicity, Vasicek expectation consistency, Frye–Jacobs unit-interval bounds, Jensen's Inequality convexity uplift, accounting identities, and migration matrix normalization).
- **Synthetic European Loan Book & Contract Validation:** Deterministic generator of multi-country (`ES`, `DE`, `FR`, `IT`) banking portfolios across `mortgage`, `sme_corporate`, and `consumer` segments, plus custom CSV ingestion with row-level `PortfolioValidationError` diagnostics.
- **Persistent Model Governance (`DuckDB`):** Every stress test run is hashed (row- and column-order-invariant SHA-256 of the loan tape) and logged to `data/audit_runs.duckdb` with full JSON payloads for EBA / SR 11-7 reproducibility.
- **Executive Reporting (`ReportLab` & `openpyxl`):** One-click export of a 2-page Executive Stress Test PDF and a 5-sheet formatted Excel workbook (`Executive_Summary`, `Scenario_Comparison`, `Segment_Breakdown`, `Migration_Matrix`, `Loan_Level_Sample`).
- **Dual Delivery (REST API + SaaS UI):** Production-ready `FastAPI` service with OpenAPI/Swagger documentation alongside a 5-tab interactive `Streamlit` application ready for Streamlit Community Cloud.

---

## Quantitative Methodology

### 1. Macroeconomic Satellite Model
Annual macroeconomic paths (GDP growth, unemployment, Euribor rate, and House Price Index growth) are mapped via segment-specific sensitivities into a standard normal systematic credit factor $Z_{s,t}$ (negative $Z$ represents economic contraction):

$$Z_{s,t} = \beta_{\text{gdp}}(\text{GDP}_{s,t} - \text{GDP}_0) - \beta_{\text{unemp}}(\text{Unemp}_{s,t} - \text{Unemp}_0) - \beta_{\text{rate}}(\text{Rate}_{s,t} - \text{Rate}_0) + \beta_{\text{hpi}}(\text{HPI}_{s,t} - \text{HPI}_0)$$

### 2. Vasicek Point-in-Time (PiT) PD & Frye–Jacobs Downturn LGD
Conditional default probabilities and downturn loss severities are coupled to the same systematic factor while remaining strictly bounded in $(0, 1)$:

$$PD_{\text{PiT}}(Z) = \Phi\left(\frac{\Phi^{-1}(PD_{\text{TTC}}) - \sqrt{\rho}\, Z}{\sqrt{1 - \rho}}\right)$$

$$LGD_{\text{PiT}}(Z) = \Phi\left(\Phi^{-1}(LGD_{\text{TTC}}) + \Phi^{-1}(PD_{\text{PiT}}(Z)) - \Phi^{-1}(PD_{\text{TTC}})\right)$$

### 3. IFRS 9 Staging (SICR) & Probability-Weighted ECL
- **Stage 3 (Credit-Impaired):** `dpd >= 90` or `is_default == True` $\implies ECL = LGD_{\text{PiT},1} \cdot EAD$.
- **Stage 2 (SICR):** `dpd >= 30`, $PD_{\text{PiT},1}/PD_{\text{orig}} \ge 2.0$, or $(PD_{\text{PiT},1} - PD_{\text{orig}}) \ge 1.5\%$ $\implies$ survival-discounted **Lifetime ECL** over remaining maturity with linear EAD amortization:

$$ECL_{\text{LT}, s} = \sum_{t=1}^{T} \frac{S_{t-1, s} \cdot PD_{\text{PiT}, s, t} \cdot LGD_{\text{PiT}, s, t} \cdot EAD_t}{(1 + EIR)^t}, \quad S_{t-1, s} = \prod_{k=1}^{t-1}(1 - PD_{\text{PiT}, s, k})$$

- **Stage 1 (Performing):** 12-month discounted ECL.
- **Convexity Uplift (Jensen's Inequality):** Explicitly measures $ECL_{\text{PW}} - ECL_{\text{Baseline}}$ across probability-weighted EBA-style scenarios.

### 4. Basel III IRB RWA & CET1 Capital Waterfall
Computes segment-specific Basel III asset correlations, corporate maturity adjustments ($MA$), unexpected loss capital ($K$), and post-stress CET1 ratio with tax shield $\tau$:

$$\text{CET1 Ratio}_{\text{stressed}} = \frac{CET1_0 - \Delta ECL \cdot (1 - \tau)}{RWA_{\text{stressed}}}$$

---

## Repository Architecture

```text
ifrs9-stress-engine/
├── .github/workflows/ci.yml      # Automated Ruff + Pytest CI pipeline
├── data/sample_portfolio.csv     # 250-loan validated CSV template
├── src/
│   ├── stress_engine/            # Pure quantitative engine (zero API/UI imports)
│   │   ├── schemas.py            # Pydantic v2 contracts & result schemas
│   │   ├── macro.py              # Macro-to-systematic factor satellite model
│   │   ├── vasicek.py            # Vectorized Vasicek PiT PD
│   │   ├── lgd.py                # Vectorized Frye-Jacobs downturn LGD
│   │   ├── ifrs9.py              # IFRS 9 SICR staging, migrations & ECL
│   │   ├── basel_capital.py      # Basel III IRB RWA & CET1 impact
│   │   ├── engine.py             # Multi-scenario stress test orchestrator
│   │   ├── portfolio.py          # Synthetic European book & CSV validation
│   │   ├── audit_store.py        # Persistent DuckDB audit log & SHA-256 hashing
│   │   └── reporting.py          # ReportLab PDF & openpyxl 5-sheet Excel exports
│   ├── api/main.py               # FastAPI REST service (OpenAPI / Swagger)
│   └── ui/
│       ├── charts.py             # Decoupled Plotly visualizations & analytics
│       └── app.py                # 5-tab interactive Streamlit SaaS frontend
├── tests/                        # 51 unit, mathematical invariant & integration tests
├── streamlit_app.py              # Root entrypoint for Streamlit Community Cloud
├── Dockerfile                    # Containerized UI / API runtime
├── pyproject.toml                # Package metadata, Ruff & Pytest config
└── requirements.txt              # Minimal runtime dependencies for cloud deploy
```

---

## Quickstart

### 1. Local Installation
```bash
git clone https://github.com/antonioag14math/ifrs9-stress-engine.git
cd ifrs9-stress-engine
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Interactive SaaS Dashboard (Streamlit)
```bash
streamlit run streamlit_app.py
```

### 3. Run the FastAPI REST API
```bash
uvicorn api.main:app --reload
```
Open interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/api/v1/stress-test/run` | Run stress test on synthetic European book + log to DuckDB |
| `POST` | `/api/v1/stress-test/upload-csv` | Validate uploaded CSV loan tape and run stress test |
| `GET` | `/api/v1/audit/runs` | List historical stress test runs from DuckDB |
| `GET` | `/api/v1/audit/runs/{run_id}` | Retrieve full audit record with config and results JSON |
| `POST` | `/api/v1/reports/export` | Download executive PDF or 5-sheet Excel report |

### 4. Run Quality Checks & Tests
```bash
ruff check src tests streamlit_app.py
pytest -v --cov=src/stress_engine
```

### 5. Docker
```bash
docker build -t ifrs9-stress-engine .
docker run -p 8501:8501 ifrs9-stress-engine
```

---

## Author

**Antonio Aguilera González** — Quantitative Risk & Data Engineering
- GitHub: [github.com/antonioag14math](https://github.com/antonioag14math)
- LinkedIn: [linkedin.com/in/antonioag14](https://www.linkedin.com/in/antonioag14)
