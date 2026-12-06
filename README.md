# 🏦 AegisBank — AI-Based Loan Default Prediction System

> **XGBoost · SHAP Explainability · Flask + SocketIO · Docker · Real-time WebSockets**

A full-stack AI web application that predicts the probability of loan default in real time. Built on the LendingClub dataset, it combines an XGBoost gradient-boosted model with SHAP-based explainability, live WebSocket prediction streaming, PSI drift detection, auto-retraining, a REST API, and a role-based multi-page Flask web interface.

---

## 📋 Table of Contents

- [🔭 Overview](#-overview)
- [⚡ Live Features](#-live-features)
- [🧠 Machine Learning Pipeline](#-machine-learning-pipeline)
- [📊 Model Performance](#-model-performance)
- [🔍 SHAP Explainability](#-shap-explainability)
- [🏗️ System Architecture](#️-system-architecture)
- [🌐 Web Application Pages](#-web-application-pages)
- [🔌 REST API](#-rest-api)
- [🔐 Role-Based Access Control](#-role-based-access-control)
- [📁 Project Structure](#-project-structure)
- [⚙️ Setup & Usage](#️-setup--usage)
- [🐳 Docker](#-docker)
- [🛠️ Technology Stack](#️-technology-stack)
- [🎯 Design Decisions](#-design-decisions)
- [📄 License](#-license)

---

## 🔭 Overview

Most loan-risk tools treat a borrower as a static row of numbers. AegisBank does the same thing correctly — clean feature engineering, proper imbalance handling, SHAP-auditable decisions — and wraps it in a production-shaped application: WebSocket progress streaming, a REST API with API-key auth, PSI-based drift detection, auto-retraining, governance logging, and a multi-role web UI with dashboards, audit trails, batch upload, geographic heatmaps, and per-borrower printable reports.

**What the model actually does:**

1. Accepts a loan application (amounts, income, FICO, DTI, purpose, grade, etc.)
2. Engineers 8 derived features on top of 50+ raw LendingClub fields
3. Runs XGBoost `predict_proba` to get a Probability of Default (PD)
4. Runs TreeSHAP to identify the top-5 feature drivers
5. Applies a business-override rule (loan > 5× income → auto HIGH RISK)
6. Computes LGD, EAD, and Expected Loss
7. Stores the result and streams it back over WebSocket

---

## ⚡ Live Features

| Feature | Detail |
|---|---|
| **AI Risk Prediction** | XGBoost trained on LendingClub data; decision threshold 0.3445 from `model_metrics.json` |
| **Real-time WebSockets** | Flask-SocketIO + Eventlet streams four progress stages: Validating → Running Model → Computing SHAP → Decision |
| **SHAP Explainability** | TreeSHAP top-5 feature impact per prediction; stored in history and audit log |
| **Risk Bands** | LOW (`prob ≤ 0.40`) · MEDIUM (`0.40–0.60`) · HIGH (`> 0.60`) |
| **Business Override** | Loan amount > 5× annual income → forced HIGH RISK regardless of model output |
| **Expected Loss** | PD × LGD × EAD computed per prediction |
| **REST API** | `POST /api/v1/predict` with `X-API-Key` / `Bearer` auth; OpenAPI 3.0 docs at `/api/docs` |
| **Role-Based Access** | Four roles: `analyst`, `risk_manager`, `admin`, `compliance` — enforced in nav and routes |
| **Drift Detection** | PSI-based monitor comparing live predictions vs. reference training distribution |
| **Auto-Retraining** | Triggers on drift or every 100 new predictions; reloads model into running server |
| **Feedback Loop** | `feedback_loop.py` converts confirmed-outcome predictions into new training rows |
| **Governance Logging** | `governance.py` appends every decision (trace ID, inputs, officer, overrides) to `logs/audit_log.json` |
| **Batch Upload** | CSV drag-and-drop; processes up to 50 rows; downloadable results CSV |
| **Prediction History** | Searchable, filterable table with actual-outcome confirmation buttons |
| **Borrower Reports** | Individual printable risk reports at `/reports/<id>` |
| **Borrower Timeline** | `/timeline` — chart + table of risk score history for a named borrower |
| **Geographic Heatmap** | `/heatmap` — state-level default probability map |
| **Borrower Comparison** | `/compare` — side-by-side risk profile for two borrowers |
| **Admin Panel** | User management (role promotion via SQLite), RBAC permissions matrix, system stats |
| **Docker** | `Dockerfile` + `docker-compose.yml` included |

---

## 🧠 Machine Learning Pipeline

### 🔄 Training Flow

```
data/raw/loan_dataset.csv
        │
        ▼  src/data_preprocessing.py
data/processed/cleaned_data.csv
        │
        ▼  src/train_model.py
  Three models trained:
  ├── Logistic Regression   (linear baseline)
  ├── Random Forest         (tree ensemble)
  └── XGBoost               ← selected by simulated profit score
        │
        ▼
models/loan_default_model.pkl
utils/model_features.pkl
model_metrics.json
```

**Model selection criterion:** Simulated profit score, not raw accuracy. Catching a defaulter saves the full loan amount; the profit metric reflects that asymmetry directly.

### 🔧 Engineered Features

On top of 50+ raw LendingClub fields, eight features are derived at both training time (`data_preprocessing.py`) and inference time (`create_features_live()` in `app.py`):

| Feature | Formula | Purpose |
|---|---|---|
| `loan_to_income` | `loan_amnt / annual_inc` | Affordability ratio |
| `installment_to_income` | `installment / annual_inc` | Monthly payment burden |
| `credit_utilization` | `revol_bal / (revol_bal + bc_open_to_buy)` | Credit stress |
| `payment_capacity` | `annual_inc − (installment × 12)` | Free annual cash flow |
| `credit_stress` | `dti × loan_amnt` | Combined leverage |
| `high_dti_flag` | `1 if dti > 20` | Binary risk flag |
| `low_fico_flag` | `1 if fico < 600` | Binary credit flag |
| `recent_inquiries_flag` | `1 if inq_last_6mths > 3` | Credit-seeking signal |

Feature alignment at inference: `reindex(MODEL_FEATURES)` ensures column order matches exactly what the trained model saw.

### ⚖️ Imbalance Handling

The LendingClub dataset is approximately 80% repay / 20% default. The current leakage-safe
training pipeline uses XGBoost `scale_pos_weight` calculated from the training partition.
It does not apply SMOTE before cross-validation, because generating synthetic samples
before fold separation can leak related observations across folds.

The decision threshold is selected on the validation partition; final performance is
reported on the untouched test partition. Values currently shown in `model_metrics.json`
are historical until the revised training pipeline is run again.

### 🚦 Risk Classification

| PD Range | Label | Verdict |
|---|---|---|
| `prob ≤ 0.40` | 🟢 LOW RISK | Repay — proceed with standard terms |
| `0.40 < prob ≤ 0.60` | 🟡 MEDIUM RISK | Review — manual assessment recommended |
| `prob > 0.60` | 🔴 HIGH RISK | Default — loan should be declined |

**Business override:** If `loan_amnt > 5 × annual_inc`, the verdict is forced to HIGH RISK and flagged as an override in the audit log.

---

## 📊 Model Performance

Metrics from `model_metrics.json` (XGBoost, LendingClub dataset):

| Metric | Value |
|---|---|
| Accuracy | 67.65% |
| Precision | 34.22% |
| Recall | 67.05% |
| F1-Score | 45.31% |
| **ROC-AUC** | **74.13%** |
| Decision threshold | 0.3445 |
| MSE | 0.2052 |
| RMSE | 0.4530 |
| MAE | 0.4131 |

### 🗂️ Confusion Matrix (from `model_metrics.json`)

```
                      Predicted: Repay    Predicted: Default
Actual: Repay          16,274  (TN)          7,729  (FP)
Actual: Default         1,976  (FN)          4,021  (TP)
```

**Why the false-positive count is high:** The model is tuned for recall — catching actual defaulters — at the cost of precision. At 34.22% precision, roughly two out of three flagged applicants would actually have repaid. This is an explicit design choice for a lending risk tool where a missed default is more costly than a rejected good borrower. SMOTE and `scale_pos_weight` improve recall on the minority class.

---

## 🏛️ Model Governance Dashboard

The role-restricted `/governance` page is available to risk managers, compliance users and administrators. It provides a read-only view of champion/challenger artifact presence and SHA-256 fingerprints, the metrics snapshots on disk, verified-outcome monitoring status, and recent decision-audit metadata. Borrower names, emails and application inputs are excluded from the audit summary.

This is an oversight surface, not an immutable model registry or approval workflow: it does not create version history, approve promotions, retrain, or replace the champion. Metric JSON files are snapshots and may be stale; review their provenance before relying on them.

## ⚖️ Group Fairness Audit

Training and standalone evaluation write `fairness_report.json` using predictions
from the untouched stratified test partition. The audit reports per-group support,
actual positive rate, selection rate, true-positive rate, false-positive rate,
precision, and confusion-matrix counts. Groups below 30 rows are suppressed by
default to reduce unstable small-sample comparisons.

By default, `addr_state` is audited because it is the configured group attribute
available in this LendingClub-style project. It is a geographic proxy, not a
protected-class attribute. This report is a screening aid, not a legal disparate-
impact or fair-lending compliance determination. Race, sex, age, and other
protected attributes are not inferred when they are absent from the source data.

Configure columns with `FAIRNESS_COLUMNS=addr_state,other_group_column` and the
suppression floor with `FAIRNESS_MIN_GROUP_SIZE=30`. Group columns are read
separately for auditing and are not added to model features.

## 🗓️ Chronological Validation

The calibrated challenger benchmark uses `issue_d` (loan origination vintage) for a chronological 60% / 20% / 20% train-validation-test split. All loans with the same origination date stay in the same partition. The earliest vintages train the models, the next vintages select the challenger and decision threshold, and the latest vintages provide the final holdout. The date column is used only to assign cohorts and is excluded from model features.

This is a more realistic forward-looking check than a random split, but it is not a complete loan-performance backtest. Validate that every loan has a fully observed and comparable default outcome window, account for right-censoring and vintage seasoning, and confirm that the source date truly represents origination. The benchmark fails rather than silently falling back to a random split when dates are missing or a partition lacks both outcome classes.

## 💰 Expected Loss Utility

`src/expected_loss.py` implements:

```text
Expected Loss = Probability of Default (PD) × Exposure at Default (EAD) × Loss Given Default (LGD)
```

Example:

```python
from src.expected_loss import calculate_expected_loss

expected_loss = calculate_expected_loss(
    probability_of_default=0.10,
    exposure_at_default=100_000,
    loss_given_default=0.40,
)
# 4000.0
```

The utility validates ranges and does not invent PD, EAD, or LGD estimates. Supply institution-approved or empirically estimated values (including an exposure definition at the default horizon and recovery/collateral costs for LGD). The existing web app's FICO-tier LGD heuristic is not a substitute for observed recovery-based LGD; this utility is not wired into live decisions until those data and governance approvals exist.

## 📊 Outcome-Based PD Monitoring

`monitoring/model_health.py` evaluates probability-of-default (PD) quality only when outcomes are explicitly marked `outcome_verified=true`. It uses the original `model_probability` recorded at prediction time, not the rule-adjusted display probability or the predicted verdict.

The monitor reports:
- Brier score and log loss
- Expected calibration error (10 probability bins)
- ROC-AUC and PR-AUC when both outcome classes are present
- Precision, recall, and F1 at a configurable decision threshold
- Verified sample count and alert reasons

It requires at least 30 verified outcomes before calculating performance metrics. It writes `outputs/model_health_report.json` and can also be run manually:

```bash
python -m monitoring.model_health
```

The current alert thresholds (Brier > 0.25, calibration error > 0.10, ROC-AUC < 0.60) are starter engineering defaults, not regulatory or institution-approved limits. Calibrate them using representative validation cohorts and risk appetite before production use.

**Safety:** monitoring only reports and logs alerts. It never starts retraining, changes a model, or promotes a challenger. A low accuracy score is not used as a substitute for probability calibration or discrimination monitoring. Verified outcome timing, selection bias, and cohort maturity still require review.

## 📉 Verified Recovery Data and Empirical LGD

The binary outcome confirmation endpoint records whether a loan defaulted or repaid; it does **not** collect cash recoveries, recovery costs, or exposure at default. Therefore those confirmations must not be treated as empirical LGD labels.

`src/recovery_data.py` builds an offline LGD dataset from a separately governed recovery export. Start with the header template at `data/templates/recovery_outcomes_template.csv` and provide one row per defaulted loan with these fields:

| Field | Meaning |
|---|---|
| `loan_id` | Stable pseudonymous loan identifier; no borrower name or direct identifier |
| `default_date` | Date the loan entered the institution's defined default state |
| `ead_at_default` | Outstanding exposure measured at the default date, using a consistent policy |
| `gross_recoveries` | Principal cash recovered through the observation date, excluding interest and fees |
| `recovery_costs` | Direct recovery/collection costs over the same observation window |
| `observation_end_date` | Date through which recoveries and costs are complete |
| `outcome_verified` | Explicit true/false verification flag from the source system |

Run after exporting an access-controlled, de-identified CSV:

```bash
python -m src.recovery_data \
  --input /secure/path/recovery_outcomes.csv \
  --output /secure/path/validated_lgd_observations.csv \
  --min-seasoning-months 12
```

The module rejects duplicate IDs, unverified outcomes, invalid amounts/dates, immature recovery windows, and derived LGD outside [0, 1]. It calculates:

```text
LGD = (EAD at default - principal recoveries + recovery costs) / EAD at default
```

It also reports loan count, total EAD, total net loss, median LGD, and exposure-weighted LGD by default vintage. The 12-month seasoning default is a configurable minimum, not a claim that all portfolios have a 12-month recovery horizon; select a horizon consistent with the institution's workout policy and validate completeness/censoring. Do not mix principal-only and total-balance recoveries or inconsistent cost definitions.

This is an offline data-preparation pipeline only. It does not write to the live app, alter FICO-tier LGD, train a model, or promote any artifact. A risk/model-governance review must approve the definition, cohort representativeness, recovery horizon, and downstream use before replacing any heuristic.

## 🧪 Calibrated Challenger Benchmark (opt-in)

The live champion is not changed by this benchmark. Run it explicitly:

```bash
python -m src.benchmark_models
```

It compares sigmoid-calibrated Logistic Regression, Random Forest, XGBoost, and
LightGBM. Calibration folds and model fitting use training data only. The
validation partition selects the candidate and its cost-sensitive probability
threshold; the held-out test partition is evaluated once for the selected
challenger. The resulting model is written to `models/challenger_model.pkl`
for shadow comparison, and its report is written to `challenger_metrics.json`.
It never overwrites or promotes `models/champion_model.pkl`.

The default relative cost assumptions are 5 units for a missed default
(false negative) and 1 unit for a false alarm (false positive). These are
illustrative—not bank policy or empirically estimated financial losses.
Set institution-approved values before running:

```bash
FALSE_NEGATIVE_COST=5 FALSE_POSITIVE_COST=1 python -m src.benchmark_models
```

A lower validation weighted-error cost is the primary selection criterion; Brier score and
PR-AUC break ties. Validation and held-out test weighted-error costs are reported,
but these are relative cost units—not currency or a true expected financial-loss
estimate. A financial-loss model requires reliable exposure-at-default (EAD) and
loss-given-default (LGD) data. Calibration quality is reported with Brier score.
No challenger should be promoted without independent review, temporal validation,
fair-lending assessment, and approval of the cost assumptions.

## 🔍 SHAP Explainability

Every prediction runs **TreeSHAP** (automatically selected for XGBoost) to compute per-feature attributions.

```
final_score   = Σ XGBoost tree outputs   (log-odds space)
probability   = sigmoid(final_score)
SHAP value_i  = feature i's contribution to (final_score − baseline_score)
```

- The top 5 features by absolute SHAP value are returned with each prediction
- Stored in `outputs/prediction_history.json` and `logs/audit_log.json`
- Visualised as a horizontal bar chart on the result page
- Positive SHAP → increases default probability; negative → decreases it

SHAP plots and a static fairness report are generated by `src/shap_explainer.py` and saved to the `explainability/` directory.

---

## 🧭 Prediction Reliability and Human Review

Every live prediction response now includes a `reliability` diagnostic object. It
checks whether numeric application values fall outside the reference dataset's
1st–99th percentile ranges, flags unseen categorical values, checks whether the
model score is close to the saved decision threshold, and measures champion /
challenger disagreement when a challenger model is available.

A `REVIEW_RECOMMENDED` status means one or more heuristic warning conditions
were triggered. It is a prompt for a qualified reviewer to inspect the case,
not an automatic decline or proof that the prediction is wrong. The diagnostic
also includes the individual flags and the features that fell outside reference
ranges.

Per-application explanations are returned with `explanation_method`. The method
is `SHAP` when the SHAP explainer successfully computes values; otherwise the
system labels the result `feature_importance_fallback`. Global feature
importance is not a true local SHAP explanation and should be interpreted
accordingly.

**Important limitation:** these reliability checks are heuristic monitoring,
not calibrated predictive uncertainty, confidence intervals, or estimates of
the probability that a prediction is correct. Univariate range checks do not
detect every multivariate distribution shift. A human review process and
independent validation are required before using these signals in lending
decisions.

## 🏗️ System Architecture

### 🔁 Prediction Flow (WebSocket Path)

```
Browser
  │  socket.emit('submit_prediction', formData)
  ▼
webapp/app.py  (Flask-SocketIO + Eventlet)
  ├─ 1.  validate_inputs()            ← field presence + numeric range
  ├─ 2.  preprocess_input()           ← build 1-row DataFrame
  ├─ 3.  create_features_live()       ← 8 engineered features
  ├─ 4.  add_economic_features()      ← macro context (constants)
  ├─ 5.  df.reindex(MODEL_FEATURES)   ← align to training column order
  │       ↕ socket progress_update → "Running Model..."
  ├─ 6.  explain_single()             ← TreeSHAP top-5
  │       ↕ socket progress_update → "Computing SHAP..."
  ├─ 7.  model.predict_proba()[0][1]  ← PD probability
  ├─ 8.  business_override_rules()    ← loan_amnt > 5×income check
  ├─ 9.  threshold_logic()            ← risk label + verdict
  ├─ 10. compute_lgd_ead_el()         ← Expected Loss components
  ├─ 11. save to prediction_history.json
  ├─ 12. log_decision() → governance.py → audit_log.json
  └─ 13. socket.emit('prediction_complete') → redirect to /result
```

### 🔧 Supporting Processes

| Module | Role |
|---|---|
| `webapp/retrain.py` | Called on drift or every 100 predictions; re-runs `src.train_model`, reloads pkl into memory |
| `monitoring/drift_detection.py` | PSI comparison of live prediction distribution vs. reference data |
| `feedback_loop.py` | Reads `prediction_history.json`, converts confirmed outcomes into labelled training rows (capped at 500) |
| `governance.py` | Appends trace ID, timestamp, user, inputs, model output, overrides to `logs/audit_log.json` |
| `src/evaluate_model.py` | Evaluates saved pkl, overwrites `model_metrics.json` |
| `src/generate_performance_plots.py` | ROC curve and confusion matrix PNG output |
| `utils/config.py` | Central config: paths, thresholds, XGBoost hyperparameters |
| `utils/preprocessor.py` | Extracts and saves `utils/model_features.pkl` from trained model |

---

## 🌐 Web Application Pages

| Route | Template | Description |
|---|---|---|
| `GET /` | `index.html` | Loan assessment form; submits over WebSocket with live progress modal |
| `GET /result` | `result.html` | Risk verdict, PD gauge, SHAP bar chart, LGD/EAD/EL cards, report link |
| `GET /dashboard` | `dashboard.html` | Model metrics tiles, confusion matrix, SHAP feature importance bars, drift status, API key generation — tabbed: Model Performance / MLOps |
| `GET /history` | `history.html` | Searchable, filterable prediction log; actual-outcome confirmation buttons |
| `GET /audit` | `audit.html` | Compliance audit trail (compliance and admin roles only) |
| `GET /reports` | `reports.html` | Card grid of all borrower reports |
| `GET /reports/<id>` | `report_detail.html` | Individual printable borrower risk report |
| `GET /compare` | `compare.html` | Side-by-side comparison of two borrowers |
| `GET /batch` | `batch.html` | CSV drag-and-drop batch scoring; downloadable results |
| `GET /heatmap` | `heatmap.html` | US state-level default probability heatmap |
| `GET /timeline` | `timeline.html` | Risk-score trend chart for a named borrower across multiple assessments |
| `GET /admin` | `admin.html` | User list, role promotion form, RBAC permissions matrix (admin only) |
| `GET /signin` | `signin.html` | Sign-in page (landing/marketing layout with particle canvas) |
| `GET /signup` | `signup.html` | Registration with email verification flow |
| `GET /forgot-password` | `forgot_password.html` | Password reset request |
| `GET /reset-password/<token>` | `reset_password.html` | Set new password with strength meter |
| `GET /api/docs` | — | Swagger UI (OpenAPI 3.0 spec from `webapp/swagger.json`) |
| `GET /health` | — | JSON health check endpoint |

---

## 🔌 REST API

The system exposes a B2B prediction endpoint alongside the web UI.

```
POST /api/v1/predict
```

**Auth:** `X-API-Key: <key>` or `Authorization: Bearer <key>`  
API keys are generated from the `/dashboard` page and stored in `webapp/aegisbank.db` (SQLite).

### 📤 Request Body (JSON)

```json
{
  "loan_amnt": 15000,
  "int_rate": 12.5,
  "annual_inc": 60000,
  "dti": 18.5,
  "fico_range_low": 700,
  "term": "36_months",
  "grade": "B",
  "purpose": "debt_consolidation"
}
```

### 📥 Response

```json
{
  "probability": 0.34,
  "risk_level": "LOW RISK",
  "verdict": "Repay",
  "expected_loss": 1240.50,
  "shap_top5": [
    {"feature": "dti", "value": 0.12},
    {"feature": "loan_to_income", "value": 0.09}
  ]
}
```

**Interactive docs:** `GET /api/docs` — full OpenAPI 3.0 spec with try-it-out.

---

## 🔐 Role-Based Access Control

Four roles enforced in `base.html` navigation and route decorators:

| Feature | Analyst | Risk Manager | Admin | Compliance |
|---|---|---|---|---|
| Loan Assessment (`/`) | ✓ | ✓ | ✓ | — |
| Batch Upload | ✓ | ✓ | ✓ | — |
| Compare | ✓ | ✓ | ✓ | — |
| Dashboard | ✓ | ✓ | ✓ | ✓ |
| History | ✓ | ✓ | ✓ | ✓ |
| Reports | ✓ | ✓ | ✓ | ✓ |
| Heatmap / Timeline | ✓ | ✓ | ✓ | ✓ |
| Override Decisions | — | ✓ | ✓ | — |
| Audit Logs | — | — | ✓ | ✓ |
| Admin Panel | — | — | ✓ | — |
| User Management | — | — | ✓ | — |

User accounts and roles are stored in `webapp/aegisbank.db` (SQLite). Role changes persist across server restarts.

---

## 📁 Project Structure

```
AI-Based-Loan-Default-Prediction/
│
├── .github/
│   └── workflows/                 # CI/CD pipeline
│
├── data/
│   ├── raw/
│   │   └── loan_dataset.csv       # LendingClub-format input CSV
│   └── processed/
│       └── cleaned_data.csv       # Auto-generated by data_preprocessing.py
│
├── models/
│   └── loan_default_model.pkl     # Saved XGBoost model (auto-generated)
│
├── outputs/
│   ├── prediction_history.json    # Rolling prediction log (capped at 500)
│   └── fairness_report.txt        # Generated by shap_explainer.py
│
├── reports/
│   └── <uuid>.txt                 # Individual borrower risk report files
│
├── src/
│   ├── data_preprocessing.py      # Clean, engineer features, save cleaned_data.csv
│   ├── train_model.py             # Train LR + RF + XGBoost, select best, save pkl
│   ├── evaluate_model.py          # Evaluate saved model, write model_metrics.json
│   ├── shap_explainer.py          # SHAP summary plots + fairness_report.txt
│   └── generate_performance_plots.py  # ROC curve + confusion matrix PNGs
│
├── utils/
│   ├── config.py                  # Paths, thresholds, XGBoost hyperparameters
│   ├── preprocessor.py            # Extract + save model_features.pkl
│   └── model_features.pkl         # Ordered feature list (auto-generated)
│
├── webapp/
│   ├── app.py                     # Flask application: routes, SocketIO, API, auth
│   ├── retrain.py                 # Triggered auto-retrain logic
│   ├── swagger.json               # OpenAPI 3.0 spec
│   ├── aegisbank.db               # SQLite: users, roles, API keys
│   ├── templates/
│   │   ├── base.html              # Shared nav, session-aware, RBAC-driven links
│   │   ├── index.html             # Loan assessment form (WebSocket submit)
│   │   ├── result.html            # Risk verdict + SHAP visualisation
│   │   ├── dashboard.html         # Metrics, confusion matrix, drift, API keys
│   │   ├── history.html           # Searchable prediction log + outcome confirm
│   │   ├── audit.html             # Compliance audit trail
│   │   ├── reports.html           # Report card grid
│   │   ├── report_detail.html     # Individual printable report
│   │   ├── compare.html           # Side-by-side borrower comparison
│   │   ├── batch.html             # CSV batch upload + results
│   │   ├── heatmap.html           # Geographic risk heatmap
│   │   ├── timeline.html          # Borrower risk trend over time
│   │   ├── admin.html             # User management + RBAC matrix
│   │   ├── signin.html            # Sign-in (with marketing landing)
│   │   ├── signup.html            # Registration + email verification
│   │   ├── forgot_password.html   # Password reset request
│   │   └── reset_password.html    # Set new password + strength meter
│   └── static/
│       ├── css/style.css          # Full UI stylesheet (Syne + DM Sans + DM Mono)
│       └── js/script.js           # WebSocket handlers, gauge animation, counter FX
│
├── monitoring/
│   └── drift_detection.py         # PSI-based feature drift monitor
│
├── explainability/                # SHAP plot PNGs (auto-generated)
├── logs/
│   └── audit_log.json             # Append-only governance log
├── notebooks/                     # Exploratory analysis notebooks
│
├── feedback_loop.py               # Prediction history → labelled training rows
├── governance.py                  # Per-prediction compliance logging
├── model_metrics.json             # Auto-generated training metrics
├── challenger_metrics.json        # Challenger model comparison metrics
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run.sh
├── test_predict.py                # Prediction unit tests
├── test_hf_integration.py         # Hugging Face Hub integration tests
└── update_html.py                 # Utility: bulk HTML template updates
```

---

## ⚙️ Setup & Usage

### 📋 Prerequisites

- Python 3.9+
- pip

### 1️⃣ Clone

```bash
git clone https://github.com/Ashwani4545/AI-Based-Loan-Default-Prediction.git
cd AI-Based-Loan-Default-Prediction
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies from `requirements.txt`:

```
flask>=3.0.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
joblib>=1.3.0
matplotlib>=3.7.0
imbalanced-learn>=0.11.0
shap>=0.43.0
huggingface_hub>=0.20.0
transformers>=4.30.0
```

Flask-SocketIO and Eventlet are also required for WebSocket support. Add them if not already present:

```bash
pip install flask-socketio eventlet flask-swagger-ui
```

### 3️⃣ Add Dataset

Place a LendingClub-format CSV at:

```
data/raw/loan_dataset.csv
```

Required columns include: `loan_amnt`, `int_rate`, `installment`, `annual_inc`, `dti`, `fico_range_low`, `fico_range_high`, `revol_bal`, `revol_util`, `open_acc`, `total_acc`, `delinq_2yrs`, `inq_last_6mths`, `pub_rec`, `term`, `grade`, `sub_grade`, `emp_length`, `home_ownership`, `verification_status`, `purpose`, `addr_state`, `loan_status` (target: `0`=Repay, `1`=Default).

### 4️⃣ Preprocess

```bash
python -m src.data_preprocessing
```

Outputs `data/processed/cleaned_data.csv`.

### 5️⃣ Train the XGBoost model and save inference artifacts

```bash
python -m src.train_model
```

The current training pipeline trains the XGBoost model and writes the complete inference bundle:
- `models/champion_model.pkl` — trained classifier
- `models/preprocessor.pkl` — training-only imputer, ordered feature names, and categorical schema
- `utils/model_features.pkl` — ordered model feature list
- `model_metrics.json` — validation-selected threshold and held-out test metrics
- `fairness_report.json` — group-level screening metrics

**Do not deploy a newly trained model without its matching `models/preprocessor.pkl` artifact.** The Flask prediction path deliberately rejects inference when that artifact is missing or incompatible.

### 6️⃣ (Optional) SHAP Plots + Fairness Report

```bash
python -m src.shap_explainer
```

Saves explainability plots and fairness outputs under the configured output directories.

### 7️⃣ (Optional) Evaluate Saved Model

```bash
python -m src.evaluate_model
```

Evaluates the saved model and updates its metrics report.

### 8️⃣ Run the Application

```bash
python webapp/app.py
```

Open: **http://127.0.0.1:5000**

Or use the included shell script:

```bash
bash run.sh
```

---

## 🐳 Docker

```bash
docker-compose up --build
```

Open: **http://localhost:5000**

The Docker image uses Python 3.11 and starts the Flask application with Gunicorn. Build/deploy readiness requires the trained model, feature schema, processed reference data, and matching preprocessing artifact to be present in the build context.

## ⚙️ Continuous Integration and Docker publishing

The GitHub Actions workflow runs Python compilation, unit tests, Flask startup checks, and a Docker image build on pushes and pull requests to `main`. It reports deployment readiness separately from code CI: when `models/preprocessor.pkl` is absent or incompatible, CI can still validate the code and build the image, but it marks the deployment as blocked and will not publish the image.

Docker Hub publishing is optional and is disabled unless the repository variable `ENABLE_DOCKERHUB_PUBLISH` is set to `true`. Publishing additionally requires the model bundle to pass the readiness check. Configure these repository secrets:
- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

**Inference artifact preparation (does not train a model):** the repository intentionally does not commit `models/preprocessor.pkl`. Before a local Docker build, run:

```bash
python -m src.prepare_inference_artifact
docker-compose up --build
```

The preparation command reuses the existing training feature pipeline and deterministic split only to fit the train-partition imputer. It does **not** call XGBoost training, tuning, evaluation, or model promotion. It verifies the resulting feature order against `utils/model_features.pkl` and the existing champion model, and records a SHA-256 model hash. It aborts without writing a usable artifact if those schemas do not match.

GitHub Actions performs the same preparation step before the Flask readiness check and Docker build. Publishing remains gated on the verified artifact. If preparation fails, the saved champion and the committed feature schema are inconsistent; do not bypass that check or substitute a preprocessor from another model.


### Runtime configuration and training controls

The Flask app reads its runtime configuration from environment variables:
- `AEGIS_SECRET_KEY` — required in production; use a long, random secret.
- `DATABASE_URL` — optional SQLAlchemy database URL. If unset, the app uses `AEGIS_DATABASE_PATH` (default: `webapp/aegisbank.db`).
- `AEGIS_DATABASE_PATH` — persistent SQLite file path when `DATABASE_URL` is not set. Mount persistent storage at this path in container deployments.
- `DATABASE_AUTO_CREATE` — defaults to `true` for first-run table creation. This is not a schema migration system; use controlled migrations for schema changes.
- `SEED_DEMO_USERS` — defaults to `false`. Demo accounts are created only when explicitly enabled outside production.
- `MODEL_RETRAINING_ENABLED` — defaults to `false`. Both scheduled/drift-triggered retraining and the manual retraining API are disabled unless an operator explicitly opts in.

Runtime databases, compiled Python files, logs, and generated borrower reports are excluded from the current source tree. Removing a file from the current branch does not erase it from older Git history; if a database or report ever contained real borrower data or credentials, treat those values as exposed and rotate credentials / perform an approved history cleanup.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.9+ |
| **ML — Core** | XGBoost 2.0+, scikit-learn 1.3+ |
| **ML — Explainability** | SHAP 0.43+ (TreeSHAP) |
| **ML — Imbalance** | imbalanced-learn 0.11+ (SMOTE) |
| **ML — NLP / Zero-shot** | Hugging Face `transformers` + `huggingface_hub` |
| **Data** | Pandas 2.0+, NumPy 1.24+ |
| **Visualisation** | Matplotlib 3.7+, Seaborn |
| **Web Framework** | Flask 3.0+, Flask-SocketIO, Eventlet |
| **API Docs** | Flask-Swagger-UI (OpenAPI 3.0) |
| **Frontend** | HTML5, CSS3 (custom design system), JavaScript (Socket.IO client, Chart.js) |
| **Storage** | SQLite (`aegisbank.db`), JSON flat files |
| **Serialisation** | Joblib, Pickle, Hugging Face Hub |
| **Containerisation** | Docker, Docker Compose |
| **CI/CD** | GitHub Actions (`.github/workflows/`) |

---

## 🎯 Design Decisions

**📈 Model selection by profit, not accuracy.** Accuracy on an imbalanced dataset is misleading. The training loop picks the model with the highest simulated profit score, which penalises missed defaults at their full loan value.

**🔗 Feature alignment via `reindex`.** `model_features.pkl` records the exact ordered column list at training time. Every inference call ends with `df.reindex(MODEL_FEATURES, fill_value=0)` to guarantee column order and handle any missing fields without silent errors.

**🎚️ Decision threshold = 0.3445.** Lower than 0.5, deliberately. In a lending context, a False Negative (missed defaulter) carries a higher cost than a False Positive (rejected good borrower). The threshold is set at the value that maximised profit on the validation set.

**⚖️ SMOTE + `scale_pos_weight`.** Two independent mechanisms for class imbalance — SMOTE at the data level, `scale_pos_weight` at the model level — giving the minority class sufficient signal without over-dependence on either technique alone.

**📡 WebSocket progress streaming.** The prediction pipeline takes several seconds (preprocessing → SHAP → model). Rather than a blocking POST, the form submits over SocketIO and the server emits `progress_update` events at each stage, so the user sees a live progress modal.

**🗄️ Flat JSON for storage.** `prediction_history.json` is capped at 500 entries. `audit_log.json` is append-only. Both are intentional for a single-machine deployment; a production multi-user deployment would replace these with a relational database.

**📜 Governance logging decoupled from app.** `governance.py` is a standalone module called by `app.py`. This keeps compliance logging separate from business logic and easier to swap out for an immutable append-only store.

---

## 📄 License

This project is developed for academic and research purposes. See `LICENSE.txt` for full terms.

---

## 👨‍💻 Author

**Ashwani Pandey** — MCA Final Year Project  
GitHub: [@Ashwani4545](https://github.com/Ashwani4545)

## Model approval and maker-checker governance

Risk managers and administrators can submit the saved challenger model and its metrics snapshot for independent review at /governance/approvals. Risk managers, compliance reviewers and administrators can approve or reject a pending request, but the original requester cannot decide their own request. The workflow records SHA-256 fingerprints of both files and re-checks them at decision time; changed files invalidate the pending review.

Requests and decisions are separate append-only SQLite events in the configured approval-ledger database. Database triggers reject updates and deletes to this event table. This is application-level tamper resistance, not a substitute for protected backups, database access controls or an external immutable/WORM audit store.

**Approval does not promote a model.** The workflow never replaces the champion artifact, reloads inference, retrains, or changes production traffic. Any future deployment promotion must remain a separate, explicitly authorised release operation.


## Additional validation and deployment hardening

- Model approval HTML forms require a session-bound CSRF token. Invalid or missing tokens are rejected before a request or decision is processed.
- The approval event ledger is a SQLite append-only event table. Set `MODEL_APPROVAL_DATABASE_PATH` to a persistent mounted SQLite file; when `DATABASE_URL` points to a server database, explicitly configure this path (or `AEGIS_DATABASE_PATH`) so the ledger is not silently stored in an ephemeral container filesystem. Docker Compose mounts the ledger under the persistent `/app/instance` volume.
- The Docker image runs Gunicorn as an unprivileged `appuser`; only runtime directories are writable by that account.
- `src.model_validation` provides offline Brier score, expected calibration error, population stability index (PSI), and optional group fairness screening. Example:

```python
from src.model_validation import validate_prediction_sample

report = validate_prediction_sample(
    y_true, predicted_probabilities,
    reference_probabilities=reference_probabilities,
    groups=group_labels,
    threshold=0.5,
    min_group_size=30,
)
```

These outputs are diagnostics, not automatic pass/fail decisions or legal compliance conclusions. Use sufficiently mature verified outcomes, institution-approved limits, and review proxy-group limitations before operational use. The helper does not train, tune, promote, or modify any model.

CI exercises these checks through the unit-test suite. Model training and champion replacement are not part of the CI job.
