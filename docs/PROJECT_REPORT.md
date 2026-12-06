# AegisBank: AI-Based Loan Default Prediction System

## 1. Abstract

AegisBank is a Python machine-learning and Flask web application for estimating loan default probability from LendingClub-style application data. The project combines an XGBoost champion model, preprocessing and feature alignment, SHAP-based explanation, a browser interface, REST endpoints, prediction history, model monitoring, and model-governance workflows. The design goal is to make a model-assisted risk assessment demonstrable and auditable while keeping model training and model promotion separate from live inference.

This is an academic engineering prototype. It is not a bank-approved underwriting system, a regulated credit bureau, or evidence of compliance with any particular law or supervisory standard.

## 2. Problem statement

Loan default risk assessment requires consistent analysis of borrower and loan characteristics. A predictive model can help estimate probability of default, but a usable application must also address input validation, explanation, operational monitoring, access control, auditability, and controlled model change. A model score alone is insufficient for a responsible lending workflow.

## 3. Objectives

- Build an end-to-end inference path using Python, XGBoost, and Flask.
- Keep inference feature preparation aligned with the saved model feature schema.
- Present probability/risk outputs and local explanations where supported.
- Provide role-restricted governance and approval workflows.
- Monitor prediction quality only when outcomes are explicitly verified.
- Add deployment checks and containerization without automatically retraining or replacing the champion model.

## 4. Technology stack

| Layer | Technology |
|---|---|
| Language and data | Python, pandas, NumPy |
| Machine learning | XGBoost, scikit-learn |
| Explainability | SHAP |
| Web application | Flask, Flask-Login, Flask-SocketIO |
| Persistence | SQLite / Flask-SQLAlchemy |
| Packaging | Docker, Docker Compose |
| Quality checks | pytest, Python compileall, GitHub Actions |

## 5. System architecture

\`\`\`mermaid
flowchart TD
    A[Loan application input] --> B[Flask validation and preprocessing]
    B --> C[Saved champion model]
    C --> D[Probability of default]
    D --> E[Risk presentation and explanation]
    E --> F[Prediction history and audit metadata]
    F --> G[Verified outcome monitoring]
    H[Saved model and metrics artifacts] --> I[Governance dashboard]
    J[Challenger artifact] --> K[Maker-checker approval ledger]
    K --> I
    L[Docker and CI pipeline] --> M[Deployment readiness checks]
\`\`\`

## 6. Main workflow

1. The user submits loan application fields through the Flask interface or supported API.
2. The application validates input and applies the inference preprocessing pipeline.
3. The saved champion model estimates default probability.
4. The application derives a risk presentation and provides SHAP explanation when available.
5. Prediction and governance metadata are stored for authorized review.
6. Verified outcomes can feed monitoring metrics; unverified labels are excluded.
7. Candidate model review is handled through a separate maker-checker event workflow. Recording an approval does not itself promote the candidate.

## 7. Governance and safeguards

- Role-restricted governance routes separate general analysis from risk/compliance review.
- Approval requests and decisions are separate events; the requester cannot decide their own request.
- Artifact hashes are checked again at decision time to detect candidate changes.
- Session-bound CSRF tokens protect the model approval forms.
- Monitoring uses explicitly verified outcomes and a minimum sample requirement.
- Model retraining is disabled by default in deployment configuration.
- The champion model is not changed by the approval workflow.

The SQLite approval ledger uses append-only database triggers in this application. This is not equivalent to independently administered WORM storage, tamper-evident external logging, or a certified model registry.

## 8. Reported model metrics and interpretation

The repository README currently reports historical metrics from \`model_metrics.json\`: accuracy 67.65%, precision 34.22%, recall 67.05%, F1 45.31%, and ROC-AUC 74.13%, with a displayed decision threshold of 0.3445. These figures must be treated as historical repository values, not as newly reproduced results or guaranteed performance on future applicants.

Precision at 34.22% means that, for the evaluation represented by that snapshot, many positive/default flags may be false positives. A credit decision process must consider this error cost and must not use accuracy alone. Revalidate on representative, sufficiently seasoned, out-of-time data before any real lending use. No claim of 98% accuracy or a specific reduction in defaults is made by this report.

## 9. Testing and CI evidence

GitHub Actions run 47685055500 for commit \`463953d370fc7554fa80ddcc07bcb53138bfeec6\` completed successfully. Its job summary records successful dependency installation, Python compilation, unit tests, preparation of a matching inference artifact without training, Flask import/readiness checks, and Docker image build. Docker publishing was skipped because the publish gate was not enabled.

This evidence verifies the automated pipeline for that commit. It does not prove an external staging deployment, full browser-based acceptance, load performance, security certification, or production readiness.

## 10. Limitations and future work

- Validate model performance using representative, out-of-time cohorts with mature outcomes and documented sampling.
- Review calibration, stability, subgroup performance, proxy risks, and false-positive/false-negative costs with qualified stakeholders.
- Establish approved decision thresholds and human review/appeal procedures.
- Replace demo-grade SQLite deployment with an institution-approved persistent database and managed audit retention where required.
- Add authenticated browser/API end-to-end tests, dependency vulnerability scanning, secret scanning, and load testing.
- Complete privacy, security, accessibility, legal, and compliance reviews before operational use.
- Validate any alternative-data source for lawful basis, consent, necessity, data minimization, quality, and disparate impact before integration.

## 11. Conclusion

AegisBank demonstrates an end-to-end AI-assisted loan-risk application with explainability, monitoring, role-based governance, controlled model review, and containerized delivery. Its strongest contribution is the combination of prediction with operational and governance controls. Further validation and institutional review are necessary before the system can support real credit decisions.
