# Staging Demo and End-to-End Checklist

Use only synthetic applications and dedicated staging accounts. Do not use real customer data.

## Pre-demo

- [ ] Record the deployed Git commit SHA and image digest.
- [ ] Confirm HTTPS and valid certificate.
- [ ] Confirm \`/health\` returns HTTP 200 and all checks are true.
- [ ] Confirm \`MODEL_RETRAINING_ENABLED=false\`.
- [ ] Confirm \`SEED_DEMO_USERS=false\`.
- [ ] Confirm database and approval ledger use persistent storage.
- [ ] Confirm no production secrets or borrower data appear in logs.

## Functional scenarios

- [ ] Sign in and sign out.
- [ ] Submit a valid synthetic application.
- [ ] Submit invalid input and verify validation feedback.
- [ ] Review PD/risk output and SHAP explanation where available.
- [ ] Review prediction history and audit metadata.
- [ ] Open the governance dashboard with an authorized role.
- [ ] Attempt governance access with an unauthorized role and verify denial.
- [ ] Submit a challenger review request as maker.
- [ ] Attempt self-approval and verify rejection.
- [ ] Approve/reject using a different reviewer with a meaningful rationale.
- [ ] Verify approval does not alter or promote the champion.
- [ ] Verify monitoring reports only use explicitly verified outcomes.
- [ ] Restart the service and verify persistent records remain.

## Evidence log

| Scenario | Tester | Date/time | Result | Evidence reference |
|---|---|---|---|---|
| Readiness | | | | |
| Login/logout | | | | |
| Valid prediction | | | | |
| Invalid prediction | | | | |
| Role authorization | | | | |
| Maker-checker | | | | |
| Persistence after restart | | | | |
| Champion unchanged | | | | |
| Retraining disabled | | | | |

## Exit criteria

All required scenarios pass, no critical/high security issue remains open, the champion model fingerprint is unchanged, and an operator signs off the evidence log. A demo pass is not a production or regulatory approval.
