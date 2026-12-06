# AegisBank Deployment Runbook

## Deployment status

The repository's CI pipeline passed on commit \`463953d370fc7554fa80ddcc07bcb53138bfeec6\` (run 47685055500). It installed dependencies, compiled Python modules, ran unit tests, checked Flask deployment readiness, and built the Docker image. The image was not published and no external staging environment was provisioned.

This runbook describes the remaining operator-controlled deployment steps. Do not treat a successful CI run as proof of a live deployment.

## Safety invariants

- Keep \`MODEL_RETRAINING_ENABLED=false\`.
- Do not run \`src.train_model\`, benchmark/training workflows, or any retraining endpoint during deployment.
- Do not replace or promote the champion model as part of staging.
- Do not enable demo-user seeding in a shared environment.
- Use synthetic test applications only; never upload real borrower data to a college demo environment.
- A staging approval decision is a governance record only; it does not promote the challenger.

## Required environment

Set these values in the deployment platform's secret/environment manager:

| Variable | Required value |
|---|---|
| \`AEGIS_SECRET_KEY\` | A newly generated, high-entropy secret; never commit it |
| \`FLASK_ENV\` | \`production\` |
| \`MODEL_RETRAINING_ENABLED\` | \`false\` |
| \`DATABASE_AUTO_CREATE\` | \`true\` for the current SQLite bootstrap; use reviewed migrations before production |
| \`SEED_DEMO_USERS\` | \`false\` |
| \`AEGIS_DATABASE_PATH\` | Persistent writable path, e.g. \`/app/instance/aegisbank.db\` |
| \`MODEL_APPROVAL_DATABASE_PATH\` | Persistent writable path, e.g. \`/app/instance/model_approvals.db\` |

Generate a secret locally with \`python -c "import secrets; print(secrets.token_urlsafe(48))"\`. Store the result only in the host's secret manager. Do not paste it into GitHub, chat, logs, or this runbook.

The two SQLite files must live on persistent storage. Back up both databases, restrict access to the volume, and test restore procedures. SQLite is suitable for a controlled demonstration/single-instance deployment; it is not a substitute for a managed high-availability database or WORM audit storage.

## Docker Compose staging

1. Provision a Linux host or managed container environment with Docker Engine and the Compose plugin.
2. Clone the repository at the reviewed commit. Do not use a floating branch for a formal demonstration.
3. Configure the required variables in the host environment or a protected \`.env\` file outside version control.
4. Confirm the host firewall exposes only the intended HTTPS reverse proxy. Do not expose port 5000 directly to the public internet.
5. Build and start the service:

   \`\`\`bash
   docker compose build
   docker compose up -d
   docker compose ps
   \`\`\`

6. Terminate TLS at a managed reverse proxy/load balancer. Configure forwarded headers only if the proxy is trusted and the Flask deployment is configured accordingly.
7. Run the smoke test from a machine that can reach the service:

   \`\`\`bash
   python scripts/deployment_smoke_test.py --base-url https://YOUR-STAGING-HOST
   \`\`\`

8. Review container logs for startup errors. Never paste logs containing secrets or borrower data into public issue trackers.
9. Verify the persistent volume survives a controlled container recreation before accepting the staging environment.

## Smoke test scope

The script checks the public readiness endpoint, sign-in page, and metrics endpoint. It does not authenticate as a user, create a loan application, verify role permissions, or test maker-checker decisions. Those require operator-created test accounts and the manual scenarios in \`docs/DEMO_CHECKLIST.md\`.

A readiness response must report all prediction-critical checks as true: model loaded, feature schema loaded, preprocessor loaded, and reference data loaded. A failed check is a deployment blocker.

## Manual end-to-end acceptance

- Sign in with an operator-created staging account.
- Submit a synthetic, valid application and confirm a prediction is returned.
- Submit invalid/missing fields and confirm validation rejects the request without a server error.
- Confirm the prediction explanation is displayed and the result is recorded in history.
- Verify an analyst cannot access risk-manager/admin-only governance routes.
- Verify an authorized risk manager/compliance/admin can view governance pages according to the configured role policy.
- Submit a challenger approval request as a maker and confirm the same account cannot decide it.
- Decide the request using a separate reviewer account and a substantive rationale.
- Confirm the approval event is recorded and the champion artifact hash/path remains unchanged.
- Confirm retraining remains disabled and no training process was launched.
- Restart/recreate the container and verify accounts, prediction history, and approval records persist.

Record date, commit SHA, tester, environment, pass/fail, and sanitized evidence for each scenario.

## Rollback

1. Stop traffic at the reverse proxy.
2. Redeploy the last known-good image/commit.
3. Preserve the persistent volume; do not delete or recreate the database files.
4. Re-run the smoke test and confirm champion model artifacts are unchanged.
5. Record the rollback reason and deployment identifiers in the operational log.

## Production gate

Do not describe the system as production-approved until security review, institution-approved model thresholds, representative out-of-time validation, data-protection review, accessibility review, database migration/backup testing, monitoring ownership, incident response, and legal/compliance sign-off are complete. The repository's engineering checks do not establish regulatory compliance or credit decision suitability.
