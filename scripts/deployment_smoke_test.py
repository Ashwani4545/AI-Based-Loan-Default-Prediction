#!/usr/bin/env python3
"""Non-destructive HTTP smoke checks for a deployed AegisBank instance."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def fetch_json(url: str, timeout: float) -> tuple[int, object]:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "aegisbank-smoke-test/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = response.status
        body = response.read().decode("utf-8")
    return status, json.loads(body)


def check_page(url: str, timeout: float) -> int:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aegisbank-smoke-test/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Base URL, e.g. https://staging.example.com")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    failures: list[str] = []

    try:
        status, health = fetch_json(f"{base}/health", args.timeout)
        checks = health.get("checks", {}) if isinstance(health, dict) else {}
        print(f"/health: HTTP {status}; status={health.get('status') if isinstance(health, dict) else 'invalid'}")
        if status != 200 or health.get("status") != "ready" or not checks or not all(checks.values()):
            failures.append(f"readiness checks failed: {checks}")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        failures.append(f"/health request failed: {exc}")

    try:
        status = check_page(f"{base}/signin", args.timeout)
        print(f"/signin: HTTP {status}")
        if status != 200:
            failures.append(f"/signin returned HTTP {status}")
    except (OSError, urllib.error.URLError) as exc:
        failures.append(f"/signin request failed: {exc}")

    try:
        status, metrics = fetch_json(f"{base}/api/metrics", args.timeout)
        print(f"/api/metrics: HTTP {status}; JSON type={type(metrics).__name__}")
        if status != 200 or not isinstance(metrics, dict):
            failures.append("/api/metrics did not return a JSON object")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        failures.append(f"/api/metrics request failed: {exc}")

    if failures:
        print("SMOKE TEST FAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("SMOKE TEST PASSED. This is not a substitute for authenticated end-to-end testing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
