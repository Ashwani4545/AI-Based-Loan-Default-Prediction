"""Validate observed default recoveries and derive empirical LGD observations.

Expected input CSV columns:
loan_id, default_date, ead_at_default, gross_recoveries,
recovery_costs, observation_end_date, outcome_verified

gross_recoveries must represent principal recoveries measured consistently.
Only verified, seasoned default records are accepted. This module deliberately
does not infer recovery amounts from the binary outcome-confirmation UI.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "loan_id",
    "default_date",
    "ead_at_default",
    "gross_recoveries",
    "recovery_costs",
    "observation_end_date",
    "outcome_verified",
}


def _parse_verified(values):
    normalized = values.astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "yes": True,
               "false": False, "0": False, "no": False}
    parsed = normalized.map(mapping)
    if parsed.isna().any():
        raise ValueError("outcome_verified must contain only true/false, yes/no, or 1/0.")
    return parsed.astype(bool)


def build_lgd_observations(records, min_seasoning_months=12):
    """Return validated default-level LGD observations.

    LGD = (EAD at default - principal recoveries + recovery costs) / EAD.
    observation_end_date must be at least min_seasoning_months after default.
    """
    if min_seasoning_months < 0:
        raise ValueError("min_seasoning_months cannot be negative.")
    missing = sorted(REQUIRED_COLUMNS - set(records.columns))
    if missing:
        raise ValueError(f"Recovery data missing required columns: {missing}")

    data = records.copy()
    if data.empty:
        raise ValueError("Recovery data contains no records.")
    if data["loan_id"].isna().any() or data["loan_id"].astype(str).str.strip().eq("").any():
        raise ValueError("loan_id must be present for every record.")
    if data["loan_id"].duplicated().any():
        raise ValueError("loan_id must be unique; resolve duplicate recovery records first.")

    data["outcome_verified"] = _parse_verified(data["outcome_verified"])
    if not data["outcome_verified"].all():
        raise ValueError("Unverified outcomes are not eligible for LGD estimation.")

    for column in ("default_date", "observation_end_date"):
        data[column] = pd.to_datetime(data[column], errors="coerce", format="mixed")
        if data[column].isna().any():
            raise ValueError(f"{column} contains missing or invalid dates.")
    if (data["observation_end_date"] < data["default_date"]).any():
        raise ValueError("observation_end_date cannot precede default_date.")

    for column in ("ead_at_default", "gross_recoveries", "recovery_costs"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        if (data[column] < 0).any():
            raise ValueError(f"{column} cannot contain negative values.")

    if (data["ead_at_default"] <= 0).any():
        raise ValueError("ead_at_default must be greater than zero.")
    if (data["gross_recoveries"] > data["ead_at_default"]).any():
        raise ValueError(
            "gross_recoveries cannot exceed ead_at_default; provide consistently "
            "defined principal recoveries, excluding interest and fees."
        )

    seasoned_through = data["default_date"] + pd.DateOffset(months=min_seasoning_months)
    immature = data["observation_end_date"] < seasoned_through
    if immature.any():
        raise ValueError(
            f"{int(immature.sum())} records have less than {min_seasoning_months} "
            "months of recovery observation; exclude or wait for seasoning."
        )

    data["net_loss"] = (
        data["ead_at_default"] - data["gross_recoveries"] + data["recovery_costs"]
    )
    data["lgd"] = data["net_loss"] / data["ead_at_default"]
    if ((data["lgd"] < 0) | (data["lgd"] > 1)).any():
        raise ValueError(
            "Derived LGD falls outside [0, 1]. Review recovery/cost definitions; "
            "do not silently clip observed loss rates."
        )

    data["default_vintage"] = data["default_date"].dt.to_period("M").astype(str)
    return data[[
        "loan_id", "default_date", "default_vintage", "observation_end_date",
        "ead_at_default", "gross_recoveries", "recovery_costs", "net_loss", "lgd",
    ]].sort_values(["default_date", "loan_id"]).reset_index(drop=True)


def summarize_lgd_by_vintage(observations):
    """Return exposure-weighted LGD and support by default month."""
    required = {"default_vintage", "ead_at_default", "net_loss", "lgd"}
    if not required.issubset(observations.columns):
        raise ValueError(f"Observations must contain {sorted(required)}.")
    summary = observations.groupby("default_vintage", as_index=False).agg(
        loan_count=("lgd", "size"),
        total_ead=("ead_at_default", "sum"),
        total_net_loss=("net_loss", "sum"),
        median_lgd=("lgd", "median"),
    )
    summary["exposure_weighted_lgd"] = summary["total_net_loss"] / summary["total_ead"]
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build verified, seasoned LGD observations.")
    parser.add_argument("--input", required=True, help="Recovery outcomes CSV")
    parser.add_argument("--output", required=True, help="Destination LGD observations CSV")
    parser.add_argument("--min-seasoning-months", type=int, default=12)
    args = parser.parse_args()

    source = pd.read_csv(args.input)
    observations = build_lgd_observations(source, args.min_seasoning_months)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    observations.to_csv(output, index=False)
    print(f"Saved {len(observations)} verified LGD observations to {output}")
    print(summarize_lgd_by_vintage(observations).to_string(index=False))


if __name__ == "__main__":
    main()
