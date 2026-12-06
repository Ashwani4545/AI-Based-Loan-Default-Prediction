"""Expected credit loss utilities using explicit PD, EAD, and LGD inputs.

Expected loss = probability of default × exposure at default × loss given default.
This module does not estimate PD, EAD, or LGD; callers must supply validated,
institution-approved values or empirically observed estimates.
"""
import numpy as np


def calculate_expected_loss(probability_of_default, exposure_at_default,
                            loss_given_default):
    """Calculate expected loss; accepts scalars or broadcast-compatible arrays."""
    pd_value = np.asarray(probability_of_default, dtype=float)
    ead_value = np.asarray(exposure_at_default, dtype=float)
    lgd_value = np.asarray(loss_given_default, dtype=float)

    if not np.isfinite(pd_value).all() or ((pd_value < 0) | (pd_value > 1)).any():
        raise ValueError("Probability of default must be finite and within [0, 1].")
    if not np.isfinite(ead_value).all() or (ead_value < 0).any():
        raise ValueError("Exposure at default must be finite and non-negative.")
    if not np.isfinite(lgd_value).all() or ((lgd_value < 0) | (lgd_value > 1)).any():
        raise ValueError("Loss given default must be finite and within [0, 1].")

    result = pd_value * ead_value * lgd_value
    return float(result) if result.ndim == 0 else result
