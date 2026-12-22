"""Exact or normal-approximation predictions that the experiments are compared with."""

from __future__ import annotations

import math

from .scheme import DEFAULT_PARAMS, Params


def acceptance_probability(params: Params = DEFAULT_PARAMS) -> float:
    accepted_values = 2 * (params.mask_bound - params.eta) + 1
    mask_values = 2 * params.mask_bound + 1
    return (accepted_values / mask_values) ** params.n


def mean_success_probability(signatures: int, params: Params = DEFAULT_PARAMS) -> float:
    """Return P(one coordinate is right) for the mean, by the central limit theorem."""
    mask_variance = ((2 * params.mask_bound + 1) ** 2 - 1) / 12
    return math.erf(0.5 * math.sqrt(signatures / (2 * mask_variance)))


def midrange_success_probability(
    signatures: int, params: Params = DEFAULT_PARAMS
) -> float:
    """Return the exact P(one coordinate is right) for the midrange."""
    mask_values = 2 * params.mask_bound + 1

    def all_within(low_gap: int, high_gap: int) -> float:
        return (max(mask_values - low_gap - high_gap, 0) / mask_values) ** signatures

    def extremes_at(low_gap: int, high_gap: int) -> float:
        return (
            all_within(low_gap, high_gap)
            - all_within(low_gap + 1, high_gap)
            - all_within(low_gap, high_gap + 1)
            + all_within(low_gap + 1, high_gap + 1)
        )

    # Rounding half up maps an extreme sum of 0 or -1 to the right value.
    return sum(
        extremes_at(gap, gap) + extremes_at(gap, gap + 1) for gap in range(mask_values)
    )
