"""Secret recovery from signatures: two statistical estimators and mask reuse."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .scheme import Signature


def _round_half_up(values: np.ndarray) -> np.ndarray:
    return np.floor(values + 0.5).astype(np.int64)


def aligned_samples(signatures: Sequence[Signature]) -> np.ndarray:
    """Return one row c*z = s + c*y per signature: the secret plus symmetric noise."""
    return np.array([signature.c * signature.z for signature in signatures])


def estimate_by_mean(samples: np.ndarray) -> np.ndarray:
    return _round_half_up(samples.mean(axis=0))


def estimate_by_midrange(samples: np.ndarray) -> np.ndarray:
    return _round_half_up((samples.max(axis=0) + samples.min(axis=0)) / 2)


def recover_from_reused_mask(first: Signature, second: Signature) -> np.ndarray:
    """Return s from two signatures with the same mask: z1 - z2 = (c1 - c2) * s."""
    if first.c == second.c:
        raise ValueError("mask reuse reveals the secret only for different challenges")
    return (first.z - second.z) // (first.c - second.c)
