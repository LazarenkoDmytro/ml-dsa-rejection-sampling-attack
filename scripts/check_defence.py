"""Test on 1.6 million protected signatures that the mean of c*z does not depend on s.

Run: uv run python scripts/check_defence.py
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pythonproject10.toysign import attack, scheme, theory

KEYS = 64
SIGNATURES_PER_KEY = 25_000
FIRST_SEED = 5000
WORKERS = 6


def measure_key(seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the secret, the standardized sample mean of c*z, and the attempts."""
    rng = np.random.default_rng(seed)
    public_key, secret = scheme.keygen(rng)
    results = [
        scheme.sign_protected(public_key, secret, f"{i}".encode(), rng)
        for i in range(SIGNATURES_PER_KEY)
    ]
    samples = attack.aligned_samples([signature for signature, _ in results])
    accepted_bound = scheme.DEFAULT_PARAMS.mask_bound - scheme.DEFAULT_PARAMS.eta
    variance = ((2 * accepted_bound + 1) ** 2 - 1) / 12
    standardized = samples.mean(axis=0) / math.sqrt(variance / SIGNATURES_PER_KEY)
    return secret, standardized, sum(attempts for _, attempts in results)


def main() -> None:
    seeds = range(FIRST_SEED, FIRST_SEED + KEYS)
    with ProcessPoolExecutor(WORKERS) as pool:
        secrets, means, attempts = zip(*pool.map(measure_key, seeds))
    secret, mean = np.concatenate(secrets), np.concatenate(means)
    correlation = (secret * mean).sum() / math.sqrt((secret**2).sum())
    print(f"chi-square {(mean**2).sum():.1f} for {mean.size} degrees of freedom")
    print(f"correlation with s: {correlation:.2f} standard deviations")
    print(
        f"accepted {KEYS * SIGNATURES_PER_KEY / sum(attempts):.4f}, "
        f"theory {theory.acceptance_probability():.4f}"
    )


if __name__ == "__main__":
    main()
