"""Matrix model of Fiat-Shamir signing, with and without rejection sampling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    n: int = 8
    m: int = 16
    q: int = 1009
    mask_bound: int = 20
    eta: int = 3


DEFAULT_PARAMS = Params()


@dataclass(frozen=True)
class PublicKey:
    matrix: np.ndarray
    t: np.ndarray


@dataclass(frozen=True)
class Signature:
    c: int
    z: np.ndarray


def public_vector(matrix: np.ndarray, secret: np.ndarray, q: int) -> np.ndarray:
    return matrix @ secret % q


def keygen(
    rng: np.random.Generator, params: Params = DEFAULT_PARAMS
) -> tuple[PublicKey, np.ndarray]:
    matrix = rng.integers(0, params.q, size=(params.m, params.n))
    secret = rng.integers(-params.eta, params.eta, size=params.n, endpoint=True)
    return PublicKey(matrix, public_vector(matrix, secret, params.q)), secret


def sample_mask(
    rng: np.random.Generator, params: Params = DEFAULT_PARAMS
) -> np.ndarray:
    bound = params.mask_bound
    return rng.integers(-bound, bound, size=params.n, endpoint=True)


def challenge(commitment: np.ndarray, message: bytes) -> int:
    """Return H(w, message) as -1 or +1, from one bit of SHA-256."""
    digest = hashlib.sha256(commitment.astype("<i8").tobytes() + message).digest()
    return 1 if digest[0] & 1 else -1


def sign_with_mask(
    public_key: PublicKey,
    secret: np.ndarray,
    message: bytes,
    mask: np.ndarray,
    params: Params = DEFAULT_PARAMS,
) -> Signature:
    c = challenge(public_key.matrix @ mask % params.q, message)
    return Signature(c, mask + c * secret)


def sign_unprotected(
    public_key: PublicKey,
    secret: np.ndarray,
    message: bytes,
    rng: np.random.Generator,
    params: Params = DEFAULT_PARAMS,
) -> Signature:
    return sign_with_mask(public_key, secret, message, sample_mask(rng, params), params)


def sign_protected(
    public_key: PublicKey,
    secret: np.ndarray,
    message: bytes,
    rng: np.random.Generator,
    params: Params = DEFAULT_PARAMS,
) -> tuple[Signature, int]:
    """Return the first signature with max|z_j| <= B - eta, and the number of attempts."""
    attempts = 0
    while True:
        attempts += 1
        signature = sign_unprotected(public_key, secret, message, rng, params)
        if np.abs(signature.z).max() <= params.mask_bound - params.eta:
            return signature, attempts


def verify(
    public_key: PublicKey,
    message: bytes,
    signature: Signature,
    z_bound: int,
    params: Params = DEFAULT_PARAMS,
) -> bool:
    if np.abs(signature.z).max() > z_bound:
        return False
    commitment = (
        public_key.matrix @ signature.z - signature.c * public_key.t
    ) % params.q
    return challenge(commitment, message) == signature.c
