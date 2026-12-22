import numpy as np
import pytest

from pythonproject10.toysign import scheme
from pythonproject10.toysign.scheme import PublicKey, Signature


def make_keys(seed):
    rng = np.random.default_rng(seed)
    public_key, secret = scheme.keygen(rng)
    return rng, public_key, secret


def test_default_parameters_match_the_assignment():
    params = scheme.Params()
    assert (params.n, params.m, params.q, params.mask_bound, params.eta) == (
        8,
        16,
        1009,
        20,
        3,
    )


def test_keygen_returns_the_specified_shapes_and_ranges():
    _, public_key, secret = make_keys(seed=1)
    assert public_key.matrix.shape == (16, 8)
    assert public_key.t.shape == (16,)
    assert secret.shape == (8,)
    assert public_key.matrix.min() >= 0 and public_key.matrix.max() <= 1008


def test_secret_coordinates_cover_exactly_minus_eta_to_eta():
    rng = np.random.default_rng(2)
    seen = {int(x) for _ in range(100) for x in scheme.keygen(rng)[1]}
    assert seen == {-3, -2, -1, 0, 1, 2, 3}


def test_mask_coordinates_cover_exactly_minus_b_to_b():
    rng = np.random.default_rng(3)
    seen = {int(x) for _ in range(500) for x in scheme.sample_mask(rng)}
    assert seen == set(range(-20, 21))


def test_public_key_is_matrix_times_secret_mod_q():
    matrix = np.array([[1, 2], [1000, 5]])
    t = scheme.public_vector(matrix, np.array([3, -1]), q=1009)
    assert t.tolist() == [1, 977]


def test_signature_is_mask_plus_challenge_times_secret():
    _, public_key, secret = make_keys(seed=4)
    mask = np.array([20, -20, 0, 1, 2, 3, 4, 5])
    messages = [f"m{i}".encode() for i in range(50)]
    signatures = [
        scheme.sign_with_mask(public_key, secret, message, mask) for message in messages
    ]
    assert {signature.c for signature in signatures} == {-1, 1}
    assert all(np.array_equal(sig.z - mask, sig.c * secret) for sig in signatures)


def test_challenge_depends_on_the_commitment():
    challenges = {scheme.challenge(np.array([w, 0]), b"same") for w in range(50)}
    assert challenges == {-1, 1}


def test_unprotected_signatures_verify():
    rng, public_key, secret = make_keys(seed=5)
    results = []
    for i in range(300):
        message = f"m{i}".encode()
        signature = scheme.sign_unprotected(public_key, secret, message, rng)
        results.append(scheme.verify(public_key, message, signature, z_bound=23))
    assert all(results)


def test_protected_signatures_verify_under_the_strict_bound():
    rng, public_key, secret = make_keys(seed=6)
    results = []
    for i in range(300):
        message = f"m{i}".encode()
        signature, _ = scheme.sign_protected(public_key, secret, message, rng)
        results.append(scheme.verify(public_key, message, signature, z_bound=17))
    assert all(results)


def test_protected_signing_reaches_but_never_exceeds_b_minus_eta():
    rng, public_key, secret = make_keys(seed=7)
    z = [
        scheme.sign_protected(public_key, secret, f"m{i}".encode(), rng)[0].z
        for i in range(500)
    ]
    assert (np.min(z), np.max(z)) == (-17, 17)


@pytest.mark.parametrize(("z_bound", "expected"), [(19, False), (20, True), (21, True)])
def test_verifier_enforces_the_norm_bound_inclusively(z_bound, expected):
    _, public_key, _ = make_keys(seed=8)
    zero_secret = np.zeros(8, dtype=np.int64)
    public_key = PublicKey(public_key.matrix, np.zeros(16, dtype=np.int64))
    mask = np.array([0, -20, 0, 0, 5, 0, 0, 0])
    signature = scheme.sign_with_mask(public_key, zero_secret, b"m", mask)
    assert scheme.verify(public_key, b"m", signature, z_bound) is expected


def test_verifier_catches_about_half_of_changed_messages():
    """The toy challenge has one bit, so a changed message passes with probability 1/2."""
    rng, public_key, secret = make_keys(seed=9)
    accepted = 0
    for i in range(2000):
        signature = scheme.sign_unprotected(public_key, secret, f"m{i}".encode(), rng)
        accepted += scheme.verify(public_key, f"x{i}".encode(), signature, z_bound=23)
    assert 900 < accepted < 1100


def test_verifier_uses_the_public_key():
    rng, public_key, secret = make_keys(seed=10)
    other_key = PublicKey(public_key.matrix, (public_key.t + 1) % 1009)
    accepted = 0
    for i in range(2000):
        message = f"m{i}".encode()
        signature = scheme.sign_unprotected(public_key, secret, message, rng)
        accepted += scheme.verify(other_key, message, signature, z_bound=23)
    assert 900 < accepted < 1100


def test_verifier_rejects_a_challenge_outside_plus_minus_one():
    _, public_key, _ = make_keys(seed=11)
    signature = Signature(c=0, z=np.zeros(8, dtype=np.int64))
    assert scheme.verify(public_key, b"m", signature, z_bound=23) is False
