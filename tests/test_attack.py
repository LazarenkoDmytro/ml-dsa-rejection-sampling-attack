import numpy as np
import pytest

from pythonproject10.toysign import attack, scheme
from pythonproject10.toysign.scheme import Signature


def sign_many(seed, count, protected):
    rng = np.random.default_rng(seed)
    public_key, secret = scheme.keygen(rng)
    signatures = []
    attempts = 0
    for i in range(count):
        message = f"message {i}".encode()
        if protected:
            signature, tries = scheme.sign_protected(public_key, secret, message, rng)
        else:
            signature, tries = (
                scheme.sign_unprotected(public_key, secret, message, rng),
                1,
            )
        signatures.append(signature)
        attempts += tries
    return secret, signatures, attempts


def test_aligned_samples_multiply_each_z_by_its_challenge():
    signatures = [
        Signature(1, np.array([5, -2])),
        Signature(-1, np.array([5, -2])),
    ]
    assert attack.aligned_samples(signatures).tolist() == [[5, -2], [-5, 2]]


def test_mean_estimator_rounds_the_sample_mean():
    samples = np.array([[1, -4], [2, -3], [2, -3]])
    assert attack.estimate_by_mean(samples).tolist() == [2, -3]


def test_midrange_estimator_uses_only_the_extremes():
    samples = np.array([[-17, 10], [23, 10], [23, 10], [23, -14]])
    assert attack.estimate_by_midrange(samples).tolist() == [3, -2]


@pytest.mark.parametrize("seed", range(20))
def test_midrange_recovers_the_whole_secret_from_1500_signatures(seed):
    secret, signatures, _ = sign_many(seed, 1500, protected=False)
    samples = attack.aligned_samples(signatures)
    assert attack.estimate_by_midrange(samples).tolist() == secret.tolist()


@pytest.mark.parametrize("seed", range(5))
def test_mean_recovers_the_whole_secret_from_12000_signatures(seed):
    secret, signatures, _ = sign_many(seed, 12000, protected=False)
    samples = attack.aligned_samples(signatures)
    assert attack.estimate_by_mean(samples).tolist() == secret.tolist()


@pytest.mark.parametrize("seed", [101, 102, 103])
def test_rejection_sampling_drives_both_estimators_to_zero(seed):
    secret, signatures, _ = sign_many(seed, 5000, protected=True)
    samples = attack.aligned_samples(signatures)
    assert np.count_nonzero(secret) >= 4
    assert attack.estimate_by_mean(samples).tolist() == [0] * 8
    assert attack.estimate_by_midrange(samples).tolist() == [0] * 8


def test_acceptance_rate_matches_28_2_percent():
    _, signatures, attempts = sign_many(104, 5000, protected=True)
    assert len(signatures) / attempts == pytest.approx(0.282, abs=0.015)


@pytest.mark.parametrize("seed", range(100))
def test_two_signatures_with_a_reused_mask_reveal_the_secret(seed):
    rng = np.random.default_rng(seed)
    public_key, secret = scheme.keygen(rng)
    mask = scheme.sample_mask(rng)
    signatures = [
        scheme.sign_with_mask(public_key, secret, f"m{i}".encode(), mask)
        for i in range(64)
    ]
    plus = next(signature for signature in signatures if signature.c == 1)
    minus = next(signature for signature in signatures if signature.c == -1)
    assert attack.recover_from_reused_mask(plus, minus).tolist() == secret.tolist()
    assert attack.recover_from_reused_mask(minus, plus).tolist() == secret.tolist()


def test_reused_mask_with_equal_challenges_is_refused():
    signature = Signature(1, np.array([4, 5]))
    with pytest.raises(ValueError, match="different challenges"):
        attack.recover_from_reused_mask(signature, signature)
