import pytest

from pythonproject10.toysign import theory


def test_acceptance_probability_is_35_over_41_to_the_8th():
    assert theory.acceptance_probability() == pytest.approx(0.28202, abs=1e-5)


@pytest.mark.parametrize(
    ("signatures", "expected"), [(140, 0.3829), (560, 0.6827), (2240, 0.9545)]
)
def test_mean_success_follows_the_normal_table(signatures, expected):
    """Var(c*y) = 140, so these K put the 1/2 rounding limit at 0.5, 1 and 2 sigma."""
    assert theory.mean_success_probability(signatures) == pytest.approx(
        expected, abs=1e-4
    )


def test_midrange_success_for_one_signature_is_one_value_of_41():
    """With K = 1 the estimate equals s + c*y, which is s only when y = 0."""
    assert theory.midrange_success_probability(1) == pytest.approx(1 / 41)


def test_midrange_success_for_two_signatures():
    """Of 41^2 mask pairs, the sum is 0 for 41 and -1 for 40; both round to s."""
    assert theory.midrange_success_probability(2) == pytest.approx(81 / 1681)
