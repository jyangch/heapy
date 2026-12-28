"""Regression tests for Poisson and Gaussian significance utilities."""

import warnings

import numpy as np
import pytest

import heapy.util.significance as significance_module
from heapy.util.significance import pgsig, pgsig_inv, ppsig, ppsig_inv


def test_significance_module_exports_only_public_functions():
    """Verify significance exports only pgsig, pgsig_inv, ppsig, and ppsig_inv."""

    assert significance_module.__all__ == ['pgsig', 'pgsig_inv', 'ppsig', 'ppsig_inv']
    assert not hasattr(significance_module, 'xlogyv')
    assert not hasattr(significance_module, 'size_one_or_n')


def test_ppsig_lima_exact_equality_never_returns_nan():
    """Verify Li & Ma significance stays finite zero when n equals alpha * b."""

    alpha = 0.1
    b = np.logspace(0, 8, 10000)
    sig = ppsig(alpha * b, b, alpha)

    assert np.all(np.isfinite(sig))
    assert np.allclose(sig, 0.0, atol=1e-6)


def test_ppsig_gaussian_systematic_handles_zero_counts_accurately():
    """Verify Vianello (2018) Eq. 9 avoids false 44.7-sigma and boundary-wall bias."""

    assert float(ppsig(0, 0, 1.0, sigma=0.1)) == pytest.approx(0.0, abs=1e-12)
    assert float(ppsig(0, 1000, 1.0, sigma=0.9)) == pytest.approx(-1.0 / 0.9, rel=1e-4)
    assert float(ppsig(0, 100, 1.0, sigma=0.5)) == pytest.approx(-1.0 / 0.5, rel=1e-4)
    assert float(ppsig(0, 50, 1.0, sigma=0.3)) == pytest.approx(-1.0 / 0.3, rel=1e-4)

    # Positive excess should stay finite and smaller than no-systematic Li & Ma
    sig_no_sys = float(ppsig(50, 20, 1.0))
    sig_with_sys = float(ppsig(50, 20, 1.0, sigma=0.2))
    assert 0.0 < sig_with_sys < sig_no_sys


def test_pgsig_avoids_cancellation_negative_zero_and_broadcasts():
    """Verify pgsig is stable at large sigma, near n==b, at (0, 0), and broadcasts."""

    val_large_sigma = float(pgsig(10, 5, 1e9))
    assert np.isfinite(val_large_sigma)
    assert val_large_sigma == pytest.approx(5e-9, rel=1e-2)

    val_near_eq = float(pgsig(5.0, 4.999999999995, 0.1))
    assert np.isfinite(val_near_eq)
    assert val_near_eq >= 0.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        val_zero = float(pgsig(0, 0, 1.0))
    assert val_zero == pytest.approx(0.0)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    broadcast = pgsig([10, 10], [5, 6], [1, 1])
    assert broadcast.shape == (2,)
    assert broadcast[0] > broadcast[1] > 0.0


def test_significance_rejects_invalid_inputs():
    """Verify invalid significance inputs fail loudly with ValueError."""

    with pytest.raises(ValueError, match='sigma'):
        pgsig(10, 5, 0.0)

    with pytest.raises(ValueError, match='n'):
        pgsig(-1, 5, 1.0)

    with pytest.raises(ValueError, match='both'):
        ppsig(100, 10, 1.0, sigma=0.2, k=0.2)

    with pytest.raises(ValueError, match='k'):
        ppsig(100, 10, 1.0, k=-0.1)

    with pytest.raises(ValueError, match='sigma'):
        ppsig(100, 10, 1.0, sigma=-0.1)


def test_ppsig_sigma_exact_cubic_monotonic_boundary_large_counts_and_nan():
    """Verify ppsig(sigma>0) avoids bimodal trap, k->-1+ cliff, large-n cancellation, and NaN loss."""

    # Bimodal case: must match exact global minimum (-1.979138) and stay monotonic vs n=0 (-2.0)
    z1 = float(ppsig(1, 1, 100.0, sigma=0.5))
    z0 = float(ppsig(0, 1, 100.0, sigma=0.5))
    assert z1 == pytest.approx(-1.9791380398, rel=1e-6)
    assert z0 == pytest.approx(-2.0, rel=1e-9)
    assert z1 > z0

    # Small n at huge b must smoothly approach -1 / sigma without sqrt(eps) boundary cliff
    assert float(ppsig(1, 1e9, 1.0, sigma=0.9)) == pytest.approx(-1.0 / 0.9, rel=1e-6)
    assert float(ppsig(0.1, 1e9, 1.0, sigma=0.9)) == pytest.approx(-1.0 / 0.9, rel=1e-6)

    # Large equal counts must give exact 0.0 (no O(n log n) cancellation)
    assert float(ppsig(1e8, 1e8, 1.0, sigma=0.1)) == pytest.approx(0.0, abs=1e-12)

    # Non-finite inputs must raise ValueError loudly
    with pytest.raises(ValueError, match='inputs must be finite'):
        ppsig(np.nan, 5.0, 1.0)
    with pytest.raises(ValueError, match='inputs must be finite'):
        ppsig(5.0, 5.0, 1.0, sigma=np.nan)
    with pytest.raises(ValueError, match='inputs must be finite'):
        pgsig(np.nan, 5.0, 1.0)

    # Bounded fractional systematic k > 0 must return 0.0 inside [alpha*(1-k)*b, alpha*(1+k)*b]
    assert float(ppsig(105, 100, 1.0, k=0.5)) == 0.0
    assert float(ppsig(80, 100, 1.0, k=0.5)) == 0.0
    assert float(ppsig(200, 100, 1.0, k=0.5)) > 0.0
    assert float(ppsig(20, 100, 1.0, k=0.5)) < 0.0


def test_pgsig_inv_and_ppsig_inv_round_trip():
    """Verify pgsig_inv and ppsig_inv invert forward significances accurately."""

    sig_pg = float(pgsig(25.0, 10.0, 2.0))
    assert pgsig_inv(sig_pg, 10.0, 2.0) == pytest.approx(25.0, rel=1e-9)
    assert pgsig_inv(pgsig(25.2, 10.0, 2.0), 10.0, 2.0, integer=True) == 26

    for counts, kwargs in [
        (30.0, {}),
        (5.0, {}),
        (30.0, {'k': 0.2}),
        (5.0, {'k': 0.2}),
        (30.0, {'sigma': 0.1}),
        (5.0, {'sigma': 0.1}),
    ]:
        sig_pp = float(ppsig(counts, 20.0, 0.5, **kwargs))
        assert ppsig_inv(sig_pp, 20.0, 0.5, **kwargs) == pytest.approx(counts, abs=1e-6)

    with pytest.raises(ValueError, match='both'):
        ppsig_inv(2.0, 20.0, 0.5, sigma=0.1, k=0.2)


def test_significance_extreme_mu_ratio_and_large_n_no_overflow_or_warning():
    """Verify extreme mu << obs ratios and huge n avoid log1p collapse, warnings, and overflow."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')

        expected_kl = 10.0 * (np.log(10.0) - np.log(1e-15)) + (1e-15 - 10.0)
        assert significance_module._poisson_kl_scalar(10.0, 1e-15) == pytest.approx(
            expected_kl, rel=1e-14
        )
        assert float(pgsig(10.0, -10.0, 1e-9)) == pytest.approx(1e10, rel=1e-9)
        assert float(pgsig(10.0, 0.0, 1e-17)) == pytest.approx(28.211784, rel=1e-5)
        assert float(pgsig(100.0, 1e-15, 1e-16)) == pytest.approx(87.010020, rel=1e-5)
        assert float(ppsig(10.0, 10.0, 1e-18, sigma=0.1)) == pytest.approx(28.289413, rel=1e-4)
        assert float(ppsig(10.0, 10.0, 1e18, sigma=0.1)) == pytest.approx(-10.0, rel=1e-6)

        big_sig = float(ppsig(1e160, 20.0, 0.5, sigma=0.5))
        assert np.isfinite(big_sig)
        assert big_sig > 0.0
