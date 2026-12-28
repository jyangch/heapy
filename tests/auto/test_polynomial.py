"""Regression tests for Polynomial and CompositePolynomial."""

import warnings

import numpy as np
import pytest

from heapy.auto.polynomial import CompositePolynomial, Polynomial


def test_two_pass_resets_weights_across_degrees():
    """Verify BIC search does not leak pass-1 weights from lower to higher degrees."""

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 100.0, 200)
    true_rate = 10.0 + 0.08 * x + 0.002 * x**2
    y = rng.poisson(true_rate * 0.5) / 0.5

    poly_auto = Polynomial.set_method('2pass')
    poly_auto.fit(x, y, deg=None, dx=0.5)

    poly_fixed = Polynomial.set_method('2pass')
    poly_fixed.fit(x, y, deg=poly_auto.best_deg, dx=0.5)

    assert np.allclose(poly_auto.val(x)[0], poly_fixed.val(x)[0], rtol=1e-12, atol=1e-12)
    assert np.isclose(poly_auto.best_bic, poly_fixed.best_bic, rtol=1e-12, atol=1e-12)


def test_all_zero_input_populates_ls_res_and_evaluates_zero():
    """Verify all-zero rates produce a valid deg-0 zero fit instead of ls_res=None."""

    x = np.linspace(0.0, 10.0, 20)
    y = np.zeros_like(x)

    poly = Polynomial.set_method('2pass')
    poly.fit(x, y, deg=None, dx=0.5)

    assert poly.ls_res is not None
    assert poly.best_deg == 0
    mo, err = poly.val(x)
    assert np.allclose(mo, 0.0)
    assert np.allclose(err, 0.0)
    val_int, err_int = poly.block_integral(2.0, 8.0)
    assert val_int == pytest.approx(0.0)
    assert err_int == pytest.approx(0.0)


def test_large_met_coordinates_stay_conditioned_for_val_and_integrals():
    """Verify MET-scale abscissae (~7e8 s) avoid Vandermonde rank loss and cancellation."""

    t0 = 7.0e8
    dt_grid = np.linspace(0.0, 100.0, 200)
    x = t0 + dt_grid
    # Exact quadratic: 50 + 0.4 * (t - t0) + 0.005 * (t - t0)^2
    y = 50.0 + 0.4 * dt_grid + 0.005 * dt_grid**2

    poly = Polynomial.set_method('2pass')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        poly.fit(x, y, deg=2, dx=0.5)

    assert not any('poorly conditioned' in str(w.message) for w in caught)

    mo, _ = poly.val(x)
    assert np.allclose(mo, y, rtol=1e-9, atol=1e-9)

    # Exact integral over [t0 + 10, t0 + 11]:
    # 50*1 + 0.2*(11^2 - 10^2) + (0.005/3)*(11^3 - 10^3) = 50 + 4.2 + 0.5516666667
    expected = 50.0 + 0.2 * (11.0**2 - 10.0**2) + (0.005 / 3.0) * (11.0**3 - 10.0**3)
    block_val, _ = poly.block_integral(t0 + 10.0, t0 + 11.0)
    assert block_val == pytest.approx(expected, rel=1e-9)

    antider, _ = poly.integral([t0 + 10.0, t0 + 11.0])
    assert float(antider[1] - antider[0]) == pytest.approx(expected, rel=1e-9)

    # Fine-grid antiderivative must remain strictly increasing
    fine_x = t0 + np.linspace(0.0, 100.0, 5000)
    tau, _ = poly.integral(fine_x)
    assert np.all(np.diff(tau) > 0)


def test_ls_polyfit_handles_2d_y_rank_deficient_cov_and_effective_n_bic():
    """Verify 2D y weights, singular covariance via SVD/pinv, and n_eff BIC."""

    x = np.linspace(0.0, 10.0, 20)
    y_2d = np.column_stack([2.0 * x + 1.0, 3.0 * x - 4.0])
    res_2d = Polynomial.ls_polyfit(x, y_2d, deg=1, w=None, cov=True)
    assert res_2d['coeff'].shape == (2, 2)
    assert np.allclose(res_2d['coeff'][:, 0], [2.0, 1.0], atol=1e-10)
    assert np.allclose(res_2d['coeff'][:, 1], [3.0, -4.0], atol=1e-10)

    # Rank-deficient problem (only 2 distinct x values for deg=3) must not crash with LinAlgError
    x_sing = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    y_sing = np.array([1.0, 1.0, 2.0, 2.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        res_sing = Polynomial.ls_polyfit(x_sing, y_sing, deg=3, cov=True)
    assert np.all(np.isfinite(res_sing['covar']))
    assert np.all(np.diag(res_sing['covar']) >= 0.0)

    # BIC must use n_eff = sum(w != 0), not len(x)
    w = np.ones_like(x)
    w[:10] = 0.0
    res_masked = Polynomial.ls_polyfit(x, 2.0 * x + 1.0, deg=1, w=w, cov=False)
    res_trimmed = Polynomial.ls_polyfit(x[10:], 2.0 * x[10:] + 1.0, deg=1, cov=False)
    assert res_masked['bic'] == pytest.approx(res_trimmed['bic'], rel=1e-12)


def test_ls_polyfit_high_met_centered_eval_nan_zero_weight_and_composite_empty():
    """Verify centered ls_polyval at MET=7e8 deg=4, zero-weight NaN isolation, and empty Composite."""

    t0 = 7.0e8
    dt = np.linspace(0.0, 100.0, 201)
    x = t0 + dt
    y = 50.0 + 0.4 * dt - 0.002 * dt**2 + 1e-5 * dt**3 - 5e-8 * dt**4
    res = Polynomial.ls_polyfit(x, y, deg=4, cov=True)
    mo, err = Polynomial.ls_polyval(
        x, res['u_coeff'], res['u_covar'], x_shift=res['x_shift'], x_scale=res['x_scale']
    )
    assert np.allclose(mo, y, rtol=1e-10, atol=1e-10)
    assert np.all(np.isfinite(err)) and np.max(err) < 1e-8
    eigvals = np.linalg.eigvalsh(res['u_covar'])
    assert np.min(eigvals) >= -1e-15

    # Zero-weight NaN entry must not contaminate the polynomial fit
    x_nan = np.array([0.0, 1.0, 2.0, 3.0])
    y_nan = np.array([10.0, 12.0, np.nan, 16.0])
    w_nan = np.array([1.0, 1.0, 0.0, 1.0])
    res_nan = Polynomial.ls_polyfit(x_nan, y_nan, deg=1, w=w_nan, cov=True)
    assert np.allclose(res_nan['coeff'], [2.0, 10.0], atol=1e-12)
    assert np.all(np.isfinite(res_nan['covar']))

    with pytest.raises(ValueError, match='empty'):
        CompositePolynomial([])


def test_polynomial_auto_degree_excludes_rank_deficient_and_non_positive_dof():
    """Verify automatic BIC selection rejects rank-deficient or non-positive-dof candidates."""

    poly1 = Polynomial()
    poly1.fit(np.arange(5, dtype=float), [0.0, 2.0, 0.0, 1.0, 0.0])
    assert poly1.best_deg == 0
    assert poly1.ls_res['rank'] == 1
    assert poly1.ls_res['dof'] == 4
    assert float(poly1.val(np.array([0.0]))[0][0]) == pytest.approx(0.6, rel=1e-10)

    poly2 = Polynomial()
    poly2.fit(np.arange(5, dtype=float), [0.0, 10.0, 0.0, 0.0, 0.0])
    assert poly2.best_deg == 0
    assert poly2.ls_res['dof'] > 0
    assert float(poly2.val(np.array([0.0]))[0][0]) == pytest.approx(2.0, rel=1e-10)
