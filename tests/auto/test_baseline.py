"""Regression tests for Baseline estimators."""

import numpy as np
import pytest

from heapy.auto.baseline import Baseline


def test_set_method_accepts_all_six_algorithms():
    """Verify Baseline.set_method accepts every algorithm implemented in fit()."""

    for method in ('drpls', 'snip', 'isnip', 'fabc', 'goldindec', 'mixture'):
        bl = Baseline.set_method(method)
        assert bl.method == method

    with pytest.raises(ValueError, match='invalid method'):
        Baseline.set_method('unknown_method')


def test_drpls_large_n_stays_positive_and_monotonic_integral():
    """Verify large-N drpls avoids lam float64 overflow (080730B regression)."""

    rng = np.random.default_rng(42)
    n_pts = 100_000
    x = np.linspace(0.0, 1000.0, n_pts)
    bkg = 50.0 + 0.02 * x
    burst = 500.0 * np.exp(-0.5 * ((x - 400.0) / 5.0) ** 2)
    y = bkg + burst + rng.normal(0.0, 5.0, size=n_pts)

    bl = Baseline.set_method('drpls')
    bl.fit(x, y)

    assert np.all(np.isfinite(bl.mo))
    assert np.all(bl.mo > 0.0)
    assert np.median(np.abs(bl.mo - bkg)) < 5.0

    tau = bl.integral(x)
    assert np.all(np.diff(tau) > 0.0)


def test_get_smooth_does_not_mutate_caller_weights():
    """Verify get_smooth leaves the caller-owned weight array intact."""

    rng = np.random.default_rng(42)
    y = np.full(100, 10.0) + rng.normal(0.0, 0.5, size=100)
    y[45:55] += 100.0
    w = np.ones(100, dtype=float)
    w_orig = w.copy()

    bl = Baseline.set_method('snip')
    bl.get_smooth(y, w=w)

    assert np.array_equal(w, w_orig)


def test_snip_handles_large_dt_and_caches_spline():
    """Verify SNIP clamps inte <= len(z) for coarse dt and caches PchipInterpolator."""

    rng = np.random.default_rng(42)
    x = np.arange(0.0, 200.0, 10.0)
    y = 20.0 + rng.normal(0.0, 1.0, size=x.size)

    bl = Baseline.set_method('snip')
    bl.fit(x, y)

    assert np.all(np.isfinite(bl.mo))
    assert np.allclose(bl.val(x), bl.mo)
    assert bl._spline is not None
    assert bl._antider is not None


def test_baseline_small_n_and_zero_weight_ignore_mask():
    """Verify N=2..9 never crashes across all 6 methods and w==0 bad regions stay isolated."""

    for method in Baseline._ALLOWED_METHODS:
        for n in (2, 3, 4, 5, 8):
            x = np.linspace(0.0, 10.0, n)
            y = 10.0 + 0.5 * x + np.sin(x)
            bl = Baseline.set_method(method)
            bl.fit(x, y)
            assert bl.mo.shape == (n,)
            assert np.all(np.isfinite(bl.mo))

    # Leading occultation region (y=1, w=0) and interior burst (w=0) must not drag baseline negative
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 500.0, 3000)
    true_bg = 80.0 + 0.015 * x
    y = rng.poisson(true_bg * (x[1] - x[0])) / (x[1] - x[0])
    y[x <= 100.0] = 1.0
    y[(x >= 220.0) & (x <= 260.0)] += 300.0
    w = np.ones_like(x)
    w[x <= 100.0] = 0.0
    w[(x >= 220.0) & (x <= 260.0)] = 0.0

    for method in ('drpls', 'fabc', 'mixture'):
        bl = Baseline.set_method(method)
        bl.fit(x, y, w=w)
        assert np.all(np.isfinite(bl.mo))
        assert np.all(bl.mo > 50.0)
        assert np.median(np.abs(bl.mo[w > 0] - true_bg[w > 0])) < 5.0
        assert np.all(np.diff(bl.integral(x)) > 0.0)


def test_baseline_methods_use_unified_xy_and_lam_signature():
    """Verify Baseline smoothing and SNIP methods share (x, y) order and lam keyword."""

    x = np.linspace(0.0, 20.0, 41)
    y = 10.0 + 0.2 * x
    bl = Baseline.set_method('snip')

    _, smooth = bl.whittaker_smooth(y, lam=100.0, d=2, w=np.ones_like(y))
    assert smooth.shape == y.shape and np.all(np.isfinite(smooth))

    als = bl.get_smooth(y, lam=1e4)
    assert als.shape == y.shape and np.all(np.isfinite(als))

    snip_bg = bl.snip(x, y, lam=100.0)
    isnip_bg = bl.isnip(x, y, lam=100.0)
    assert snip_bg.shape == y.shape and np.all(np.isfinite(snip_bg))
    assert isnip_bg.shape == y.shape and np.all(np.isfinite(isnip_bg))
