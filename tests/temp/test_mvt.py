"""Tests for the nrbutler2025 Haar MVT implementation."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from heapy.auto.signal import pgSignal
from heapy.temp.mvt import MVT, ggMVT, pgMVT, ppMVT
from heapy.temp.temp_util import (
    calculate_haar_mvt,
    derive_uniform_dt,
    plot_haar_scaleogram,
    resolve_time_grid,
)
from heapy.util.plot import DARK_COLORS


def _nrbutler_reference_light_curve():
    """Deterministic regular-grid test vector evaluated with nrbutler/mvt."""

    n = 4096
    dt = 0.001
    rng = np.random.default_rng(1)
    t = (np.arange(n) - n // 2) * dt
    rate = 1000.0 * np.exp(-0.5 * (t / 0.02) ** 2)
    rate += 50.0 * np.exp(-0.5 * ((t - 0.2) / 0.08) ** 2)
    rate += rng.normal(0.0, 5.0, n)
    rate_err = np.full(n, 5.0)

    return rate, rate_err, dt


def test_haar_mvt_reproduces_nrbutler2025_reference_vector():
    """Match the upstream Haar timescale on a deterministic test vector."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()

    mvt, mvt_err_lo, mvt_err_hi, is_upper_limit, diag = calculate_haar_mvt(
        rate,
        rate_err,
        dt,
        tau_bg_max=0.01,
        nrepl=2,
        bin_fac=4,
        afactor=1.0,
        snr=3.0,
        weight=True,
    )

    assert is_upper_limit is False
    assert mvt == pytest.approx(0.0033170521668257113)
    assert mvt_err_lo == pytest.approx(4.0441948892803905e-05)
    assert mvt_err_hi == pytest.approx(4.0441948892803905e-05)
    assert diag['mode'] == 'nrbutler2025'
    assert 'drop_nonfinite' not in diag
    assert diag['tsnr'] == pytest.approx(0.0015)
    assert diag['tbeta'] == pytest.approx(-0.2789412172650714)
    assert diag['slope'] == pytest.approx(0.9219368569391454)


def test_haar_mvt_unfiltered_real_grb_matches_upstream_reference_image():
    """Reproduce the unfiltered Haar result for the bundled reference curve."""

    data_path = Path(__file__).resolve().parent / 'input' / 'grb_lc.txt.gz'
    _time, rate, rate_err = np.loadtxt(data_path, unpack=True, usecols=(0, 2, 3))

    mvt, mvt_err_lo, mvt_err_hi, is_upper_limit, diag = calculate_haar_mvt(
        rate,
        rate_err,
        1.0e-4,
        tau_bg_max=0.01,
        nrepl=2,
        bin_fac=4,
        afactor=1.0,
        snr=3.0,
        weight=True,
    )

    assert is_upper_limit is False
    assert mvt == pytest.approx(2.205705540343821)
    assert mvt_err_lo == pytest.approx(0.21935702713108172)
    assert mvt_err_hi == pytest.approx(0.21935702713108172)
    assert diag['tbeta'] == pytest.approx(0.8705088152093676)
    assert np.isfinite(diag['pspec']).all()
    assert np.isfinite(diag['pspec0']).all()
    assert np.isfinite(diag['dpspec']).all()
    assert 'drop_nonfinite' not in diag


def test_haar_mvt_rejects_removed_drop_nonfinite_parameter():
    """Reject the removed noise-filtering keyword."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()

    with pytest.raises(TypeError, match='drop_nonfinite'):
        calculate_haar_mvt(rate, rate_err, dt, drop_nonfinite=False)


def test_haar_mvt_returns_limit_when_not_enough_significant_scales():
    """Report an upper limit when too few scales are significant."""

    rng = np.random.default_rng(123)
    rate = rng.poisson(20, 64).astype(float)
    rate_err = np.sqrt(np.clip(rate, 1, None))

    mvt, mvt_err_lo, mvt_err_hi, is_upper_limit, diag = calculate_haar_mvt(
        rate,
        rate_err,
        1.0e-4,
        tau_bg_max=0.01,
        nrepl=2,
        bin_fac=4,
        afactor=1.0,
        snr=3.0,
        weight=True,
    )

    assert is_upper_limit is True
    assert mvt == pytest.approx(0.0)
    assert mvt_err_lo == pytest.approx(0.0)
    assert mvt_err_hi == pytest.approx(0.0)
    assert diag['reason'] == 'not-enough-significant-data'
    assert diag['tmin_fit'] == pytest.approx(0.0)


def test_haar_mvt_rejects_nonuniform_dt():
    """Reject uneven sampling for Haar analysis."""

    rate = np.ones(5)
    rate_err = np.ones(5)

    with pytest.raises(ValueError, match='uniform'):
        ggMVT(rate, rate_err, np.array([0.0, 1.0, 2.0, 4.0, 5.0, 6.0])).calculate()


def test_resolve_time_grid_accepts_float32_quantized_uniform_time():
    """Allow quantization in uniformly spaced float32 timestamps."""

    dt = 2e-4
    n = 10000
    time = (-1.0 + dt * np.arange(n)).astype(np.float32).astype(np.float64)

    grid_dt, grid_time, bins = resolve_time_grid(n, dt=dt, time=time)

    assert grid_dt == pytest.approx(dt)
    assert grid_time.size == n
    assert bins.size == n + 1


def test_resolve_time_grid_rejects_skipped_bin():
    """Reject a missing sample in an otherwise uniform time grid."""

    dt = 2e-4
    time = -1.0 + dt * np.arange(100)
    time = np.delete(time, 50)

    with pytest.raises(ValueError, match='uniform'):
        resolve_time_grid(time.size, dt=dt, time=time)


def test_derive_uniform_dt_accepts_float32_quantized_edges():
    """Recover a uniform step from quantized float32 edges."""

    dt = 2e-4
    n = 10000
    bins = (-1.0 + dt * np.arange(n + 1)).astype(np.float32).astype(np.float64)

    assert derive_uniform_dt(bins) == pytest.approx(dt, rel=1e-4)


def test_ggMVT_uses_same_haar_core_as_direct_rate_input():
    """Match the Gaussian wrapper to direct rate-based Haar analysis."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    direct_mvt, _direct_lo, _direct_hi, _direct_ul, direct_diag = calculate_haar_mvt(
        rate, rate_err, dt
    )

    mvt = ggMVT(rate * dt, rate_err * dt, bins)
    via_class = mvt.calculate()

    assert via_class['mvt'] == pytest.approx(direct_mvt)
    assert via_class['diag']['tmin'] == pytest.approx(direct_diag['tmin'])


def test_ggMVT_calculate_uses_twin_only_for_analysis():
    """Limit the Haar calculation to the requested interval."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    mvt = ggMVT(rate * dt, rate_err * dt, bins)
    twin = [mvt.time[1000], mvt.time[2023]]
    expected = (mvt.time >= twin[0]) & (mvt.time <= twin[1])
    direct_mvt, _direct_lo, _direct_hi, _direct_ul, direct_diag = calculate_haar_mvt(
        mvt.rate[expected], mvt.rate_err[expected], dt
    )
    via_class = mvt.calculate(twin=twin)

    assert mvt.rate.size == rate.size
    assert via_class['mvt'] == pytest.approx(direct_mvt)
    assert via_class['diag']['tmin'] == pytest.approx(direct_diag['tmin'])
    assert via_class['analysis_window']['twin'] == pytest.approx(twin)
    assert via_class['analysis_window']['nbin'] == int(expected.sum())
    assert hasattr(mvt, 'analysis_index') is False


def test_mvt_accepts_bins_and_legacy_dt_time_grid_forms():
    """Accept explicit edges and the legacy time-step representation."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt

    from_bins = MVT(rate, rate_err, bins=bins)
    from_legacy_dt = MVT(rate, rate_err, dt)

    assert from_bins.dt == pytest.approx(dt)
    assert from_bins.bins == pytest.approx(bins)
    assert from_legacy_dt.dt == pytest.approx(dt)
    assert from_legacy_dt.time[0] == pytest.approx(0.5 * dt)


def test_ggMVT_requires_bin_edges_not_legacy_dt():
    """Require explicit bin edges for the Gaussian wrapper."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()

    with pytest.raises(TypeError, match=r'size\(bins\)'):
        ggMVT(rate * dt, rate_err * dt, dt)


def test_pgMVT_from_pgsignal_bypasses_lazy_event_constructor():
    """Reuse a fitted signal without invoking the lazy event constructor."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    signal = pgSignal.__new__(pgSignal)
    signal.net = rate
    signal.net_err = rate_err
    signal.bins = bins

    mvt = pgMVT.from_pgsignal(signal)

    assert isinstance(mvt, pgMVT)
    assert mvt.rate == pytest.approx(rate)
    assert mvt.rate_err == pytest.approx(rate_err)
    assert mvt.dt == pytest.approx(dt)


def test_calculate_summary_reports_upstream_diagnostic_times(capsys):
    """Report T_snr and T_beta without printing the sampling interval."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    mvt = ggMVT(rate * dt, rate_err * dt, bins)

    mvt.calculate()

    out = capsys.readouterr().out
    assert 'T_snr=' in out
    assert 'T_beta=' in out
    assert 'dt=' not in out


def test_pgMVT_is_lazy_and_ppMVT_is_eager(fred_events):
    """Defer background fitting only for the Gaussian-background event path."""

    src, bkg, t1, t2, dt, _ = fred_events
    bins = np.arange(t1, t2 + dt, dt)

    pg = pgMVT(np.concatenate([src, bkg]), bins, ignore=[-2.0, 5.0])
    pp = ppMVT(src, bkg, bins, backscale=1.0)

    assert pg.mvt_res is None
    assert pp.mvt_res is None
    # pgMVT defers to find_background()/calculate(); ppMVT needs no fit.
    assert hasattr(pg, 'rate') is False
    assert hasattr(pp, 'rate') is True


def test_ggMVT_save_writes_json_and_pdf(tmp_path):
    """Save the Gaussian Haar result and its diagnostic figure."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    mvt = ggMVT(rate * dt, rate_err * dt, bins)
    mvt.calculate()

    mvt.save(str(tmp_path))

    json_path = tmp_path / 'mvt_res.json'
    assert json_path.exists()
    assert (tmp_path / 'mvt.pdf').exists()
    data = json.loads(json_path.read_text())
    assert data['method'] == 'haar'
    assert data['diag']['mode'] == 'nrbutler2025'


def test_scaleogram_defaults_to_upstream_max_dt():
    """Use the upstream maximum scale for the default scaleogram."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    mvt, lo, hi, upper, diag = calculate_haar_mvt(rate, rate_err, dt)
    result = {
        'method': 'haar',
        'mvt': mvt,
        'mvt_err_lo': lo,
        'mvt_err_hi': hi,
        'is_upper_limit': upper,
        'diag': diag,
    }

    fig, ax = plt.subplots()
    try:
        plot_haar_scaleogram(ax, dt, result)
        fit_lines = [
            line
            for line in ax.lines
            if line.get_color() == DARK_COLORS[1] and line.get_linestyle() == '-'
        ]

        assert any(line.get_xdata()[-1] == pytest.approx(200.0) for line in fit_lines)
        legend = ax.get_legend()
        assert ax.get_title() == ''
        assert legend is not None
        assert legend.get_frame_on() is False
        # matplotlib location code 2 corresponds to upper left
        assert legend._loc == 2
        legend_text = ' '.join(text.get_text() for text in legend.get_texts())
        assert r'\Delta t_{\rm min}=' in legend_text
        assert '0.0000' not in legend_text
        break_points = [
            line
            for line in ax.lines
            if line.get_markeredgecolor() == DARK_COLORS[6] and line.get_marker() == 'o'
        ]
        assert len(break_points) == 1
        assert break_points[0].get_xdata()[0] == pytest.approx(diag['tmin_fit'])
        assert break_points[0].get_markerfacecolor() == 'none'
        assert break_points[0].get_markeredgecolor() == DARK_COLORS[6]
    finally:
        plt.close(fig)


def test_upper_limit_scaleogram_does_not_draw_measurement_marker():
    """Omit the measurement marker when the result is an upper limit."""

    rate = np.full(64, 20.0)
    rate_err = np.sqrt(rate)
    dt = 1.0e-4
    mvt, lo, hi, upper, diag = calculate_haar_mvt(rate, rate_err, dt)
    result = {
        'method': 'haar',
        'mvt': mvt,
        'mvt_err_lo': lo,
        'mvt_err_hi': hi,
        'is_upper_limit': upper,
        'diag': diag,
    }

    fig, ax = plt.subplots()
    try:
        plot_haar_scaleogram(ax, dt, result)
        assert upper is True
        assert ax.get_title() == ''
        assert ax.get_legend() is not None
        break_points = [
            line
            for line in ax.lines
            if line.get_markeredgecolor() == DARK_COLORS[6] and line.get_marker() == 'o'
        ]
        assert break_points == []
    finally:
        plt.close(fig)


def test_save_before_calculate_raises(tmp_path):
    """Reject attempts to save an uncomputed result."""

    rate, rate_err, dt = _nrbutler_reference_light_curve()
    bins = np.arange(rate.size + 1, dtype=float) * dt
    mvt = ggMVT(rate * dt, rate_err * dt, bins)

    with pytest.raises(RuntimeError, match='calculate'):
        mvt.save(str(tmp_path))


def test_mvt_early_return_no_positive_noise_power_does_not_crash(tmp_path):
    """Save zero-error results even when no noise power is positive."""

    rate = np.ones(16)
    rate_err = np.zeros(16)
    mvt = MVT(rate, rate_err, dt=0.01)

    res = mvt.calculate()
    assert res['is_upper_limit'] is True
    assert res['diag']['reason'] == 'no-positive-noise-power'

    mvt.save(str(tmp_path))
    assert (tmp_path / 'mvt.pdf').exists()


def test_derive_uniform_dt_rejects_non_increasing_bins():
    """Verify decreasing or zero-width bin edges raise ValueError."""

    with pytest.raises(ValueError, match=r'strictly increasing|positive'):
        derive_uniform_dt(np.array([3.0, 2.0, 1.0, 0.0]))

    with pytest.raises(ValueError, match=r'strictly increasing|positive'):
        derive_uniform_dt(np.array([1.0, 1.0, 1.0]))
