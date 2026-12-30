"""Tests for the CCF lag temporal analysis path."""

import matplotlib
import numpy as np
import pytest

from heapy.auto.signal import ggSignal
from heapy.temp.lag import Lag
from heapy.temp.temp_util import resolve_time_grid

matplotlib.use('Agg')


def _shifted_gauss_lag(M=1, nbin=64, dt=0.01, true_lag=0.02):

    bins = np.arange(nbin + 1, dtype=float) * dt
    time = 0.5 * (bins[:-1] + bins[1:])
    xcts = 100.0 * np.exp(-0.5 * ((time - 0.30) / 0.04) ** 2)
    ycts = 95.0 * np.exp(-0.5 * ((time - (0.30 + true_lag)) / 0.04) ** 2)
    err = np.full(nbin, 0.5)

    return Lag(xcts, ycts, bins=bins, xcts_err=err, ycts_err=err, xtype='gg', ytype='gg', M=M)


def test_lag_calculate_keeps_analysis_light_curves_local():
    """Restrict the lag fit without retaining temporary analysis arrays."""

    nbin = 32
    dt = 0.01
    bins = np.arange(nbin + 1, dtype=float) * dt
    time = 0.5 * (bins[:-1] + bins[1:])
    xcts = 30.0 * np.exp(-0.5 * ((time - 0.16) / 0.03) ** 2)
    ycts = 28.0 * np.exp(-0.5 * ((time - 0.18) / 0.03) ** 2)
    xcts_err = np.full(nbin, 0.5)
    ycts_err = np.full(nbin, 0.5)
    twin = [time[8], time[23]]

    lag = Lag(
        xcts,
        ycts,
        bins=bins,
        xcts_err=xcts_err,
        ycts_err=ycts_err,
        xtype='gg',
        ytype='gg',
        M=2,
    )

    lag.calculate(twin=twin, method='argmax')

    assert hasattr(lag, 'analysis_xncts') is False
    assert hasattr(lag, 'analysis_yncts') is False
    assert hasattr(lag, 'analysis_index') is False
    assert lag.mc_xncts.shape == (1001, nbin)
    assert lag.mc_yncts.shape == (1001, nbin)
    assert lag.lag[0] == pytest.approx(0.02, abs=0.005)


@pytest.mark.parametrize(
    'method',
    ['gaussian', 'asymmetric_gaussian', 'double_gaussian', 'lorentzian', 'pseudo_voigt'],
)
def test_lag_parametric_models_recover_true_lag(method):
    """Verify all 5 parametric CCF models use auto p0/bounds and recover +0.02 s lag."""

    lag = _shifted_gauss_lag(true_lag=0.02)
    lag.calculate(method=method, width=15)
    assert lag.lag[0] == pytest.approx(0.02, abs=0.005)
    assert lag.lag[1] >= 0.0 and lag.lag[2] >= 0.0


def test_lag_gp_is_reproducible_and_recovers_true_lag():
    """Verify GP lag estimation is deterministic and recovers +0.02 s lag."""

    lag1 = _shifted_gauss_lag(true_lag=0.02)
    lag1.calculate(method='gp', width=15)

    lag2 = _shifted_gauss_lag(true_lag=0.02)
    lag2.calculate(method='gp', width=15)

    assert lag1.lag[0] == pytest.approx(0.02, abs=0.005)
    assert np.allclose(lag1.lag, lag2.lag, rtol=1e-12, atol=1e-12)


def test_lag_validation_nan_method_m_and_save_guard(tmp_path):
    """Verify NaN rejection, pre-MC method/M validation, and save guards."""

    bins = np.arange(11, dtype=float) * 0.1
    x = np.ones(10)
    x[3] = np.nan
    with pytest.raises(ValueError, match='finite'):
        Lag(
            x,
            np.ones(10),
            bins=bins,
            xcts_err=np.ones(10),
            ycts_err=np.ones(10),
            xtype='gg',
            ytype='gg',
        )

    lag = _shifted_gauss_lag(M=10, nbin=32)
    with pytest.raises(RuntimeError, match='calculate'):
        lag.save(str(tmp_path / 'premature'))

    with pytest.raises(ValueError, match='unknown method'):
        lag.calculate(method='no_such_method')

    # Window shorter than M must fail loudly
    with pytest.raises(ValueError, match='M'):
        lag.calculate(twin=[0.0, 0.05], method='argmax')

    # Constant MC lags (zero noise) must save cleanly without histogram crash
    lag_zero = _shifted_gauss_lag(M=1, nbin=32)
    lag_zero.xcts_err = np.zeros(32)
    lag_zero.ycts_err = np.zeros(32)
    lag_zero.calculate(method='argmax', width=8)
    lag_zero.save(str(tmp_path / 'zero_err'))
    assert (tmp_path / 'zero_err' / 'lag_pdf.pdf').exists()


@pytest.mark.parametrize(
    'method',
    [
        'gaussian',
        'asymmetric_gaussian',
        'double_gaussian',
        'lorentzian',
        'pseudo_voigt',
        'spline',
    ],
)
def test_lag_wide_window_default_width_none_recovers_narrow_pulse_lag(method):
    """Recover a narrow pulse lag in a 100 s window without edge bias."""

    nbin = 2000
    dt = 0.05
    bins = np.arange(nbin + 1, dtype=float) * dt
    time = 0.5 * (bins[:-1] + bins[1:])
    true_lag = 0.25
    xcts = 200.0 * np.exp(-0.5 * ((time - 50.0) / 0.15) ** 2)
    ycts = 190.0 * np.exp(-0.5 * ((time - (50.0 + true_lag)) / 0.15) ** 2)
    err = np.full(nbin, 0.5)

    lag = Lag(xcts, ycts, bins=bins, xcts_err=err, ycts_err=err, xtype='gg', ytype='gg')
    lag.calculate(method=method)

    assert lag.lag[0] == pytest.approx(true_lag, abs=0.02)
    lag_lo = lag.lag[0] - lag.lag[1]
    lag_hi = lag.lag[0] + lag.lag[2]
    assert np.isfinite(lag_lo) and np.isfinite(lag_hi)
    assert lag_lo <= lag_hi
    assert lag_lo == pytest.approx(true_lag, abs=0.02)
    assert lag_hi == pytest.approx(true_lag, abs=0.02)


def test_lag_polyfit_high_deg_and_width_validation():
    """Locate the global polynomial peak and reject invalid fit windows."""

    lag = _shifted_gauss_lag(true_lag=0.02)
    lag.calculate(method='polyfit', width=15, poly_deg=4)
    assert lag.lag[0] == pytest.approx(0.02, abs=0.01)

    with pytest.raises(ValueError, match='width'):
        lag.calculate(method='gaussian', width=0)

    with pytest.raises(ValueError, match='width'):
        lag.calculate(method='gaussian', width=-2)

    with pytest.raises(ValueError, match='at least 3'):
        lag.calculate(method='gaussian', threshold=0.999999)


def test_lag_high_met_grid_alignment_and_input_copy_isolation():
    """Reject shifted high-MET grids and isolate caller-owned inputs."""

    bins = 7.0e8 + np.arange(65, dtype=float) * 0.001
    cts = 100.0 * np.exp(-0.5 * ((np.arange(64) - 30.0) / 2.0) ** 2)
    err = np.ones(64, dtype=float)

    sig_x = ggSignal(cts, err, bins)
    sig_y_shifted = ggSignal(cts, err, bins + 0.010)
    with pytest.raises(ValueError, match='same time grid'):
        Lag.from_signals(sig_x, sig_y_shifted)

    with pytest.raises(ValueError, match='time is inconsistent'):
        resolve_time_grid(64, bins=bins, time=sig_y_shifted.time)

    # aligned high-MET grids succeed
    sig_y_same = ggSignal(cts, err, bins)
    lag_ok = Lag.from_signals(sig_x, sig_y_same)
    assert lag_ok.dt == pytest.approx(0.001, rel=1e-4)

    # equivalent sub-millisecond high-MET grids (80/100/256 us) must not fail dt quantization
    for sub_dt in (80e-6, 100e-6, 256e-6):
        n_sub = 20
        bins_a = 7.0e8 + np.arange(n_sub + 1, dtype=float) * sub_dt
        bins_b = (7.0e8 + sub_dt) + np.arange(-1, n_sub, dtype=float) * sub_dt
        ones = np.ones(n_sub, dtype=float)
        sig_a = ggSignal(ones, ones, bins_a)
        sig_b = ggSignal(ones, ones, bins_b)
        lag_sub = Lag.from_signals(sig_a, sig_b)
        assert lag_sub.dt == pytest.approx(sub_dt, rel=5e-3)
        grid_dt, _, _ = resolve_time_grid(n_sub, bins=bins_b, dt=sub_dt)
        assert grid_dt == pytest.approx(sub_dt, rel=5e-3)

    # genuinely mismatched sub-millisecond dt at high MET must still fail
    bins_100 = 7.0e8 + np.arange(21, dtype=float) * 100e-6
    bins_102 = 7.0e8 + np.arange(21, dtype=float) * 102e-6
    with pytest.raises(ValueError, match='same bin width'):
        Lag.from_signals(
            ggSignal(np.ones(20), np.ones(20), bins_100),
            ggSignal(np.ones(20), np.ones(20), bins_102),
        )

    # mutating caller buffers must not corrupt stored arrays
    x_buf = cts.copy()
    y_buf = cts.copy()
    e_buf = err.copy()
    lag_copy = Lag(x_buf, y_buf, bins=bins, xcts_err=e_buf, ycts_err=e_buf, xtype='gg', ytype='gg')
    x_buf[:] = -999.0
    e_buf[:] = 0.0
    assert np.allclose(lag_copy.xcts, cts)
    assert np.allclose(lag_copy.xcts_err, err)


def test_lag_histogram_title_formats_signed_offsets_without_double_signs(tmp_path, monkeypatch):
    """Format signed lag bounds when the observation falls outside the interval."""

    import matplotlib.axes

    lag = _shifted_gauss_lag(M=1, nbin=32)
    lag.calculate(method='argmax', width=8)

    captured_titles = []
    orig_set_title = matplotlib.axes.Axes.set_title

    def record_title(self, label, *args, **kwargs):

        captured_titles.append(label)

        return orig_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, 'set_title', record_title)

    # Case 1: lag_he < 0 (observed point above MC q84)
    lag.lag = [0.26480249, 0.00894578, -0.00807146]
    lag.save(str(tmp_path / 'neg_he'))

    # Case 2: lag_le < 0 (observed point below MC q16)
    lag.lag = [0.2412, -0.0045, 0.0123]
    lag.save(str(tmp_path / 'neg_le'))

    assert len(captured_titles) == 2
    assert '+-' not in captured_titles[0] and '--' not in captured_titles[0]
    assert '_{-0.008946}^{-0.008071}' in captured_titles[0]
    assert '+-' not in captured_titles[1] and '--' not in captured_titles[1]
    assert '_{+0.0045}^{+0.0123}' in captured_titles[1]
