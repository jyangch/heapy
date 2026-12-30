"""Tests for the CWT wavelet-spectrum temporal analysis path."""

import json
import warnings

from astropy.io import fits
import numpy as np
import pytest

from heapy.auto.signal import pgSignal
from heapy.temp.cwt import CWT, ggCWT, pgCWT, ppCWT
import heapy.temp.temp_util as temp_util
from heapy.temp.temp_util import CwtPlotter, calculate_cwt_spectrum, estimate_cwt_tmv


def _pulse_counts(n=128):
    """Construct a Gaussian pulse on a uniform count background."""

    dt = 0.01
    bins = np.arange(n + 1, dtype=float) * dt
    time = 0.5 * (bins[:-1] + bins[1:])
    profile = 35.0 * np.exp(-0.5 * ((time - 0.6) / 0.05) ** 2)
    background = np.full(n, 4.0)
    counts = np.rint(background + profile)

    return counts, background, bins, dt


def _load_synthetic_gbm_tte(path, signal_start, nbins, dt, background_intervals):
    """Bin generated events and estimate the background from off-pulse intervals."""

    with fits.open(path, memmap=True) as hdul:
        trigger = float(hdul[0].header['TRIGTIME'])
        event_time = np.asarray(hdul['EVENTS'].data['TIME'], dtype=float) - trigger

    bins = signal_start + np.arange(nbins + 1, dtype=float) * dt
    counts = np.histogram(event_time, bins=bins)[0].astype(float)

    background_count = 0
    background_duration = 0.0
    for start, stop in background_intervals:
        background_count += np.count_nonzero((event_time >= start) & (event_time < stop))
        background_duration += stop - start

    background_rate = background_count / background_duration
    background = np.full(nbins, background_rate * dt)
    background_err = np.full(nbins, np.sqrt(background_count) / background_duration * dt)

    return counts, background, background_err, bins


def test_calculate_cwt_spectrum_returns_global_power_diagnostics():
    """Return consistent period, power and significance arrays."""

    counts, background, _bins, dt = _pulse_counts()
    spectrum = calculate_cwt_spectrum(counts - background, dt, max_time_scale=0.4)

    assert spectrum['mode'] == 'cwt'
    assert spectrum['mother'] == 'mexican_hat'
    assert np.asarray(spectrum['period']).ndim == 1
    assert np.asarray(spectrum['global_ws']).shape == np.asarray(spectrum['period']).shape
    assert np.asarray(spectrum['power']).shape[0] == np.asarray(spectrum['period']).size
    assert np.all(np.diff(spectrum['period']) > 0)
    assert np.isfinite(spectrum['spectrum_power']).all()


def test_calculate_cwt_spectrum_rejects_non_power_of_two_samples():
    """Reject light curves whose lengths are not powers of two."""

    with pytest.raises(ValueError, match='power of 2'):
        calculate_cwt_spectrum(np.arange(12, dtype=float), 0.1)


def test_estimate_cwt_tmv_searches_from_large_to_small_scales():
    """Search for significant power from long to short periods."""

    period = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    bg_upper = np.ones_like(period)
    spectrum_power = np.array([2.0, 2.0, 0.5, 0.5, 2.0, 2.0])

    res = estimate_cwt_tmv(period, spectrum_power, bg_upper, min_consecutive=2)

    assert res['is_upper_limit'] is False
    assert res['quality'] == 'robust'
    assert res['first_index'] == 4
    assert res['tmv'] == pytest.approx(np.sqrt(8.0 * 16.0))


def test_estimate_cwt_tmv_all_scales_above_envelope_is_upper_limit():
    """Report an upper limit when every scale exceeds the envelope."""

    period = np.array([1.0, 2.0, 4.0, 8.0])
    bg_upper = np.ones_like(period)
    spectrum_power = np.full_like(period, 2.0)

    res = estimate_cwt_tmv(period, spectrum_power, bg_upper, min_consecutive=2)

    assert res['is_upper_limit'] is True
    assert res['quality'] == 'upper_limit'
    assert res['first_index'] == 0
    assert res['tmv'] == pytest.approx(period[0])


def test_cwt_calculate_returns_only_tmv_result():
    """Return the timescale result without retaining a second result object."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    res = cwt.calculate(
        max_time_scale=0.4,
        confidence=0.90,
        min_consecutive=1,
    )

    assert res is cwt.tmv_res
    assert hasattr(cwt, 'cwt_res') is False
    tmv_res = res
    assert tmv_res['method'] == 'cwt'
    assert tmv_res['spectrum']['mode'] == 'cwt'
    assert tmv_res['confidence'] == pytest.approx(0.90)
    assert 'type' not in tmv_res
    assert 'null_model' not in tmv_res
    assert 'dt' not in tmv_res
    assert 'time' not in tmv_res
    assert 'ncts' not in tmv_res
    assert 'ncts_err' not in tmv_res
    assert 'tmv_err_lo' not in tmv_res
    assert 'tmv_err_hi' not in tmv_res
    assert 'bg_upper' in tmv_res['diag']
    assert len(tmv_res['diag']['period']) == len(tmv_res['spectrum']['period'])


def test_cwt_class_result_keeps_serialized_spectrum_compact():
    """Keep the serialized wavelet summary compact."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    res = cwt.calculate(max_time_scale=0.4)

    assert 'power' not in res['spectrum']
    assert 'wave' not in res['spectrum']
    assert 'spectrum_power' in res['spectrum']


def test_cwt_calculate_uses_twin_only_for_analysis():
    """Restrict the analysis window without trimming the original curve."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )
    twin = [0.32, 0.95]

    res = cwt.calculate(twin=twin, max_time_scale=0.4, require_power_of_two=False)

    expected = (cwt.time >= twin[0]) & (cwt.time <= twin[1])
    assert cwt.ncts.size == counts.size
    assert res['analysis_window']['twin'] == pytest.approx(twin)
    assert res['analysis_window']['nbin'] == int(expected.sum())


def test_cwt_calculate_does_not_keep_one_shot_calculation_state():
    """Release transient analysis state after each calculation."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    cwt.calculate(twin=[0.32, 0.95], max_time_scale=0.4, require_power_of_two=False)

    assert hasattr(cwt, 'spectrum_twin') is False
    assert hasattr(cwt, 'spectrum_kwargs') is False
    assert hasattr(cwt, 'analysis_index') is False
    assert hasattr(cwt, 'cwt_res') is False


def test_cwt_generate_mc_simulation_includes_observed_ncts_row():
    """Preserve the observation in the first Monte Carlo row."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    res = cwt.generate_mc_simulation(3)

    assert res is None
    assert cwt.nmc == 3
    assert cwt.mc_ncts.shape == (4, counts.size)
    assert cwt.mc_ncts[0] == pytest.approx(counts - background)


def test_cwt_accepts_bins_and_dt_time_grid_forms():
    """Reconstruct the same grid from bin edges or sample times."""

    counts, background, bins, dt = _pulse_counts()
    time = 0.5 * (bins[:-1] + bins[1:])

    from_bins = CWT(
        counts,
        bins=bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )
    from_time = CWT(
        counts,
        dt=dt,
        time=time,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    assert from_bins.dt == pytest.approx(dt)
    assert from_bins.time == pytest.approx(time)
    assert from_time.bins == pytest.approx(bins)
    assert from_time.time == pytest.approx(time)


def test_cwt_core_does_not_keep_unused_exposure_geometry_state():
    """Keep unused exposure geometry out of the wavelet calculation."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(
        counts,
        bins=bins,
        bcts=background,
        bcts_err=np.full_like(background, 0.2),
        type='pg',
    )

    assert hasattr(cwt, 'exp') is False
    assert hasattr(cwt, 'lbins') is False
    assert hasattr(cwt, 'rbins') is False
    assert hasattr(cwt, 'binsize') is False


def test_pp_and_gg_cwt_use_expected_net_count_inputs():
    """Propagate net counts from Poisson and Gaussian signal models."""

    counts, background, bins, _dt = _pulse_counts()
    pp = ppCWT.frombin(counts, background / 2.0, bins, backscale=2.0)
    gg = ggCWT(counts - background, np.sqrt(counts), bins)

    assert pp.type == 'pp'
    assert gg.type == 'gg'
    assert pp.ncts == pytest.approx(counts - background)
    assert gg.ncts == pytest.approx(counts - background)


def test_ggCWT_requires_bin_edges_not_legacy_dt():
    """Require explicit bin edges for Gaussian light curves."""

    counts, background, _bins, dt = _pulse_counts()

    with pytest.raises(TypeError, match=r'size\(bins\)'):
        ggCWT(counts - background, np.sqrt(counts), dt)


def test_pgCWT_from_pgsignal_bypasses_lazy_event_constructor():
    """Construct a wavelet analysis from a fitted signal without refitting."""

    counts, background, bins, _dt = _pulse_counts()
    signal = pgSignal.__new__(pgSignal)
    signal.poly_res = {'ready': True}
    signal.cts = counts
    signal.bins = bins
    signal.bcts = background
    signal.bcts_err = np.full_like(background, 0.2)

    cwt = pgCWT.from_pgsignal(signal)

    assert isinstance(cwt, pgCWT)
    assert cwt.cts == pytest.approx(counts)
    assert cwt.bcts == pytest.approx(background)
    assert cwt.ncts == pytest.approx(counts - background)


def test_cwt_save_writes_json_and_pdf(tmp_path):
    """Save the timescale summary and diagnostic PDF."""

    counts, background, bins, _dt = _pulse_counts()
    cwt = CWT(counts, bins, bcts=background, bcts_err=np.full_like(background, 0.2), type='pg')
    cwt.calculate(max_time_scale=0.4, confidence=0.90, min_consecutive=1)

    cwt.save(str(tmp_path))

    tmv_data = json.loads((tmp_path / 'tmv_res.json').read_text())
    assert tmv_data['method'] == 'cwt'
    assert not (tmp_path / 'cwt_res.json').exists()
    assert (tmp_path / 'cwt.pdf').exists()


def _write_synthetic_gbm_tte(path, signal_start, nbins, dt, background_intervals, seed):
    """Create a synthetic GBM TTE FITS file mimicking a bright multi-scale burst."""

    rng = np.random.default_rng(seed)
    trigtime = 5.0e8
    t_lo = min(iv[0] for iv in background_intervals)
    t_hi = max(max(iv[1] for iv in background_intervals), signal_start + nbins * dt)
    duration = t_hi - t_lo

    # Steady Poisson background (~1500 cts/s) plus a narrow bright burst pulse inside the signal window
    n_bkg = int(rng.poisson(1500.0 * duration))
    t_bkg = rng.uniform(t_lo, t_hi, size=n_bkg)
    pulse_center = signal_start + 0.35 * nbins * dt
    pulse_sigma = max(4.0 * dt, 0.05)
    t_pulse = rng.normal(pulse_center, pulse_sigma, size=4000)
    t_pulse = t_pulse[(t_pulse >= signal_start) & (t_pulse < signal_start + nbins * dt)]
    events = np.sort(np.concatenate([t_bkg, t_pulse])) + trigtime

    primary = fits.PrimaryHDU()
    primary.header['TRIGTIME'] = trigtime
    ev_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name='TIME', format='D', array=events)],
        name='EVENTS',
    )
    fits.HDUList([primary, ev_hdu]).writeto(path, overwrite=True)


@pytest.mark.parametrize(
    ('name', 'signal_start', 'nbins', 'dt', 'background_intervals', 'max_time_scale', 'seed'),
    [
        (
            'GRB 100724B-like',
            8.195,
            1024,
            0.064,
            [(-30.0, 0.0), (130.0, 250.0)],
            8.0,
            100724,
        ),
        (
            'GRB 160509A-like',
            10.0,
            1024,
            0.008,
            [(-120.0, -20.0), (60.0, 250.0)],
            1.0,
            160509,
        ),
    ],
)
def test_cwt_spectrum_from_synthetic_gbm_tte(
    tmp_path,
    name,
    signal_start,
    nbins,
    dt,
    background_intervals,
    max_time_scale,
    seed,
):
    """Compute wavelet spectra from synthetic GBM event lists."""

    path = tmp_path / f'{seed}_tte.fit'
    _write_synthetic_gbm_tte(path, signal_start, nbins, dt, background_intervals, seed)
    counts, background, background_err, bins = _load_synthetic_gbm_tte(
        path, signal_start, nbins, dt, background_intervals
    )
    cwt = CWT(counts, bins, bcts=background, bcts_err=background_err, type='pg')

    res = cwt.calculate(max_time_scale=max_time_scale)

    period = np.asarray(res['spectrum']['period'], dtype=float)
    spectrum_power = np.asarray(res['spectrum']['spectrum_power'], dtype=float)
    assert cwt.dt == pytest.approx(dt), name
    assert period.size > 0, name
    assert np.all(np.diff(period) > 0), name
    assert np.isfinite(cwt.ncts).all(), name
    assert np.isfinite(spectrum_power).all(), name
    assert np.nanmax(spectrum_power) > 0, name


def test_cwt_uses_liu2007_scale_correction_without_autocorrelation():
    """Divide global wavelet power by scale without an autocorrelation offset."""

    counts, background, _bins, dt = _pulse_counts()
    spec = calculate_cwt_spectrum(counts - background, dt, max_time_scale=0.4, correct_scale=True)

    expected = np.asarray(spec['global_ws']) / np.asarray(spec['scale'])
    assert np.allclose(spec['spectrum_power'], expected, rtol=1e-12, atol=1e-12)


def test_cwt_removes_pycwt_and_supports_all_mothers():
    """Exercise all supported mother wavelets without PyCWT."""

    assert not hasattr(temp_util, 'pycwt')
    assert not hasattr(temp_util, 'box_smooth')
    assert temp_util.CwtPlotter is CwtPlotter

    counts, background, _bins, dt = _pulse_counts()
    net = counts - background
    for mother, param in [('mexican_hat', 2), ('dog', 6), ('morlet', 6.0), ('paul', 4)]:
        spec = calculate_cwt_spectrum(net, dt, mother=mother, param=param, max_time_scale=0.4)
        assert np.all(np.isfinite(spec['spectrum_power']))
        assert np.nanmax(spec['spectrum_power']) > 0


def test_cwt_validates_params_early_and_handles_zero_variance_mc():
    """Verify early parameter validation and safe handling of zero-variance null draws."""

    counts, background, bins, _dt = _pulse_counts(n=32)
    cwt = CWT(counts, bins, bcts=background, bcts_err=np.full_like(background, 0.1), type='pg')

    with pytest.raises(ValueError, match='confidence'):
        cwt.calculate(confidence=1.5)

    with pytest.raises(ValueError, match='min_consecutive'):
        cwt.calculate(min_consecutive=0)

    # Very sparse Poisson background where many null draws are all-zero (variance == 0)
    sparse_bkg = np.full(32, 0.01)
    sparse_cts = np.zeros(32)
    sparse_cts[15] = 10.0
    cwt_sparse = CWT(sparse_cts, bins, bcts=sparse_bkg, type='pp')
    res = cwt_sparse.calculate(max_time_scale=0.2)
    assert np.all(np.isfinite(res['diag']['bg_upper']))


def test_cwt_default_mother_params_constant_float_spike_and_zero_envelope():
    """Check default wavelet parameters and degenerate input handling."""

    counts, background, _bins, dt = _pulse_counts()
    net = counts - background
    spec_morlet = calculate_cwt_spectrum(net, dt, mother='morlet', max_time_scale=0.4)
    assert spec_morlet['param'] == pytest.approx(6.0)
    spec_paul = calculate_cwt_spectrum(net, dt, mother='paul', max_time_scale=0.4)
    assert spec_paul['param'] == 4

    with pytest.raises(ValueError, match='variance'):
        calculate_cwt_spectrum(np.full(64, 0.1), 0.1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        spec_spike = calculate_cwt_spectrum(np.array([4.0, 0.0, 0.0, 0.0]), 0.1)
    assert np.isfinite(spec_spike['autocorrelation'])
    assert spec_spike['autocorrelation'] == 0.0
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    period = np.array([1.0, 2.0, 4.0, 8.0])
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter('always')
        tmv = estimate_cwt_tmv(
            period, np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0, 0.0])
        )
    assert np.isfinite(tmv['tmv'])
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught2)
