"""Regression tests for Scheme C light-curve state management and cache invalidation."""

from dataclasses import fields
import os
import pickle

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.batpipe import BatCurveResult, batPipe
from heapy.pipe.event import Event, gbmTTE, gecamEVT, gridgroundTTE, gridTTE
from heapy.pipe.image import Image, epImage, swiftImage
from heapy.pipe.pipe_util import (
    ExposureRebinCurveResult,
    RebinCurveResult,
    clear_curve_result,
)


def _write_gbm_tte(path, times, phas, channels=None, detnam='NAI_00'):
    """Write a minimal GBM TTE FITS file."""

    channels = np.arange(8, dtype=np.int16) if channels is None else np.asarray(channels, np.int16)
    nch = len(channels)
    emin = np.linspace(10.0, 10.0 + 10.0 * (nch - 1), nch, dtype=np.float32)
    emax = emin + 10.0

    primary = fits.PrimaryHDU()
    primary.header['DETNAM'] = detnam
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='PHA', format='I', array=np.asarray(phas, dtype=np.int16)),
        ],
        name='EVENTS',
    )
    eb_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=channels),
            fits.Column(name='E_MIN', format='E', array=emin),
            fits.Column(name='E_MAX', format='E', array=emax),
        ],
        name='EBOUNDS',
    )
    t0 = float(np.min(times)) if len(times) else 0.0
    t1 = float(np.max(times)) if len(times) else 10.0
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([t0])),
            fits.Column(name='STOP', format='D', array=np.array([t1])),
        ],
        name='GTI',
    )
    fits.HDUList([primary, ev_hdu, eb_hdu, gti_hdu]).writeto(path, overwrite=True)


def _write_gecam_evt(path, times, pis, gain_types):
    """Write a minimal GECAM event FITS file with EVENTS01 and EVENTS02."""

    primary = fits.PrimaryHDU()
    ev01 = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='PI', format='I', array=np.asarray(pis, dtype=np.int16)),
            fits.Column(name='GAIN_TYPE', format='I', array=np.asarray(gain_types, dtype=np.int16)),
        ],
        name='EVENTS01',
    )
    ev02 = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64) + 1.0),
            fits.Column(name='PI', format='I', array=np.asarray(pis, dtype=np.int16)),
            fits.Column(name='GAIN_TYPE', format='I', array=np.asarray(gain_types, dtype=np.int16)),
        ],
        name='EVENTS02',
    )
    ch = np.arange(4, dtype=np.int16)
    eb_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=ch),
            fits.Column(
                name='E_MIN', format='E', array=np.array([10, 20, 30, 40], dtype=np.float32)
            ),
            fits.Column(
                name='E_MAX', format='E', array=np.array([20, 30, 40, 50], dtype=np.float32)
            ),
        ],
        name='EBOUNDS',
    )
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([0.0])),
            fits.Column(name='STOP', format='D', array=np.array([100.0])),
        ],
        name='GTI',
    )
    fits.HDUList([primary, ev01, ev02, eb_hdu, gti_hdu]).writeto(path, overwrite=True)


def _write_grid_tte_and_rsp(tte_path, rsp_path, times, energies):
    """Write minimal GRID TTE and RSP FITS files for detector 0."""

    n = len(times)
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='t0', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='E0', format='E', array=np.asarray(energies, dtype=np.float32)),
            fits.Column(name='adcv0', format='I', array=np.zeros(n, dtype=np.int16)),
            fits.Column(name='adcv_c0', format='I', array=np.zeros(n, dtype=np.int16)),
        ],
        name='T_E0',
    )
    fits.HDUList([fits.PrimaryHDU(), ev_hdu]).writeto(tte_path, overwrite=True)

    eb_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.array([0, 1, 2, 3], dtype=np.int16)),
            fits.Column(
                name='E_MIN', format='E', array=np.array([20, 40, 60, 80], dtype=np.float32)
            ),
            fits.Column(
                name='E_MAX', format='E', array=np.array([40, 60, 80, 100], dtype=np.float32)
            ),
        ],
        name='EBOUNDS',
    )
    fits.HDUList([fits.PrimaryHDU(), eb_hdu]).writeto(rsp_path, overwrite=True)


def _write_img_evt_fits(path, times, pis, gtis, tstart=None):
    """Write a minimal X-ray imaging event FITS file."""

    times = np.asarray(times, dtype=np.float64)
    pis = np.asarray(pis, dtype=np.int16)
    xs = np.full(len(times), 500.0, dtype=np.float32)
    ys = np.full(len(times), 500.0, dtype=np.float32)
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='PI', format='I', array=pis),
            fits.Column(name='X', format='E', array=xs),
            fits.Column(name='Y', format='E', array=ys),
        ],
        name='EVENTS',
    )
    ev_hdu.header['TSTART'] = float(times[0] if tstart is None and len(times) else (tstart or 0.0))
    ev_hdu.header['UTCFINIT'] = -20.0
    gti_arr = np.asarray(gtis, dtype=np.float64).reshape(-1, 2)
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=gti_arr[:, 0]),
            fits.Column(name='STOP', format='D', array=gti_arr[:, 1]),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), ev_hdu, gti_hdu]).writeto(path, overwrite=True)


def _write_pi_fits(path, backscal):
    """Write a minimal SPECTRUM FITS file."""

    sp_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.array([0, 1], dtype=np.int16)),
            fits.Column(name='COUNTS', format='J', array=np.array([10, 20], dtype=np.int32)),
        ],
        name='SPECTRUM',
    )
    sp_hdu.header['BACKSCAL'] = float(backscal)
    fits.HDUList([fits.PrimaryHDU(), sp_hdu]).writeto(path, overwrite=True)


def _write_corr_fits(path, times, corrfacts):
    """Write a minimal Swift LCCORRFACT FITS file."""

    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='CORRFACT', format='D', array=np.asarray(corrfacts, dtype=np.float64)),
        ],
        name='LCCORRFACT',
    )
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _write_bat_ufevt(path, tstart=1000.0, tstop=1100.0, trigtime=1010.0):
    """Write a minimal Swift BAT unfiltered event FITS file."""

    ev_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name='TIME', format='D', array=np.array([tstart, tstop]))],
        name='EVENTS',
    )
    ev_hdu.header['RA_OBJ'] = 123.4
    ev_hdu.header['DEC_OBJ'] = -45.6
    ev_hdu.header['UTCFINIT'] = -20.0
    ev_hdu.header['TRIGTIME'] = trigtime
    ev_hdu.header['TSTART'] = tstart
    ev_hdu.header['TSTOP'] = tstop
    fits.HDUList([fits.PrimaryHDU(), ev_hdu]).writeto(path, overwrite=True)


def _install_fake_xselect(monkeypatch, cls, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0):
    """Install a mock xselect runner on ``cls``."""

    state = {'calls': [], 'src_bs': src_bs, 'bkg_bs': bkg_bs}

    def fake_run_xselect(commands, **kwargs):

        state['calls'].append(list(commands))
        for cmd in commands:
            if cmd.startswith('save spectrum '):
                out = cmd[len('save spectrum ') :]
                bs = (
                    state['bkg_bs']
                    if out.endswith('bkg.pi') or out.endswith('.bkg')
                    else state['src_bs']
                )
                _write_pi_fits(out, bs)
            elif cmd.startswith('save events ') or cmd.startswith('save event '):
                out = cmd.split()[-1]
                ts = bkg_times if out.endswith('bkg.evt') else src_times
                _write_img_evt_fits(out, ts, np.full(len(ts), 100), [[ts[0], ts[-1]]])
            elif cmd.startswith('save curve '):
                out = cmd[len('save curve ') :]
                fits.HDUList([fits.PrimaryHDU()]).writeto(out, overwrite=True)

        return '', ''

    monkeypatch.setattr(cls, '_run_xselect', staticmethod(fake_run_xselect))

    return state


def _read_bytes(path):
    """Read raw file bytes using a context manager."""

    with open(path, 'rb') as fh:
        data = fh.read()

    return data


def _write_gridground_evt(path, times, pis, det='0'):
    """Write a minimal GRID ground-calibration TTE FITS file."""

    primary = fits.PrimaryHDU()
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='PI', format='I', array=np.asarray(pis, dtype=np.int16)),
        ],
        name=f'EVENTS{det}',
    )
    ch = np.arange(4, dtype=np.int16)
    eb_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=ch),
            fits.Column(
                name='E_MIN', format='E', array=np.array([10, 20, 30, 40], dtype=np.float32)
            ),
            fits.Column(
                name='E_MAX', format='E', array=np.array([20, 30, 40, 50], dtype=np.float32)
            ),
        ],
        name='EBOUNDS',
    )
    fits.HDUList([primary, ev_hdu, eb_hdu]).writeto(path, overwrite=True)


def _write_bat_rate_fits(path, times, rates, errs, *, timedel=1.0, timepixr=0.0, ngoodpix=1000):
    """Write a minimal BAT RATE light curve FITS file."""

    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='RATE', format='D', array=np.asarray(rates, dtype=np.float64)),
            fits.Column(name='ERROR', format='D', array=np.asarray(errs, dtype=np.float64)),
        ],
        name='RATE',
    )
    hdu.header['NGOODPIX'] = ngoodpix
    hdu.header['TIMEPIXR'] = timepixr
    hdu.header['TIMEDEL'] = timedel
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _make_bat_pipe(tmp_path, monkeypatch, rate_fn, *, tstart=1000.0, tstop=1020.0, trigtime=1000.0):
    """Create a mocked batPipe instance with a pluggable light-curve writer."""

    obs_dir = tmp_path / 'bat_obs'
    ev_dir = obs_dir / 'event'
    ev_dir.mkdir(parents=True, exist_ok=True)
    ufevt = ev_dir / 'sw_uf.evt'
    cal = obs_dir / 'cal.fits'
    mask = obs_dir / 'mask.fits'
    att = obs_dir / 'att.fits'
    aux = obs_dir / 'aux.fits'
    _write_bat_ufevt(ufevt, tstart=tstart, tstop=tstop, trigtime=trigtime)
    for path in (cal, mask, att, aux):
        path.write_text('dummy')

    state = {'lc_calls': 0, 'lc_outfiles': [], 'preexisting_at_call': []}

    def fake_run_commands(self, commands, **kwargs):

        exe = commands[0]
        if exe == 'batbinevt':
            out = next(cmd.split('=', 1)[1] for cmd in commands if cmd.startswith('outfile='))
            if any(cmd == 'outtype=dpi' for cmd in commands):
                with open(out, 'w') as fh:
                    fh.write('dpi')
            elif any(cmd == 'outtype=lc' for cmd in commands):
                state['lc_calls'] += 1
                state['lc_outfiles'].append(out)
                state['preexisting_at_call'].append(os.path.exists(out))
                rate_fn(self, out, state['lc_calls'])
        elif exe == 'bathotpix':
            out = next(cmd.split('=', 1)[1] for cmd in commands if cmd.startswith('outfile='))
            with open(out, 'w') as fh:
                fh.write('mask')

        return '', ''

    monkeypatch.setattr(batPipe, '_run_commands', fake_run_commands)
    pipe = batPipe(str(ufevt), str(cal), str(mask), str(att), str(aux))

    return pipe, state


def _make_sample_rebin_kwargs(n_bins=3, *, net_rates=None):
    """Build valid keyword arguments for RebinCurveResult."""

    edges = np.column_stack((np.arange(n_bins, dtype=float), np.arange(1, n_bins + 1, dtype=float)))
    rebinsize = edges[:, 1] - edges[:, 0]
    rates = (
        np.asarray(net_rates, dtype=float)
        if net_rates is not None
        else np.linspace(-1.0, 2.0, n_bins)
    )
    errs = np.full(n_bins, 0.5, dtype=float)

    return {
        'lc_rebin_list': edges,
        'lc_net_rects': rates * rebinsize,
        'lc_net_rects_err': errs * rebinsize,
        'lc_retime': np.mean(edges, axis=1),
        'lc_rebinsize': rebinsize,
        'lc_retime_err': 0.5 * rebinsize,
        'lc_net_rerate': rates,
        'lc_net_rerate_err': errs,
        'lc_retime_step': edges.flatten(),
        'lc_net_rerate_step': np.repeat(rates, 2),
    }


def _make_sample_exposure_rebin_kwargs(n_bins=3):
    """Build valid keyword arguments for ExposureRebinCurveResult."""

    kwargs = _make_sample_rebin_kwargs(n_bins=n_bins)
    kwargs.update(
        {
            'lc_reexps': np.ones(n_bins, dtype=float),
            'lc_src_rects': np.full(n_bins, 5.0, dtype=float),
            'lc_src_rects_err': np.full(n_bins, np.sqrt(5.0), dtype=float),
            'lc_bkg_rebcts': np.full(n_bins, 2.0, dtype=float),
            'lc_bkg_rebcts_err': np.full(n_bins, 0.4, dtype=float),
        }
    )

    return kwargs


def _make_sample_bat_kwargs():
    """Build valid BatCurveResult kwargs with a NaN gap bin and negative net rate."""

    edges = np.array([0.0, 1.0, 2.0, 5.0, 6.0], dtype=float)
    bin_list = np.column_stack((edges[:-1], edges[1:]))
    rates = np.array([-0.5, 2.0, np.nan, 0.0], dtype=float)
    errs = np.array([0.2, 0.3, np.nan, 0.0], dtype=float)

    return {
        'lcfile': '/tmp/grb.lc',
        'ngoodpix': 1000,
        '_extracted_lc_params': ((0.0, 6.0), 1.0, (15.0, 350.0), 1000.0),
        'lc_time': np.mean(bin_list, axis=1),
        'lc_bins': edges,
        'lc_bin_list': bin_list,
        'lc_net_rate': rates,
        'lc_net_rate_err': errs,
        'lc_net_cts': rates * 1.0,
        'lc_net_cts_err': errs * 1.0,
        'lc_net_crate': np.nancumsum(rates),
    }


def test_curve_result_dataclasses_schema_validation_and_clear():
    """Verify curve result field schemas, validation boundaries, and cleanup."""

    assert len(fields(RebinCurveResult)) == 10
    assert len(fields(ExposureRebinCurveResult)) == 15
    assert len(fields(BatCurveResult)) == 11
    assert not hasattr(Image, '_DERIVED_LC_ATTRS')
    assert not hasattr(batPipe, '_LC_ATTRS')

    rebin_kw = _make_sample_rebin_kwargs(net_rates=[-2.0, 0.0, 3.0])
    res_rebin = RebinCurveResult(**rebin_kw)
    assert res_rebin.lc_rebin_list is rebin_kw['lc_rebin_list']
    assert vars(res_rebin)['lc_net_rerate'] is rebin_kw['lc_net_rerate']

    # kw_only=True rejects positional construction, frozen=True blocks rebinding, eq=False avoids array truthiness
    with pytest.raises(TypeError):
        RebinCurveResult(*rebin_kw.values())
    with pytest.raises(AttributeError):
        res_rebin.lc_retime = np.array([0.0])
    res_rebin_2 = RebinCurveResult(**rebin_kw)
    assert (res_rebin == res_rebin_2) is False

    # Missing required field fails loudly
    missing_kw = dict(rebin_kw)
    missing_kw.pop('lc_net_rerate_step')
    with pytest.raises(TypeError):
        RebinCurveResult(**missing_kw)

    # Bad rebin shapes/values fail validation
    bad_empty = _make_sample_rebin_kwargs(n_bins=0)
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_empty)

    bad_neg_err = dict(rebin_kw)
    bad_neg_err['lc_net_rerate_err'] = np.array([0.5, -0.1, 0.5])
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_neg_err)

    bad_nonfinite = dict(rebin_kw)
    bad_nonfinite['lc_net_rerate'] = np.array([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_nonfinite)

    exp_kw = _make_sample_exposure_rebin_kwargs()
    res_exp = ExposureRebinCurveResult(**exp_kw)
    assert len(vars(res_exp)) == 15

    bad_exp = dict(exp_kw)
    bad_exp['lc_reexps'] = np.array([1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        ExposureRebinCurveResult(**bad_exp)

    # BatCurveResult allows NaN gaps and negative rates but rejects +/-inf
    bat_kw = _make_sample_bat_kwargs()
    res_bat = BatCurveResult(**bat_kw)
    assert np.isnan(res_bat.lc_net_rate[2])
    assert res_bat.lc_net_rate[0] == -0.5

    bad_inf = dict(bat_kw)
    bad_inf['lc_net_rate'] = np.array([1.0, np.inf, np.nan, 0.0])
    with pytest.raises(ValueError):
        BatCurveResult(**bad_inf)

    bad_neg_bat_err = dict(bat_kw)
    bad_neg_bat_err['lc_net_rate_err'] = np.array([0.1, -0.2, np.nan, 0.1])
    with pytest.raises(ValueError):
        BatCurveResult(**bad_neg_bat_err)

    # clear_curve_result clears all 15 inherited fields while preserving unrelated lc_factor
    class Dummy:
        pass

    holder = Dummy()
    holder.lc_factor = np.array([1.2, 1.3])
    holder.__dict__.update(vars(res_exp))
    for field in fields(ExposureRebinCurveResult):
        assert hasattr(holder, field.name)
    clear_curve_result(holder, ExposureRebinCurveResult)
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(holder, field.name)
    assert hasattr(holder, 'lc_factor')


def test_event_filter_grid_bg_invalidation_and_calc_autobs_sync(tmp_path, monkeypatch):
    """Verify Event rebin invalidation and calc_autobs derived-cache sync."""

    gbm_file = tmp_path / 'gbm_state.fits'
    # 40 photons split across 10 bins (4/bin): half in PHA=1, half in PHA=5
    times = np.linspace(100.1, 109.9, 40)
    phas = np.array([1 if i % 2 == 0 else 5 for i in range(40)], dtype=np.int16)
    _write_gbm_tte(gbm_file, times, phas, channels=np.arange(8, dtype=np.int16))

    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=100.0)
    tte.lc_t1t2 = [0.0, 10.0]
    tte.lc_binsize = 1.0
    tte.bs_deg = 0

    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_rebin_1'))
    assert len(tte.lc_rebin_list) == 10
    assert np.sum(tte.lc_src_rects) == pytest.approx(40.0)

    # Failed filter must preserve existing rebin and caches
    with pytest.raises((NameError, ValueError, TypeError)):
        tte.filter('UNKNOWN_COL > 0')
    assert hasattr(tte, 'lc_rebin_list')
    assert np.sum(tte.lc_src_rects) == pytest.approx(40.0)

    # Successful filter from 40 -> 20 events must clear all 15 rebin attributes
    tte.filter_pha([0, 2])
    assert int(np.sum(tte.lc_src_cts)) == 20
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(tte, field.name)

    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_rebin_2'))
    assert np.sum(tte.lc_src_rects) == pytest.approx(20.0)

    # Grid changes (lc_binsize 1 -> 2, lc_t1t2 10 -> 5) clear rebin
    tte.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(tte, field.name)
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_rebin_3'))
    assert len(tte.lc_rebin_list) == 5

    tte.lc_t1t2 = [0.0, 5.0]
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(tte, field.name)
    tte.lc_binsize = 1.0
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_rebin_4'))
    assert len(tte.lc_rebin_list) == 5

    # Consecutive extract_rebin_curve with different max_bin replaces entire result set
    tte.extract_rebin_curve(max_bin=2, min_evt=1000, savepath=str(tmp_path / 'ev_rebin_5'))
    assert len(tte.lc_rebin_list) == 2
    assert np.allclose(tte.lc_rebin_list, [[0.0, 2.0], [2.0, 5.0]])

    # Background parameter setters clear rebin while preserving lc_src_cts cache
    for attr_name, new_val in (
        ('bs_ignore', [[1.0, 2.0]]),
        ('bs_p0', 0.01),
        ('bs_sigma', 4.0),
        ('bs_deg', 1),
    ):
        tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / f'ev_bg_{attr_name}'))
        cached_src = tte.lc_src_cts
        setattr(tte, attr_name, new_val)
        for field in fields(ExposureRebinCurveResult):
            assert not hasattr(tte, field.name)
        assert tte.lc_src_cts is cached_src

    # slice_time clears rebin
    tte.bs_ignore = None
    tte.bs_deg = 0
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_rebin_slice'))
    tte.slice_time([0.0, 5.0], timezero=100.0)
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(tte, field.name)

    # Explicit calc_autobs() must fit once, update lc_bs and all 9 derived props, clear rebin, and roll back on failure
    import heapy.pipe.event as event_mod

    fit_state = {'bak_val': 1.0, 'calls': 0, 'fail': False}

    class FakePgSignal:
        def __init__(self, ts, bins, exp, ignore):

            self.n = len(bins) - 1
            self.bak = None
            self.bak_err = None

        def loop(self, p0=0.05, sigma=3, deg=None):

            fit_state['calls'] += 1
            if fit_state['fail']:
                raise RuntimeError('bg fit failed')
            self.bak = np.full(self.n, fit_state['bak_val'], dtype=float)
            self.bak_err = np.full(self.n, 0.1, dtype=float)

    monkeypatch.setattr(event_mod, 'pgSignal', FakePgSignal)
    tte.lc_t1t2 = [0.0, 5.0]
    tte.lc_binsize = 1.0

    bs1 = tte.lc_bs
    assert fit_state['calls'] == 1
    net1 = tte.lc_net_rate.copy()
    ccts1 = tte.lc_net_ccts.copy()
    assert np.allclose(tte.lc_bkg_rate, 1.0)
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_autobs'))
    assert hasattr(tte, 'lc_rebin_list')
    src_cached_before = tte.lc_src_cts

    # Force re-fit with same params -> underlying model shifts from 1.0 to 2.0
    fit_state['bak_val'] = 2.0
    tte.calc_autobs()
    assert fit_state['calls'] == 2
    assert tte.lc_bs is tte._lc_bs
    assert tte.lc_bs is not bs1
    assert fit_state['calls'] == 2
    assert np.allclose(tte.lc_bkg_rate, 2.0)
    assert np.allclose(tte.lc_bkg_cts, 2.0 * tte.lc_exps)
    assert np.allclose(tte.lc_net_rate, net1 - 1.0)
    assert np.allclose(tte.lc_net_cts, (net1 - 1.0) * tte.lc_exps)
    assert np.allclose(tte.lc_net_ccts, ccts1 - np.cumsum(tte.lc_exps))
    assert tte.lc_src_cts is src_cached_before
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(tte, field.name)

    # Failed calc_autobs() must preserve prior lc_bs, derived properties, and rebin
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_autobs_2'))
    bs2 = tte.lc_bs
    fit_state['fail'] = True
    with pytest.raises(RuntimeError, match='bg fit failed'):
        tte.calc_autobs()
    assert tte.lc_bs is bs2
    assert np.allclose(tte.lc_bkg_rate, 2.0)
    assert hasattr(tte, 'lc_rebin_list')


def test_event_atomic_reload_and_subclass_rollback(tmp_path):
    """Verify Event and subclasses roll back failed reloads and clear on success."""

    # Base Event + gbmTTE file reload rollback
    gbm_good = tmp_path / 'gbm_good.fits'
    gbm_good2 = tmp_path / 'gbm_good2.fits'
    _write_gbm_tte(gbm_good, np.linspace(10.0, 20.0, 20), np.ones(20, dtype=np.int16))
    _write_gbm_tte(gbm_good2, np.linspace(10.0, 20.0, 12), np.ones(12, dtype=np.int16))

    ev = Event(str(gbm_good))
    ev.lc_t1t2 = [0.0, 10.0]
    ev.lc_binsize = 2.0
    ev.bs_deg = 0
    ev.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ev_reload'))
    old_n = len(ev.event)

    with pytest.raises(OSError):
        ev.file = str(tmp_path / 'missing_event.fits')
    assert ev.file == str(gbm_good)
    assert len(ev.event) == old_n
    assert hasattr(ev, 'lc_rebin_list')

    ev.file = str(gbm_good2)
    assert len(ev.event) == 12
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(ev, field.name)

    # gbmTTE multi-file failure rollback
    tte = gbmTTE(str(gbm_good))
    tte.lc_t1t2 = [0.0, 10.0]
    tte.lc_binsize = 2.0
    tte.bs_deg = 0
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'tte_reload'))
    with pytest.raises(OSError):
        tte.file = [str(tmp_path / 'missing_tte.fits')]
    assert tte.file == [str(gbm_good)]
    assert len(tte.event) == 20
    assert hasattr(tte, 'lc_rebin_list')

    # gecamEVT det / gain_type failure rollback (missing EVENTS03)
    gecam_file = tmp_path / 'gecam.fits'
    _write_gecam_evt(
        gecam_file,
        np.linspace(10.0, 20.0, 20),
        np.zeros(20, dtype=np.int16),
        np.zeros(20, dtype=np.int16),
    )
    gev = gecamEVT(str(gecam_file), det='01', gain_type='HG')
    gev.lc_t1t2 = [0.0, 10.0]
    gev.lc_binsize = 2.0
    gev.bs_deg = 0
    gev.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'gev_reload'))

    with pytest.raises(KeyError):
        gev.det = '03'
    assert gev.det == '01'
    assert len(gev.event) == 20
    assert hasattr(gev, 'lc_rebin_list')

    gev.det = '02'
    assert gev.det == '02'
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(gev, field.name)

    # gridTTE rspfile / det failure rollback
    grid_tte = tmp_path / 'grid.tte'
    grid_rsp = tmp_path / 'grid.rsp'
    _write_grid_tte_and_rsp(grid_tte, grid_rsp, np.linspace(10.0, 20.0, 20), np.full(20, 35.0))
    gt = gridTTE(str(grid_tte), str(grid_rsp), det='0')
    gt.lc_t1t2 = [0.0, 10.0]
    gt.lc_binsize = 2.0
    gt.bs_deg = 0
    gt.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'gt_reload'))

    with pytest.raises(ValueError, match='same length'):
        gt.rspfile = [str(grid_rsp), str(grid_rsp)]
    assert gt.rspfile == [str(grid_rsp)]
    assert hasattr(gt, 'lc_rebin_list')

    with pytest.raises(KeyError):
        gt.det = '1'
    assert gt.det == '0'
    assert hasattr(gt, 'lc_rebin_list')

    # gridgroundTTE det failure rollback
    gg_file = tmp_path / 'gridground.fits'
    _write_gridground_evt(gg_file, np.linspace(10.0, 20.0, 20), np.zeros(20, dtype=np.int16))
    ggt = gridgroundTTE(str(gg_file), det='0')
    ggt.lc_t1t2 = [0.0, 10.0]
    ggt.lc_binsize = 2.0
    ggt.bs_deg = 0
    ggt.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'ggt_reload'))

    with pytest.raises(KeyError):
        ggt.det = '1'
    assert ggt.det == '0'
    assert hasattr(ggt, 'lc_rebin_list')


def test_event_reload_rolls_back_rng_state_and_keyboard_interrupt(tmp_path, monkeypatch):
    """Verify failed Event reloads restore RNG state and roll back KeyboardInterrupt."""

    # 1. gbmTTE: file 1 samples ENERGY, file 2 fails (different DETNAM)
    gbm_good = tmp_path / 'gbm_rng_good.fits'
    gbm_other = tmp_path / 'gbm_rng_other.fits'
    times_1k = np.linspace(100.0, 110.0, 1000)
    phas_1k = np.arange(1000, dtype=np.int16) % 8
    _write_gbm_tte(gbm_good, times_1k, phas_1k, detnam='NAI_00')
    _write_gbm_tte(gbm_other, times_1k, phas_1k, detnam='NAI_01')

    gbm_a = gbmTTE(str(gbm_good), random_seed=12345)
    gbm_b = gbmTTE(str(gbm_good), random_seed=12345)
    with pytest.raises(ValueError, match='different detectors'):
        gbm_a.file = [str(gbm_good), str(gbm_other)]
    assert gbm_a.file == [str(gbm_good)]

    gbm_a.file = str(gbm_good)
    gbm_b.file = str(gbm_good)
    assert np.array_equal(np.asarray(gbm_a.event['ENERGY']), np.asarray(gbm_b.event['ENERGY']))
    gbm_a.filter_energy([15, 55])
    gbm_b.filter_energy([15, 55])
    assert len(gbm_a.event) == len(gbm_b.event)

    # 2. gecamEVT: file 1 samples ENERGY, file 2 fails (missing file)
    gecam_good = tmp_path / 'gecam_rng_good.fits'
    _write_gecam_evt(
        gecam_good,
        times_1k,
        np.arange(1000, dtype=np.int16) % 4,
        np.zeros(1000, dtype=np.int16),
    )
    gev_a = gecamEVT(str(gecam_good), det='01', gain_type='HG', random_seed=12345)
    gev_b = gecamEVT(str(gecam_good), det='01', gain_type='HG', random_seed=12345)
    with pytest.raises(OSError):
        gev_a.file = [str(gecam_good), str(tmp_path / 'gecam_missing.fits')]
    assert gev_a.file == [str(gecam_good)]

    gev_a.file = str(gecam_good)
    gev_b.file = str(gecam_good)
    assert np.array_equal(np.asarray(gev_a.event['ENERGY']), np.asarray(gev_b.event['ENERGY']))

    # 3. gridgroundTTE: file 1 samples ENERGY, file 2 fails (missing file)
    gg_good = tmp_path / 'gg_rng_good.fits'
    _write_gridground_evt(gg_good, times_1k, np.arange(1000, dtype=np.int16) % 4, det='0')
    ggt_a = gridgroundTTE(str(gg_good), det='0', random_seed=12345)
    ggt_b = gridgroundTTE(str(gg_good), det='0', random_seed=12345)
    with pytest.raises(OSError):
        ggt_a.file = [str(gg_good), str(tmp_path / 'gg_missing.fits')]
    assert ggt_a.file == [str(gg_good)]

    ggt_a.file = str(gg_good)
    ggt_b.file = str(gg_good)
    assert np.array_equal(np.asarray(ggt_a.event['ENERGY']), np.asarray(ggt_b.event['ENERGY']))

    # 4. KeyboardInterrupt during FITS load must roll back file/det, caches, rebin, and RNG
    gbm_other2 = tmp_path / 'gbm_interrupt.fits'
    _write_gbm_tte(gbm_other2, times_1k[:50], phas_1k[:50], detnam='NAI_00')
    gbm_int = gbmTTE(str(gbm_good), random_seed=12345)
    gbm_int.filter_time(timezero=100.0)
    gbm_int.lc_t1t2 = [0.0, 10.0]
    gbm_int.lc_binsize = 1.0
    gbm_int.bs_deg = 0
    gbm_int.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'gbm_int_rebin'))
    cached_src = gbm_int.lc_src_cts
    old_rebin = gbm_int.lc_rebin_list.copy()

    orig_open = fits.open

    def interrupt_open(path, *args, **kwargs):

        if str(path) == str(gbm_other2):
            raise KeyboardInterrupt('user cancelled load')

        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr(fits, 'open', interrupt_open)
    with pytest.raises(KeyboardInterrupt, match='user cancelled load'):
        gbm_int.file = str(gbm_other2)
    monkeypatch.setattr(fits, 'open', orig_open)

    assert gbm_int.file == [str(gbm_good)]
    assert len(gbm_int.event) == 1000
    assert gbm_int.lc_src_cts is cached_src
    assert np.array_equal(gbm_int.lc_rebin_list, old_rebin)

    def interrupt_det_open(path, *args, **kwargs):

        raise KeyboardInterrupt('det reload interrupted')

    monkeypatch.setattr(fits, 'open', interrupt_det_open)
    with pytest.raises(KeyboardInterrupt, match='det reload interrupted'):
        gev_a.det = '02'
    monkeypatch.setattr(fits, 'open', orig_open)
    assert gev_a.det == '01'


def test_event_high_met_rebin_ulp_and_empty_window(tmp_path, monkeypatch):
    """Verify Event rebinning applies MET ULP tolerance and rejects empty windows."""

    import heapy.pipe.event as event_mod

    t0 = 755748935.3
    gbm_file = tmp_path / 'gbm_hm.fits'
    times = np.float64(t0) + np.linspace(-0.28, 0.68, 40)
    _write_gbm_tte(gbm_file, times, np.ones(40, dtype=np.int16))

    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=np.float64(t0))
    tte.lc_t1t2 = [-0.3, 0.7]
    tte.lc_binsize = 0.1
    tte.bs_deg = 0

    tte.extract_rebin_curve(tranges=[-0.3, 0.7], max_bin=1, savepath=str(tmp_path / 'hm_ev'))
    assert len(tte.lc_rebin_list) == 10

    with pytest.raises(ValueError, match='no light curve bins'):
        tte.extract_rebin_curve(
            tranges=[50.0, 60.0], max_bin=1, savepath=str(tmp_path / 'hm_ev_empty')
        )
    # Failed out-of-range rebin leaves prior valid rebin intact
    assert len(tte.lc_rebin_list) == 10

    # 10 ms high-MET subtraction loses ~2.86e-8 s > 1e-6 * 0.01 s without MET ULP tolerance
    gbm_10ms = tmp_path / 'gbm_hm_10ms.fits'
    times_10ms = np.float64(t0) + np.concatenate(
        [
            np.linspace(0.001, 0.009, 10),
            np.linspace(0.011, 0.019, 10),
            np.linspace(0.021, 0.029, 10),
        ]
    )
    _write_gbm_tte(gbm_10ms, times_10ms, np.ones(30, dtype=np.int16))

    tte_10ms = gbmTTE(str(gbm_10ms))
    tte_10ms.filter_time(timezero=np.float64(t0))
    tte_10ms.lc_t1t2 = [0.0, 0.03]
    tte_10ms.lc_binsize = 0.01
    tte_10ms.bs_deg = 0

    right = float((np.float64(t0) + np.float64(0.03)) - np.float64(t0))
    assert right < 0.03 - 1e-6 * 0.01
    tte_10ms.extract_rebin_curve(
        tranges=[0.0, right], max_bin=1, savepath=str(tmp_path / 'hm_ev_10ms')
    )
    assert len(tte_10ms.lc_rebin_list) == 3
    assert np.sum(tte_10ms.lc_src_rects) == pytest.approx(30.0)

    # Disabling MET ULP tolerance must drop the 3rd bin (proving test catches regressions)
    monkeypatch.setattr(event_mod, 'calc_met_ulp_tol', lambda _tz: 0.0)
    tte_10ms.extract_rebin_curve(
        tranges=[0.0, right], max_bin=1, savepath=str(tmp_path / 'hm_ev_10ms_noulp')
    )
    assert len(tte_10ms.lc_rebin_list) == 2
    assert np.sum(tte_10ms.lc_src_rects) == pytest.approx(20.0)


def test_image_filter_grid_ps_isolation_and_atomic_file_reload(tmp_path, monkeypatch):
    """Verify Image invalidation, 2-tuple lc_params, and atomic file reload."""

    evt1 = tmp_path / 'ep1.evt'
    evt2 = tmp_path / 'ep2.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    for path in (reg, bkg):
        path.write_text('circle(500,500,20)\n')

    # 40 source events in [0, 10]: 20 with PI=50, 20 with PI=200
    src_times = 100.0 + np.linspace(0.1, 9.9, 40)
    src_pis = np.array([50 if i % 2 == 0 else 200 for i in range(40)], dtype=np.int16)
    bkg_times = 100.0 + np.linspace(0.2, 9.8, 20)
    _write_img_evt_fits(evt1, src_times, src_pis, [[100.0, 110.0]], tstart=100.0)
    _write_img_evt_fits(evt2, src_times[:16], src_pis[:16], [[100.0, 110.0]], tstart=100.0)

    xselect_state = {'fail': False, 'src_times': src_times, 'src_pis': src_pis}

    def fake_run_xselect(commands, **kwargs):

        if xselect_state['fail']:
            raise RuntimeError('xselect failed on reload')
        for cmd in commands:
            if cmd.startswith('save spectrum '):
                out = cmd[len('save spectrum ') :]
                bs = 4.0 if out.endswith('bkg.pi') else 1.0
                sp_hdu = fits.BinTableHDU.from_columns(
                    [
                        fits.Column(name='CHANNEL', format='I', array=np.array([0, 1], np.int16)),
                        fits.Column(name='COUNTS', format='J', array=np.array([10, 20], np.int32)),
                    ],
                    name='SPECTRUM',
                )
                sp_hdu.header['BACKSCAL'] = bs
                fits.HDUList([fits.PrimaryHDU(), sp_hdu]).writeto(out, overwrite=True)
            elif cmd.startswith('save events '):
                out = cmd[len('save events ') :]
                if out.endswith('bkg.evt'):
                    _write_img_evt_fits(out, bkg_times, np.full(len(bkg_times), 50), [[100, 110]])
                else:
                    _write_img_evt_fits(
                        out, xselect_state['src_times'], xselect_state['src_pis'], [[100, 110]]
                    )
            elif cmd.startswith('save curve '):
                out = cmd[len('save curve ') :]
                fits.HDUList([fits.PrimaryHDU()]).writeto(out, overwrite=True)

        return '', ''

    monkeypatch.setattr(epImage, '_run_xselect', staticmethod(fake_run_xselect))

    img = epImage(str(evt1), str(reg), str(bkg))
    img.filter_time(timezero=100.0)
    img.lc_t1t2 = [0.0, 10.0]
    img.lc_binsize = 1.0

    # Public lc_params keeps 2-tuple signature
    assert len(img.lc_params) == 2

    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'img_rebin_1'))
    assert len(img.lc_rebin_list) == 10
    assert np.sum(img.lc_src_rects) == pytest.approx(40.0)

    # ps_p0 / ps_sigma must NOT clear unrelated rebin results
    ps_before = img.lc_ps
    img.ps_p0 = 0.01
    img.ps_sigma = 4.0
    assert img.lc_ps is not ps_before
    assert hasattr(img, 'lc_rebin_list')
    assert len(img.lc_rebin_list) == 10

    # Filter from 40 -> 20 events clears all 15 rebin attributes
    img.filter_pi([0, 100])
    assert int(np.sum(img.lc_src_cts)) == 20
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)

    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'img_rebin_2'))
    assert np.sum(img.lc_src_rects) == pytest.approx(20.0)

    # Grid changes clear all 15 rebin attributes
    img.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'img_rebin_3'))
    assert len(img.lc_rebin_list) == 5

    img.lc_t1t2 = [0.0, 5.0]
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)

    img.lc_binsize = 1.0
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'img_rebin_4'))
    img.slice_time([0.0, 5.0], timezero=100.0)
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)

    # Atomic file.setter: failed reload preserves live files, event tables, caches, and rebin
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'img_rebin_5'))
    old_src_evt_bytes = _read_bytes(img.src_evtfile)
    old_rebin = img.lc_rebin_list.copy()

    xselect_state['fail'] = True
    with pytest.raises(RuntimeError, match='xselect failed'):
        img.file = str(evt2)

    assert img.file == str(evt1.resolve())
    assert _read_bytes(img.src_evtfile) == old_src_evt_bytes
    assert np.array_equal(img.lc_rebin_list, old_rebin)

    # Successful file reload updates and clears rebin
    xselect_state['fail'] = False
    xselect_state['src_times'] = src_times[:16]
    xselect_state['src_pis'] = src_pis[:16]
    img.file = str(evt2)
    assert img.file == str(evt2.resolve())
    assert len(img.src_event) == 16
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)


def test_swift_lc_factor_roundtrip_corr_reuse_and_atomic_errors(tmp_path, monkeypatch):
    """Verify Swift reuses src.corr on round-trips and guards bad CORRFACT."""

    t0 = 7.5e8
    evt = tmp_path / 'xrt.evt'
    evt2 = tmp_path / 'xrt2.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att1 = tmp_path / 'att1.fits'
    att2 = tmp_path / 'att2.fits'
    xhd1 = tmp_path / 'xhd1.fits'
    xhd2 = tmp_path / 'xhd2.fits'
    for path in (reg, bkg, att1, att2, xhd1, xhd2):
        path.write_text('dummy\n')

    src_times = t0 + np.linspace(0.2, 9.8, 40)
    bkg_times = t0 + np.linspace(0.5, 9.5, 20)
    _write_img_evt_fits(evt, src_times, np.full(40, 100), [[t0, t0 + 10.0]], tstart=t0)
    _write_img_evt_fits(evt2, src_times[:20], np.full(20, 100), [[t0, t0 + 10.0]], tstart=t0)
    xselect_state = _install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    corr_state = {'calls': 0, 'factors': [1.0, 2.0]}

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corr_state['calls'] += 1
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            _write_corr_fits(corrfile, [t0, t0 + 5.0], corr_state['factors'])

        return '', ''

    monkeypatch.setattr(swiftImage, '_run_commands', fake_run_commands)

    img = swiftImage(str(evt), str(reg), str(bkg), str(att1), str(xhd1), 'pc')
    img.filter_time(timezero=t0)
    img.lc_t1t2 = [0.0, 10.0]
    img.lc_binsize = 1.0

    exps_1 = img.lc_exps
    assert corr_state['calls'] == 1
    assert len(exps_1) == 10
    assert len(img.lc_factor) == 10
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'sw_rebin_1'))
    assert hasattr(img, 'lc_rebin_list')
    corr_path = tmp_path / 'pc_curve' / 'src.corr'
    assert corr_path.exists()

    # Grid round-trip 1 -> 2 -> 1 without reading lc_exps at 2 must NOT lose lc_factor or rerun xrtlccorr
    img.lc_binsize = 2.0
    assert not hasattr(img, 'lc_factor')
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)
    assert corr_path.exists()

    img.lc_binsize = 1.0
    assert not hasattr(img, 'lc_factor')
    exps_roundtrip = img.lc_exps
    assert corr_state['calls'] == 1
    assert len(exps_roundtrip) == 10
    assert hasattr(img, 'lc_factor')
    assert len(img.lc_factor) == 10

    # Grid change 1 -> 2 and read -> len(lc_factor) == 5, still 1 xrtlccorr call
    img.lc_binsize = 2.0
    assert len(img.lc_exps) == 5
    assert len(img.lc_factor) == 5
    assert corr_state['calls'] == 1

    # filter_time clears lc_factor & rebin while preserving src.corr (0 extra xrtlccorr calls)
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'sw_rebin_2'))
    img.filter_time([0.0, 8.0], timezero=t0)
    assert corr_path.exists()
    assert not hasattr(img, 'lc_factor')
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)
    img.lc_t1t2 = None
    assert len(img.lc_exps) == 4
    assert len(img.lc_factor) == 4
    assert corr_state['calls'] == 1

    # Failed file.setter must preserve src.corr on disk and valid lc_factor in memory
    old_corr_bytes = corr_path.read_bytes()
    orig_xselect = swiftImage._run_xselect
    monkeypatch.setattr(
        swiftImage,
        '_run_xselect',
        staticmethod(lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('boom'))),
    )
    with pytest.raises(RuntimeError, match='boom'):
        img.file = str(evt2)
    assert img.file == str(evt.resolve())
    assert corr_path.exists()
    assert corr_path.read_bytes() == old_corr_bytes
    assert hasattr(img, 'lc_factor')
    assert len(img.lc_factor) == 4
    monkeypatch.setattr(swiftImage, '_run_xselect', orig_xselect)

    # attfile change removes src.corr, clears lc_factor & rebin, and triggers a second xrtlccorr
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'sw_rebin_3'))
    corr_state['factors'] = [2.0, 2.0]
    img.attfile = str(att2)
    assert not corr_path.exists()
    assert not hasattr(img, 'lc_factor')
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)
    assert np.allclose(img.lc_exps, 1.0)
    assert corr_state['calls'] == 2

    # Negative CORRFACT must raise ValueError and leave NO invalid lc_factor on the instance
    corr_state['factors'] = [1.0, -0.5]
    img.xhdfile = str(xhd2)
    assert not hasattr(img, 'lc_factor')
    with pytest.raises(ValueError, match='non-positive or non-finite'):
        _ = img.lc_exps
    assert not hasattr(img, 'lc_factor')
    assert corr_state['calls'] == 3
    assert len(xselect_state['calls']) == 1


def test_swift_attfile_xhdfile_setter_rolls_back_on_corr_removal_failure(tmp_path, monkeypatch):
    """Verify Swift attfile/xhdfile setters roll back cleanly if corr removal fails."""

    t0 = 7.5e8
    evt = tmp_path / 'xrt_perm.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att1 = tmp_path / 'att1.fits'
    att2 = tmp_path / 'att2.fits'
    xhd1 = tmp_path / 'xhd1.fits'
    xhd2 = tmp_path / 'xhd2.fits'
    for path in (reg, bkg, att1, att2, xhd1, xhd2):
        path.write_text('dummy\n')

    src_times = t0 + np.linspace(0.2, 9.8, 40)
    bkg_times = t0 + np.linspace(0.5, 9.5, 20)
    _write_img_evt_fits(evt, src_times, np.full(40, 100), [[t0, t0 + 10.0]], tstart=t0)
    _install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            outfile = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            instrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('outinstrfile='))
            _write_corr_fits(corrfile, [t0, t0 + 5.0], [1.0, 2.0])
            with open(outfile, 'w') as fh:
                fh.write('corr lc')
            with open(instrfile, 'w') as fh:
                fh.write('instr img')

        return '', ''

    monkeypatch.setattr(swiftImage, '_run_commands', fake_run_commands)

    img = swiftImage(str(evt), str(reg), str(bkg), str(att1), str(xhd1), 'pc')
    img.filter_time(timezero=t0)
    img.lc_t1t2 = [0.0, 10.0]
    img.lc_binsize = 2.0
    old_exps = img.lc_exps
    old_factor = img.lc_factor.copy()
    img.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'sw_perm_rebin'))
    old_rebin = img.lc_rebin_list.copy()

    curve_dir = tmp_path / 'pc_curve'
    corr_files = [curve_dir / name for name in ('src.corr', 'src_corr.lc', 'src_srawinstr.img')]
    old_bytes = {path: path.read_bytes() for path in corr_files}

    # Fail midway through removal (2nd file): all 3 corr files, paths, and caches must roll back
    orig_replace = os.replace

    def fail_second_replace(src, dst):

        if os.path.basename(src) == 'src_corr.lc':
            raise PermissionError('cannot move src_corr.lc')

        return orig_replace(src, dst)

    monkeypatch.setattr(os, 'replace', fail_second_replace)
    with pytest.raises(PermissionError):
        img.attfile = str(att2)
    with pytest.raises(PermissionError):
        img.xhdfile = str(xhd2)
    monkeypatch.setattr(os, 'replace', orig_replace)

    assert img.attfile == str(att1.resolve())
    assert img.xhdfile == str(xhd1.resolve())
    for path, content in old_bytes.items():
        assert path.exists()
        assert path.read_bytes() == content
    assert [name for name in os.listdir(curve_dir) if '.bak_' in name] == []
    assert img.lc_exps is old_exps
    assert np.array_equal(img.lc_factor, old_factor)
    assert np.array_equal(img.lc_rebin_list, old_rebin)

    # Real read-only pc_curve directory also preserves old paths, corr files, and caches
    os.chmod(curve_dir, 0o555)
    try:
        with pytest.raises(PermissionError):
            img.attfile = str(att2)
        with pytest.raises(PermissionError):
            img.xhdfile = str(xhd2)
    finally:
        os.chmod(curve_dir, 0o755)

    assert img.attfile == str(att1.resolve())
    assert img.xhdfile == str(xhd1.resolve())
    for path, content in old_bytes.items():
        assert path.exists()
        assert path.read_bytes() == content
    assert img.lc_exps is old_exps
    assert np.array_equal(img.lc_factor, old_factor)
    assert np.array_equal(img.lc_rebin_list, old_rebin)

    # Succeeding update removes all 3 corr products and clears caches/factor/rebin
    img.attfile = str(att2)
    assert img.attfile == str(att2.resolve())
    for path in corr_files:
        assert not path.exists()
    assert not hasattr(img, 'lc_factor')
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(img, field.name)


def test_batpipe_ensure_curve_same_param_reextract_roundtrip_and_atomic_failures(
    tmp_path, monkeypatch
):
    """Verify BAT single reuse, forced re-extract, round-trip, and atomic rollback."""

    mode = {'kind': 'scale', 'scale': 1.0}

    def write_lc(pipe, out, call_idx):

        t0 = pipe.timezero
        n = round((pipe.lc_t1t2[1] - pipe.lc_t1t2[0]) / pipe.lc_binsize)
        times = t0 + pipe.lc_t1t2[0] + np.arange(n, dtype=float) * pipe.lc_binsize
        if mode['kind'] == 'scale':
            rates = np.full(n, mode['scale'], dtype=float)
            errs = np.full(n, 0.1, dtype=float)
            _write_bat_rate_fits(out, times, rates, errs, timedel=pipe.lc_binsize)
        elif mode['kind'] == 'negative':
            rates = np.full(n, -1.5, dtype=float)
            errs = np.full(n, 0.2, dtype=float)
            _write_bat_rate_fits(out, times, rates, errs, timedel=pipe.lc_binsize)
        elif mode['kind'] == 'inf':
            rates = np.full(n, 1.0, dtype=float)
            rates[0] = np.inf
            errs = np.full(n, 0.1, dtype=float)
            _write_bat_rate_fits(out, times, rates, errs, timedel=pipe.lc_binsize)
        elif mode['kind'] == 'empty':
            _write_bat_rate_fits(out, [], [], [], timedel=pipe.lc_binsize)
        elif mode['kind'] == 'overlap':
            bad_times = np.array([t0, t0 + 0.1, t0 + 0.05], dtype=float)
            _write_bat_rate_fits(
                out, bad_times, np.ones(3), np.full(3, 0.1), timedel=pipe.lc_binsize
            )
        elif mode['kind'] == 'cmd_fail':
            raise RuntimeError('batbinevt crashed')

    pipe, state = _make_bat_pipe(tmp_path, monkeypatch, write_lc)
    pipe.lc_t1t2 = [0.0, 10.0]
    pipe.lc_binsize = 1.0

    # First extraction failure leaves no grb.lc and no partial attributes
    mode['kind'] = 'cmd_fail'
    with pytest.raises(RuntimeError, match='batbinevt crashed'):
        pipe._extract_curve()
    assert not hasattr(pipe, 'lc_time')
    assert not hasattr(pipe, 'lcfile')
    assert not (tmp_path / 'bat_obs' / 'batpipe' / 'grb.lc').exists()

    # Normal sequence: extract_curve -> extract_rebin_curve(std=False) -> calculate_txx(std=False)
    # must run batbinevt ONLY ONCE and use a non-existent candidate path (clobber=NO safe)
    mode['kind'] = 'scale'
    mode['scale'] = 1.0
    state['lc_calls'] = 0
    state['lc_outfiles'].clear()
    state['preexisting_at_call'].clear()

    pipe.extract_curve(savepath=str(tmp_path / 'bat_out_1'), sig=True, std=False)
    assert state['lc_calls'] == 1
    assert state['preexisting_at_call'][0] is False
    assert state['lc_outfiles'][0] != pipe.lcfile
    assert os.path.exists(pipe.lcfile)
    assert np.sum(pipe.lc_net_cts) == pytest.approx(10.0)
    gs_initial = pipe.lc_gs

    pipe.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'bat_out_1'), std=False)
    assert state['lc_calls'] == 1
    assert np.sum(pipe.lc_net_rects) == pytest.approx(10.0)
    assert pipe.lc_gs is gs_initial

    pipe.calculate_txx(savepath=str(tmp_path / 'bat_out_1' / 'dur'), std=False)
    assert state['lc_calls'] == 1
    assert pipe.lc_gs is gs_initial
    assert hasattr(pipe, 'lc_rebin_list')

    # gs_p0 / gs_sigma change updates lc_gs without clearing base curve or rebin
    pipe.gs_p0 = 0.01
    pipe.gs_sigma = 4.0
    assert pipe.lc_gs is not gs_initial
    assert state['lc_calls'] == 1
    assert hasattr(pipe, 'lc_time')
    assert hasattr(pipe, 'lc_rebin_list')

    # Same-parameter forced re-extraction (underlying data 10 -> 20) clears old rebin and old lc_gs
    gs_before_force = pipe.lc_gs
    mode['scale'] = 2.0
    pipe.extract_curve(savepath=str(tmp_path / 'bat_out_2'), sig=False, std=True)
    assert state['lc_calls'] == 2
    assert np.sum(pipe.lc_net_cts) == pytest.approx(20.0)
    for field in fields(RebinCurveResult):
        assert not hasattr(pipe, field.name)
    gs_after_force = pipe.lc_gs
    assert gs_after_force is not gs_before_force
    assert np.sum(gs_after_force.ncts) == pytest.approx(20.0)

    # Failed forced re-extractions (cmd_fail, empty, overlap, inf, os.replace error) preserve old file & state
    pipe.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'bat_out_2'), std=False)
    old_lc_bytes = _read_bytes(pipe.lcfile)
    old_rebin = pipe.lc_rebin_list.copy()

    for fail_kind, exc_type in (
        ('cmd_fail', RuntimeError),
        ('empty', ValueError),
        ('overlap', ValueError),
        ('inf', ValueError),
    ):
        mode['kind'] = fail_kind
        with pytest.raises(exc_type):
            pipe._extract_curve()
        assert _read_bytes(pipe.lcfile) == old_lc_bytes
        assert np.sum(pipe.lc_net_cts) == pytest.approx(20.0)
        assert np.array_equal(pipe.lc_rebin_list, old_rebin)
        assert pipe.lc_gs is gs_after_force

    # os.replace failure also preserves old grb.lc and memory state
    mode['kind'] = 'scale'
    mode['scale'] = 3.0
    orig_replace = os.replace

    def fail_replace(src, dst):

        if os.path.basename(dst) == 'grb.lc':
            raise OSError('replace failed')

        return orig_replace(src, dst)

    monkeypatch.setattr(os, 'replace', fail_replace)
    with pytest.raises(OSError, match='replace failed'):
        pipe._extract_curve()
    monkeypatch.setattr(os, 'replace', orig_replace)
    assert _read_bytes(pipe.lcfile) == old_lc_bytes
    assert np.sum(pipe.lc_net_cts) == pytest.approx(20.0)
    assert np.array_equal(pipe.lc_rebin_list, old_rebin)

    # No leftover temp directories under batpipe/
    leftovers = [
        name for name in os.listdir(pipe.general_savepath) if name.startswith('.heapy_lc_')
    ]
    assert leftovers == []

    # New base curve succeeds (negative net rate is valid!), then rebin fails -> keep new base, keep old rebin cleared
    mode['kind'] = 'negative'
    with pytest.raises(ValueError, match='no valid BAT light curve bins'):
        pipe.extract_rebin_curve(
            tranges=[50.0, 60.0], std=True, savepath=str(tmp_path / 'bat_out_neg')
        )
    assert np.allclose(pipe.lc_net_rate, -1.5)
    for field in fields(RebinCurveResult):
        assert not hasattr(pipe, field.name)

    # Parameter round-trip lc_binsize 1 -> 2 -> 1 must NOT hit stale lc_gs object
    mode['kind'] = 'scale'
    mode['scale'] = 1.0
    gs_1 = pipe.lc_gs
    pipe.lc_binsize = 2.0
    for field in fields(BatCurveResult):
        assert not hasattr(pipe, field.name)
    pipe.lc_binsize = 1.0
    gs_roundtrip = pipe.lc_gs
    assert gs_roundtrip is not gs_1


def test_mutable_list_isolation_across_event_image_and_batpipe(tmp_path, monkeypatch):
    """Verify mutable list getters and setters isolate copies across all pipelines."""

    # 1. Event: lc_t1t2, spec_t1t2, time_filter, bs_ignore
    gbm_file = tmp_path / 'gbm_iso.fits'
    _write_gbm_tte(gbm_file, np.linspace(100.0, 110.0, 20), np.ones(20, dtype=np.int16))
    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=100.0)
    tte.bs_deg = 0

    # Unset fallback paths
    tf = tte.time_filter
    tf[0] = -999.0
    assert tte.time_filter[0] == pytest.approx(0.0)

    lc_fb = tte.lc_t1t2
    lc_fb[1] = 999.0
    assert tte.lc_t1t2[1] == pytest.approx(10.0)

    sp_fb = tte.spec_t1t2
    sp_fb[1] = 999.0
    assert tte.spec_t1t2[1] == pytest.approx(10.0)

    # Explicit filter_time fallback path
    ft_in = [1.0, 9.0]
    tte.filter_time(ft_in, timezero=100.0)
    ft_in[0] = -50.0
    assert tte.time_filter == [1.0, 9.0]
    tf2 = tte.time_filter
    tf2[1] = 50.0
    assert tte.time_filter == [1.0, 9.0]
    lc_fb2 = tte.lc_t1t2
    lc_fb2[0] = -50.0
    assert tte.lc_t1t2 == [1.0, 9.0]

    # Explicit lc_t1t2 / spec_t1t2 setters + reset to None
    w_lc = [2.0, 8.0]
    tte.lc_t1t2 = w_lc
    w_lc[1] = 99.0
    assert tte.lc_t1t2 == [2.0, 8.0]
    tte.lc_binsize = 1.0
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'iso_ev'))
    got_lc = tte.lc_t1t2
    got_lc[0] = -10.0
    assert tte.lc_t1t2 == [2.0, 8.0]
    assert hasattr(tte, 'lc_rebin_list')

    w_sp = [2.0, 7.0]
    tte.spec_t1t2 = w_sp
    w_sp[0] = -10.0
    assert tte.spec_t1t2 == [2.0, 7.0]
    got_sp = tte.spec_t1t2
    got_sp[1] = 99.0
    assert tte.spec_t1t2 == [2.0, 7.0]

    # bs_ignore: None, [], flat [t1, t2], nested [[t1, t2], ...], mutating input & returned [0][0]
    assert tte.bs_ignore is None
    tte.bs_ignore = []
    assert tte.bs_ignore == []
    empty_out = tte.bs_ignore
    empty_out.append([1.0, 2.0])
    assert tte.bs_ignore == []

    flat_in = [3.0, 4.0]
    tte.bs_ignore = flat_in
    flat_in[0] = -1.0
    assert tte.bs_ignore == [[3.0, 4.0]]

    nested_in = [[3.0, 4.0], [6.0, 7.0]]
    tte.bs_ignore = nested_in
    nested_in[0][0] = -100.0
    nested_in.append([8.0, 9.0])
    assert tte.bs_ignore == [[3.0, 4.0], [6.0, 7.0]]
    tte.extract_rebin_curve(max_bin=1, savepath=str(tmp_path / 'iso_ev_2'))
    got_ign = tte.bs_ignore
    got_ign[0][0] = -200.0
    got_ign.append([8.0, 9.0])
    assert tte.bs_ignore == [[3.0, 4.0], [6.0, 7.0]]
    assert hasattr(tte, 'lc_rebin_list')

    # Reset lc_t1t2 / bs_ignore to None
    tte.lc_t1t2 = None
    assert tte.lc_t1t2 == [1.0, 9.0]
    assert not hasattr(tte, 'lc_rebin_list')
    tte.bs_ignore = None
    assert tte.bs_ignore is None

    # 2. Image: lc_t1t2, time_filter, pi_filter
    evt = tmp_path / 'ep_iso.evt'
    reg = tmp_path / 'src_iso.reg'
    bkg = tmp_path / 'bkg_iso.reg'
    for path in (reg, bkg):
        path.write_text('circle(500,500,20)\n')
    ts = 100.0 + np.linspace(0.2, 9.8, 20)
    pis = np.linspace(10, 200, 20, dtype=np.int16)
    _write_img_evt_fits(evt, ts, pis, [[100.0, 110.0]], tstart=100.0)
    _install_fake_xselect(monkeypatch, epImage, ts, ts)
    img = epImage(str(evt), str(reg), str(bkg))
    img.filter_time(timezero=100.0)

    itf = img.time_filter
    itf[0] = -999.0
    assert img.time_filter[0] == pytest.approx(0.0)
    ilc = img.lc_t1t2
    ilc[1] = 999.0
    assert img.lc_t1t2[1] == pytest.approx(10.0)
    ipf = img.pi_filter
    ipf[0] = -1
    assert img.pi_filter[0] == 10

    in_pi = [20, 180]
    img.filter_pi(in_pi)
    in_pi[1] = 9999
    assert img.pi_filter == [20, 180]
    got_pi = img.pi_filter
    got_pi[0] = 0
    assert img.pi_filter == [20, 180]

    in_tf = [1.0, 9.0]
    img.filter_time(in_tf, timezero=100.0)
    in_tf[0] = -50.0
    assert img.time_filter == [1.0, 9.0]
    assert img.lc_t1t2 == [1.0, 9.0]

    in_lc = [2.0, 8.0]
    img.lc_t1t2 = in_lc
    in_lc[1] = 50.0
    assert img.lc_t1t2 == [2.0, 8.0]
    got_ilc = img.lc_t1t2
    got_ilc[0] = -50.0
    assert img.lc_t1t2 == [2.0, 8.0]

    img.lc_t1t2 = None
    assert img.lc_t1t2 == [1.0, 9.0]

    # 3. batPipe: lc_t1t2, time_filter, energy_filter
    pipe, _ = _make_bat_pipe(
        tmp_path,
        monkeypatch,
        lambda p, out, c: _write_bat_rate_fits(
            out, p.timezero + np.arange(5.0), np.ones(5), np.full(5, 0.1), timedel=1.0
        ),
    )

    btf = pipe.time_filter
    btf[0] = -999.0
    assert pipe.time_filter[0] == pytest.approx(0.0)
    bef = pipe.energy_filter
    bef[1] = 9999.0
    assert pipe.energy_filter == [15, 350]
    blc = pipe.lc_t1t2
    blc[1] = 999.0
    assert pipe.lc_t1t2[1] == pytest.approx(20.0)

    b_tf_in = [1.0, 12.0]
    pipe.filter_time(b_tf_in, timezero=1000.0)
    b_tf_in[0] = -50.0
    assert pipe.time_filter == [1.0, 12.0]
    got_btf = pipe.time_filter
    got_btf[1] = 99.0
    assert pipe.time_filter == [1.0, 12.0]

    b_ef_in = [15.0, 150.0]
    pipe.filter_energy(b_ef_in)
    b_ef_in[1] = 999.0
    assert pipe.energy_filter == [15.0, 150.0]
    got_bef = pipe.energy_filter
    got_bef[0] = 0.0
    assert pipe.energy_filter == [15.0, 150.0]

    b_lc_in = [2.0, 7.0]
    pipe.lc_t1t2 = b_lc_in
    b_lc_in[0] = -50.0
    assert pipe.lc_t1t2 == [2.0, 7.0]
    assert isinstance(pipe._lc_t1t2, list)
    got_blc = pipe.lc_t1t2
    got_blc[1] = 99.0
    assert pipe.lc_t1t2 == [2.0, 7.0]

    pipe.lc_t1t2 = None
    assert pipe.lc_t1t2 == [1.0, 12.0]


def test_legacy_plain_instance_and_pickle_roundtrip():
    """Verify legacy plain-attribute instances read, clear, and pickle cleanly."""

    # Simulate legacy unpickled Image / Event / batPipe objects without any key registry
    legacy_img = object.__new__(swiftImage)
    exp_kw = _make_sample_exposure_rebin_kwargs()
    legacy_img.__dict__.update(exp_kw)
    legacy_img.lc_factor = np.array([1.2, 1.3, 1.4])
    assert np.array_equal(legacy_img.lc_rebin_list, exp_kw['lc_rebin_list'])

    restored_img = pickle.loads(pickle.dumps(legacy_img))
    assert np.array_equal(restored_img.lc_net_rerate, exp_kw['lc_net_rerate'])
    assert np.array_equal(restored_img.lc_factor, legacy_img.lc_factor)

    restored_img.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(restored_img, field.name)
    assert not hasattr(restored_img, 'lc_factor')

    legacy_ev = object.__new__(Event)
    legacy_ev._bs_ignore = [1.0, 2.0]
    legacy_ev.__dict__.update(exp_kw)
    assert legacy_ev.bs_ignore == [1.0, 2.0]
    restored_ev = pickle.loads(pickle.dumps(legacy_ev))
    restored_ev.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(restored_ev, field.name)

    legacy_bat = object.__new__(batPipe)
    bat_kw = _make_sample_bat_kwargs()
    rebin_kw = _make_sample_rebin_kwargs()
    legacy_bat.__dict__.update(bat_kw)
    legacy_bat.__dict__.update(rebin_kw)
    restored_bat = pickle.loads(pickle.dumps(legacy_bat))
    assert np.array_equal(restored_bat.lc_time, bat_kw['lc_time'])
    assert np.array_equal(restored_bat.lc_rebin_list, rebin_kw['lc_rebin_list'])

    restored_bat.lc_binsize = 2.0
    for field in fields(BatCurveResult):
        assert not hasattr(restored_bat, field.name)
    for field in fields(RebinCurveResult):
        assert not hasattr(restored_bat, field.name)
