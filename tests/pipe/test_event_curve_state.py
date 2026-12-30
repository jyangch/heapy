"""Verify event reloads, background fits and light-curve invalidation."""

from dataclasses import fields

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.event import Event, gbmTTE, gecamEVT, gridgroundTTE, gridTTE
from heapy.pipe.pipe_util import ExposureRebinCurveResult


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


def test_event_time_and_background_ranges_are_independent_copies(tmp_path):
    """Isolate input and output lists, including nested background exclusions."""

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
