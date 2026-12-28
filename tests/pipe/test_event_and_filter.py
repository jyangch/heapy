"""Regression tests for heapy.pipe.filter and heapy.pipe.event."""

import os
import sys
import types

from astropy import table
from astropy.io import fits
import numpy as np
import plotly.graph_objs as go
import pytest

from heapy.pipe.event import Event, gbmTTE, gecamEVT, gridTTE
from heapy.pipe.filter import Filter
from heapy.util.tools import clear_memoized_property


def _write_gbm_tte(path, times, phas, channels=None, detnam='NAI_00'):

    if channels is None:
        channels = np.arange(8, dtype=np.int16)
    else:
        channels = np.asarray(channels, dtype=np.int16)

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

    primary = fits.PrimaryHDU()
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
    fits.HDUList([primary, ev_hdu]).writeto(tte_path, overwrite=True)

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


def test_filter_copies_input_sandboxes_eval_and_validates_mask():
    """Verify Filter copies caller table, blocks builtins, and rejects non-bool masks."""

    tbl = table.Table({'TIME': [1.0, 2.0, 3.0], 'ENERGY': [5.0, 25.0, 75.0]})
    flt = Filter(tbl)
    tbl['ENERGY'][0] = 999.0
    assert flt._evt['ENERGY'][0] == 5.0

    with pytest.raises((NameError, TypeError, ValueError)):
        flt.eval('__import__("os")')

    with pytest.raises(ValueError, match='boolean'):
        flt.eval('1')

    flt.eval('(ENERGY > 10) & (ENERGY < 50)')
    assert len(flt.evt) == 1
    assert flt.evt['TIME'][0] == 2.0


def test_calc_exposure_handles_missing_dead_time_and_matches_exact_sum(tmp_path):
    """Verify calc_exposure works without DEAD_TIME and matches vectorized dead-time sum."""

    gecam_file = tmp_path / 'gecam.fits'
    _write_gecam_evt(gecam_file, [1.0, 2.0, 3.0], [0, 1, 2], [0, 0, 0])
    gev = gecamEVT(str(gecam_file), det='01', gain_type='HG')
    bins = np.array([[0.0, 2.0], [2.0, 5.0]])
    assert np.allclose(gev.calc_exposure(bins, dead=False), [2.0, 3.0])
    assert np.allclose(gev.calc_exposure(bins, dead=True), [2.0, 3.0])

    # GBM TTE has DEAD_TIME (2.6 us for pha < 127, 10 us for pha == 127)
    gbm_file = tmp_path / 'gbm.fits'
    _write_gbm_tte(gbm_file, [10.0, 10.5, 11.2, 12.0], [1, 2, 1, 2])
    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=10.0)
    # Bin [0, 1) has 2 events -> 5.2e-6 s; bin [1, 2) has 1 event -> 2.6e-6 s
    exps = tte.calc_exposure([[0.0, 1.0], [1.0, 2.0]], dead=True)
    assert np.allclose(exps, [1.0 - 5.2e-6, 1.0 - 2.6e-6], atol=1e-12)


def test_calc_poisson_binsize_exact_one_and_extract_bkg_edge_cases(tmp_path):
    """Verify _calc_poisson_binsize==1, non-truncated spec_binsize, short interval, and >66 slices."""

    prob = 1.0 - np.exp(-1.0)
    assert Event._calc_poisson_binsize(100, 100.0, prob) == pytest.approx(1.0)

    rng = np.random.default_rng(42)
    times = np.sort(rng.uniform(0.0, 10.0, size=2000))
    phas = rng.integers(0, 4, size=2000)
    gbm_file = tmp_path / 'gbm_bkg.fits'
    _write_gbm_tte(gbm_file, times, phas, channels=[0, 1, 2, 3])
    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=0.0)
    tte.bs_deg = 0

    # poisson_binsize=False with spec_binsize=0.064 must not truncate to 0.0
    tte.spec_t1t2 = [0.0, 10.0]
    tte.spec_binsize = 0.064
    phaii, phaii_err = tte._extract_bkg_phaii([[2.0, 4.0]], poisson_binsize=False, show=False)
    assert phaii.shape == (1, 4)
    assert np.all(np.isfinite(phaii)) and np.all(phaii > 0)
    assert np.all(np.isfinite(phaii_err)) and np.all(phaii_err >= 0)

    # 70 slices (> len(Event.colors)==66) with show=True exercises color wrapping
    slices_70 = [[0.1 * i, 0.1 * (i + 1)] for i in range(70)]
    tte.spec_slices = [[1.0, 2.0]]
    shown = {'count': 0}

    orig_show = go.Figure.show
    go.Figure.show = lambda self, *a, **kw: shown.__setitem__('count', shown['count'] + 1)
    try:
        phaii70, _ = tte._extract_bkg_phaii(slices_70, poisson_binsize=True, show=True)
    finally:
        go.Figure.show = orig_show
    assert phaii70.shape == (70, 4)
    assert shown['count'] == 1

    # Short spec_interval < 1.0 must not ZeroDivisionError
    tte.spec_t1t2 = [1.0, 1.6]
    tte.spec_binsize = 0.05
    phaii_short, _ = tte._extract_bkg_phaii([[1.1, 1.5]], poisson_binsize=True, show=False)
    assert phaii_short.shape == (1, 4)

    # Slices outside spec_t1t2 or with left >= right must raise ValueError
    with pytest.raises(ValueError, match='spec_t1t2'):
        tte._extract_bkg_phaii([[0.0, 1.2]], poisson_binsize=True, show=False)
    with pytest.raises(ValueError, match='left < right'):
        tte._extract_bkg_phaii([[1.4, 1.2]], poisson_binsize=True, show=False)


def test_extract_spectrum_decision_3a_deadtime_and_3b_ogip_fits(tmp_path):
    """Verify Decision 3A non-constant deadtime scaling, Decision 3B int32 COUNTS, OGIP headers."""

    rng = np.random.default_rng(7)
    # non-contiguous channel IDs
    channels = np.array([0, 2, 5, 10], dtype=np.int16)

    # Non-constant deadtime: ~2% in background [0, 8] & [12, 20], ~40% during burst [8, 12]
    # True steady background rate in ch=10 is 50 cts/s -> in 4 s burst with 40% deadtime
    # (live time E_src = 2.4 s), expected ch=10 background count is 50 * 2.4 = 120 counts
    # (whereas HEAD without livetime scaling predicts 50 * 0.98 * 4.0 = 196 counts, +63% high!).
    t_bg_l = rng.uniform(100.0, 108.0, size=1600)
    t_bg_r = rng.uniform(112.0, 120.0, size=1600)
    # 60% live fraction during burst; extra burst photons only in ch 0/2/5
    t_burst_bg = rng.uniform(108.0, 112.0, size=480)
    t_burst_sig = rng.uniform(108.0, 112.0, size=3200)

    times = np.concatenate([t_bg_l, t_bg_r, t_burst_bg, t_burst_sig])
    phas = np.concatenate(
        [
            rng.choice(channels, size=len(t_bg_l)),
            rng.choice(channels, size=len(t_bg_r)),
            rng.choice(channels, size=len(t_burst_bg)),
            rng.choice(channels[:3], size=len(t_burst_sig)),
        ]
    )
    order = np.argsort(times)
    times = times[order]
    phas = phas[order]

    # Assign per-event deadtime so background windows have 2% deadtime and burst [108,112] has 40%
    in_burst = (times >= 108.0) & (times < 112.0)
    dtime = np.empty(len(times), dtype=float)
    dtime[~in_burst] = (0.02 * 16.0 / np.count_nonzero(~in_burst)) * 1e6
    dtime[in_burst] = (0.40 * 4.0 / np.count_nonzero(in_burst)) * 1e6

    gbm_file = tmp_path / 'gbm_ogip.fits'
    _write_gbm_tte(gbm_file, times, phas, channels=channels)
    tte = gbmTTE(str(gbm_file))
    tte._event['DEAD_TIME'] = dtime
    tte.filter_time(timezero=100.0)
    tte.bs_deg = 0
    tte.bs_ignore = [[8.0, 12.0]]
    tte.spec_t1t2 = [0.0, 20.0]
    tte.spec_binsize = 0.5
    tte.spec_slices = [[8.0, 12.0]]

    out_dir = tmp_path / 'spec'
    tte.extract_spectrum(savepath=str(out_dir), poisson_binsize=False, show=False)

    src_path = out_dir / 'p8d00_p12d00.src'
    bkg_path = out_dir / 'p8d00_p12d00.bkg'
    assert src_path.exists() and bkg_path.exists()

    with fits.open(src_path) as hdul:
        assert hdul[0].header['HDUCLASS'] == 'OGIP'
        shdr = hdul['SPECTRUM'].header
        sdata = hdul['SPECTRUM'].data
        assert shdr['POISSERR'] is True
        assert shdr['TFORM2'] == 'J'
        assert shdr['HDUCLAS2'] == 'TOTAL'
        assert shdr['HDUCLAS3'] == 'COUNT'
        assert shdr['CHANTYPE'] == 'PHA'
        assert shdr['RESPFILE'] == 'NONE'
        assert 'STAT_ERR' not in shdr
        assert sdata['COUNTS'].dtype.kind in ('i', 'u')
        src_ch10 = int(sdata['COUNTS'][-1])
        src_exp = float(shdr['EXPOSURE'])

    with fits.open(bkg_path) as hdul:
        bhdr = hdul['SPECTRUM'].header
        bdata = hdul['SPECTRUM'].data
        assert bhdr['POISSERR'] is False
        assert bhdr['TFORM2'] == 'E'
        assert bhdr['HDUCLAS2'] == 'BKG'
        assert bhdr['HDUCLAS3'] == 'COUNT'
        # OGIP forbids a STAT_ERR header keyword alongside the STAT_ERR table column
        assert 'STAT_ERR' not in bhdr
        assert 'STAT_ERR' in bdata.names
        bkg_ch10 = float(bdata['COUNTS'][-1])
        bkg_exp = float(bhdr['EXPOSURE'])

    # Decision 3A: burst slice exposure is ~2.4 s (40% deadtime); pure-background channel 10
    # matches true live-time expectation (~120 counts), never the unscaled ~196 counts!
    assert bkg_exp == pytest.approx(src_exp, rel=1e-9)
    assert src_exp == pytest.approx(2.4, abs=0.05)
    assert bkg_ch10 == pytest.approx(120.0, rel=0.15)
    assert abs(bkg_ch10 - src_ch10) < 35.0


def test_event_slice_time_clears_filter_info_and_lc_bins_small_binsize(tmp_path):
    """Verify slice_time resets zombie _filter_info and lc_bins handles microsecond binsize."""

    gbm_file = tmp_path / 'gbm_slice.fits'
    _write_gbm_tte(gbm_file, np.linspace(100.0, 110.0, 101), np.zeros(101, dtype=np.int16))
    tte = gbmTTE(str(gbm_file))
    tte.filter_time([0.0, 5.0], timezero=100.0)
    tte.slice_time([2.0, 8.0], timezero=100.0)

    assert tte.filter_info['time'] is None
    tte.filter_energy([0.0, 1000.0])
    # Must still include events up to 108.0 (not truncated back to 105.0 by stale filter_info)
    assert np.max(tte.ts) > 7.5

    tte.lc_t1t2 = [2.0, 2.000010]
    tte.lc_binsize = 1e-6
    assert len(tte.lc_bins) == 11


def test_subclasses_single_file_no_dedupe_grid_clamp_and_gecam_validation(tmp_path, monkeypatch):
    """Verify single-file photon preservation, gridTTE energy clamp/gti, gecamEVT setters, from_utc."""

    # 1. Single-file gbmTTE must NOT drop two real photons with identical (TIME, PHA)
    dup_file = tmp_path / 'gbm_dup.fits'
    _write_gbm_tte(dup_file, [10.0, 10.0, 11.0], [1, 1, 2])
    tte = gbmTTE(str(dup_file))
    assert len(tte.event) == 3

    # 2. gridTTE: energy < E_MIN[0] must map to ch[0] (not ch[-1]), gti safe when None, rsp len checked
    grid_tte = tmp_path / 'grid.fits'
    grid_rsp = tmp_path / 'grid.rsp'
    _write_grid_tte_and_rsp(grid_tte, grid_rsp, [1.0, 2.0, 3.0], [5.0, 25.0, 95.0])
    g = gridTTE(str(grid_tte), str(grid_rsp), det='0')
    assert list(g.event['PI']) == [0, 0, 3]
    assert g.gti.shape == (0, 2)

    with pytest.raises(ValueError, match='rspfile'):
        gridTTE([str(grid_tte), str(grid_tte)], [str(grid_rsp)], det='0')

    # 3. gecamEVT: validate gain_type in __init__, and det/gain_type setters re-read data
    gecam_file = tmp_path / 'gecam_val.fits'
    _write_gecam_evt(gecam_file, [10.0, 20.0], [0, 1], [0, 1])
    with pytest.raises(ValueError, match='gain'):
        gecamEVT(str(gecam_file), det='01', gain_type='INVALID')

    gev = gecamEVT(str(gecam_file), det='01', gain_type='HG')
    assert len(gev.event) == 1 and gev.event['TIME'][0] == 10.0
    gev.gain_type = 'LG'
    assert len(gev.event) == 1 and gev.event['TIME'][0] == 20.0
    gev.det = '02'
    assert gev.event['TIME'][0] == 21.0

    # 4. gbmTTE.from_utc forwards dets=[det] and datapath, and filters [None]
    calls = {}

    class DummyRtv:
        def __init__(self, rtv_res):

            self.rtv_res = rtv_res

    def fake_from_utc(cls, utc, t1, t2, datapath=None, dets=None, **kw):

        calls['datapath'] = datapath
        calls['dets'] = dets
        return DummyRtv({'tte': {'n0': [None]}, 'poshist': [None]})

    monkeypatch.setattr('heapy.pipe.event.gbmRetrieve.from_utc', classmethod(fake_from_utc))
    with pytest.raises(FileNotFoundError, match='tte'):
        gbmTTE.from_utc('2021-01-01T00:00:00', 'n0', datapath='/tmp/custom')
    assert calls['datapath'] == '/tmp/custom'
    assert calls['dets'] == ['n0']


def test_filter_masked_column_and_event_validation_guards(tmp_path):
    """Verify Filter treats masked rows as False and Event validates CHANTYPE, EBOUNDS, and slices."""

    masked_col = table.MaskedColumn([1.0, 2.0, -999.0], mask=[False, False, True], name='ENERGY')
    tbl_masked = table.Table([table.Column([10.0, 20.0, 30.0], name='TIME'), masked_col])
    flt_masked = Filter(tbl_masked)
    flt_masked.eval('ENERGY < 5.0')
    assert list(flt_masked.evt['TIME']) == [10.0, 20.0]

    times_40 = np.linspace(0.005, 39.995, 4000)
    phas_40 = np.zeros(4000, dtype=np.int16)
    gbm_file = tmp_path / 'gbm_guards.fits'
    _write_gbm_tte(gbm_file, times_40, phas_40, channels=[0, 1])

    base_ev = Event(str(gbm_file))
    assert base_ev.chantype == 'PHA'
    pha_hdu = base_ev._build_pha_fits(np.array([1, 2]), None, 1.0, 0.0, 1.0, 't.src', poisson=True)
    assert pha_hdu['SPECTRUM'].header['CHANTYPE'] == 'PHA'
    with pytest.raises(ValueError, match='not present'):
        base_ev._ch_to_energy([1], [0, 2], [10.0, 30.0], [20.0, 40.0])
    with pytest.raises(ValueError, match='out of EBOUNDS'):
        base_ev._ch_to_energy([5], [0, 2], [10.0, 30.0], [20.0, 40.0])
    with pytest.raises(ValueError, match='spec_slices'):
        base_ev.spec_slices = []
    with pytest.raises(ValueError, match='timezero'):
        base_ev.filter_time(timezero=True)
    with pytest.raises(ValueError, match='t1t2'):
        base_ev.filter_time([np.nan, 5.0], timezero=0.0)


def test_event_src_phaii_out_of_window_subms_names_and_deadtime_additivity(tmp_path):
    """Verify full-table src counts, sub-10 ms unique slice names, and deadtime additivity."""

    times_40 = np.linspace(0.005, 39.995, 4000)
    phas_40 = np.zeros(4000, dtype=np.int16)
    gbm_file = tmp_path / 'gbm_src.fits'
    _write_gbm_tte(gbm_file, times_40, phas_40, channels=[0, 1])

    tte = gbmTTE(str(gbm_file))
    tte.filter_time(timezero=np.float64(0.0))
    tte.spec_t1t2 = [0.0, 20.0]
    tte.spec_slices = [[15.0, 35.0]]
    phaii = tte._extract_src_phaii([[15.0, 35.0]])
    assert int(np.sum(phaii)) == 2000

    # sub-10 ms slices get unique filenames without overwriting
    tte.spec_slices = [[0.000, 0.002], [0.002, 0.004]]
    sub_dir = tmp_path / 'sub_ms'
    tte.extract_src_phaii(savepath=str(sub_dir))
    assert (sub_dir / 'p0d000_p0d002.src').exists()
    assert (sub_dir / 'p0d002_p0d004.src').exists()

    # microsecond deadtime clip prevents negative exposure; invalid shape raises
    tte_us = gbmTTE(str(gbm_file))
    tte_us._event = table.Table(
        {
            'TIME': np.array([0.0, 3e-6, 6e-6], dtype=float),
            'PHA': np.array([10, 20, 127], dtype=int),
            'DEAD_TIME': np.array([2.6, 2.6, 10.0], dtype=float),
        }
    )
    tte_us._timezero = 0.0
    clear_memoized_property(tte_us)
    exp_us = tte_us.calc_exposure([[0.0, 10e-6]], dead=True)
    assert exp_us[0] == pytest.approx(0.8e-6, abs=1e-12)
    with pytest.raises(ValueError, match='shape'):
        tte_us.calc_exposure([0.0, 1.0, 2.0])

    # left-boundary deadtime bleed-in maintains strict additivity across split bins
    ev_add = object.__new__(Event)
    ev_add._event = table.Table(
        {
            'TIME': np.array([9.0e-6], dtype=float),
            'PHA': np.array([127], dtype=int),
            'DEAD_TIME': np.array([10.0], dtype=float),
        }
    )
    ev_add._timezero = 0.0
    exps_split = ev_add.calc_exposure([[0.0, 10.0e-6], [10.0e-6, 20.0e-6]], dead=True)
    exp_whole = ev_add.calc_exposure([[0.0, 20.0e-6]], dead=True)
    assert np.allclose(exps_split, [9.0e-6, 1.0e-6], atol=1e-12)
    assert float(np.sum(exps_split)) == pytest.approx(float(exp_whole[0]), abs=1e-12)

    ev_dense = object.__new__(Event)
    t_ev = np.arange(0.0, 300.0e-6, 3.0e-6)
    ev_dense._event = table.Table(
        {'TIME': t_ev, 'PHA': np.zeros(len(t_ev), dtype=int), 'DEAD_TIME': np.full(len(t_ev), 2.6)}
    )
    ev_dense._timezero = 0.0
    fine_edges = np.arange(0.0, 300.0e-6 + 1e-12, 2.0e-6)
    fine_bins = np.column_stack((fine_edges[:-1], fine_edges[1:]))
    assert float(np.sum(ev_dense.calc_exposure(fine_bins, dead=True))) == pytest.approx(
        float(ev_dense.calc_exposure([[0.0, 300.0e-6]], dead=True)[0]), abs=1e-12
    )


def test_gbm_extract_response_relative_paths_and_grid_paired_from_utc(tmp_path, monkeypatch):
    """Verify gbmTTE resolves relative paths before chdir and gridTTE pairs tte/rsp jointly."""

    gbm_file = tmp_path / 'gbm_rel.fits'
    _write_gbm_tte(gbm_file, np.linspace(0.005, 39.995, 4000), np.zeros(4000, dtype=np.int16))
    pos_path = tmp_path / 'rel_pos.fit'
    pos_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name='SCLK_UTC', format='D', array=np.array([-10.0, 100.0]))], name='GLASTPOS'
    )
    fits.HDUList([fits.PrimaryHDU(), pos_hdu]).writeto(pos_path, overwrite=True)

    seen_drm = {}

    class FakeDRMGenTTE:
        def __init__(self, tte_file, time, poshist, T0, mat_type, occult):

            assert os.path.exists(tte_file)
            assert os.path.exists(poshist)
            seen_drm['tte_file'] = tte_file
            seen_drm['poshist'] = poshist

        def to_fits(self, ra, dec, filename, overwrite=True):

            with open(f'{filename}_n0.rsp', 'w') as fh:
                fh.write('rsp')

    fake_pkg = types.ModuleType('gbm_drm_gen')
    fake_mod = types.ModuleType('gbm_drm_gen.drmgen_tte')
    fake_mod.DRMGenTTE = FakeDRMGenTTE
    monkeypatch.setitem(sys.modules, 'gbm_drm_gen', fake_pkg)
    monkeypatch.setitem(sys.modules, 'gbm_drm_gen.drmgen_tte', fake_mod)

    monkeypatch.chdir(tmp_path)
    tte_rel = gbmTTE('gbm_rel.fits')
    tte_rel.filter_time([5.0, 15.0], timezero=0.0)
    n_filtered = len(tte_rel.event)
    tte_rel.posfile = 'rel_pos.fit'
    assert len(tte_rel.event) == n_filtered
    tte_rel.spec_slices = [[6.0, 10.0]]
    tte_rel.extract_response(ra=80.0, dec=25.0, savepath='./rsp_out')
    assert (tmp_path / 'rsp_out' / 'p6d00_p10d00.rsp').exists()
    assert os.path.isabs(seen_drm['tte_file']) and os.path.isabs(seen_drm['poshist'])

    g_tte_2 = tmp_path / 'g2.fits'
    g_rsp_2 = tmp_path / 'g2.rsp'
    _write_grid_tte_and_rsp(g_tte_2, g_rsp_2, [1.0, 2.0], [25.0, 50.0])

    class FakeGridRtv:
        def __init__(self):

            self.rtv_res = {'tte': [None, str(g_tte_2)], 'rsp': [str(g_rsp_2), None]}

    monkeypatch.setattr(
        'heapy.pipe.event.gridRetrieve.from_utc', classmethod(lambda cls, **kw: FakeGridRtv())
    )
    with pytest.raises(FileNotFoundError, match='paired'):
        gridTTE.from_utc('2021-01-01T00:00:00', det='0')


def test_event_chantype_column_selection_and_atomic_filter_rollback(tmp_path):
    """Verify Event honors CHANTYPE when PHA and PI both exist and preserves state on filter error."""

    evt_path = tmp_path / 'dual_ch.fits'
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.array([1.0, 2.0, 3.0, 4.0])),
            fits.Column(name='PHA', format='I', array=np.array([0, 0, 1, 1], dtype=np.int16)),
            fits.Column(name='PI', format='I', array=np.array([1, 1, 2, 1], dtype=np.int16)),
        ],
        name='EVENTS',
    )
    ev_hdu.header['CHANTYPE'] = 'PI'
    eb_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.array([0, 1, 2], dtype=np.int16)),
            fits.Column(
                name='E_MIN', format='E', array=np.array([1.0, 2.0, 3.0], dtype=np.float32)
            ),
            fits.Column(
                name='E_MAX', format='E', array=np.array([2.0, 3.0, 4.0], dtype=np.float32)
            ),
        ],
        name='EBOUNDS',
    )
    eb_hdu.header['CHANTYPE'] = 'PI'
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([0.0])),
            fits.Column(name='STOP', format='D', array=np.array([5.0])),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), ev_hdu, eb_hdu, gti_hdu]).writeto(evt_path, overwrite=True)

    ev = Event(str(evt_path))
    assert ev.chantype == 'PI'
    assert np.array_equal(ev._pha, [1, 1, 2, 1])
    assert np.array_equal(ev.pha, [1, 1, 2, 1])

    out_dir = tmp_path / 'dual_spec'
    ev.spec_slices = [[0.0, 4.0]]
    ev.extract_src_phaii(savepath=str(out_dir))
    with fits.open(out_dir / 'p0d00_p4d00.src') as hdu:
        assert hdu['SPECTRUM'].header['CHANTYPE'] == 'PI'
        assert np.array_equal(hdu['SPECTRUM'].data['COUNTS'], [0, 3, 1])

    # failed filter must not corrupt previously applied filter state or rows
    ev.filter('PHA == 0')
    assert len(ev.event) == 2
    with pytest.raises(ValueError):
        ev.filter('PHA')
    assert len(ev.event) == 2
    assert ev.filter_info['tag'] == 'PHA == 0'
    ev.filter_time([0.0, 2.0], timezero=1.0)
    assert len(ev.event) == 2

    # subclass declaring chantype='PI' must raise KeyError when PI column is absent
    pha_only_path = tmp_path / 'pha_only.fits'
    pha_ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.array([1.0, 2.0])),
            fits.Column(name='PHA', format='I', array=np.array([0, 1], dtype=np.int16)),
        ],
        name='EVENTS',
    )
    pha_ev_hdu.header['CHANTYPE'] = 'PI'
    fits.HDUList([fits.PrimaryHDU(), pha_ev_hdu, eb_hdu, gti_hdu]).writeto(
        pha_only_path, overwrite=True
    )

    ev_base_fallback = Event(str(pha_only_path))
    assert ev_base_fallback.chantype == 'PHA'
    assert np.array_equal(ev_base_fallback.pha, [0, 1])

    class StrictPIEvent(Event):
        @property
        def chantype(self):

            return 'PI'

    ev_strict = StrictPIEvent(str(pha_only_path))
    with pytest.raises(KeyError, match='PI'):
        _ = ev_strict._pha
    with pytest.raises(KeyError, match='PI'):
        ev_strict.extract_src_phaii(savepath=str(tmp_path / 'strict_out'))
