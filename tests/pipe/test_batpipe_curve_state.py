"""Verify BAT light-curve extraction, reuse and atomic replacement."""

from dataclasses import fields
import os
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.batpipe import BatCurveResult, batPipe
from heapy.pipe.pipe_util import RebinCurveResult

from ._fits import write_bat_ufevt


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
    write_bat_ufevt(ufevt, tstart=tstart, tstop=tstop, trigtime=trigtime)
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
    old_lc_bytes = Path(pipe.lcfile).read_bytes()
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
        assert Path(pipe.lcfile).read_bytes() == old_lc_bytes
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
    assert Path(pipe.lcfile).read_bytes() == old_lc_bytes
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


def test_batpipe_time_and_energy_ranges_are_independent_copies(tmp_path, monkeypatch):
    """Isolate time and energy ranges before and after explicit filtering."""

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
