"""Check BAT processing, light-curve grids and rollback after failure."""

import sys

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.batpipe import batPipe

from ._fits import write_bat_ufevt


def test_batpipe_input_updates_gap_handling_and_caching(tmp_path, monkeypatch):
    """Validate BAT inputs, rebuild on changes and preserve gaps in cached rates."""

    with pytest.raises(ValueError, match='ufevtfile'):
        batPipe()

    obs_dir = tmp_path / 'obs'
    ev_dir = obs_dir / 'event'
    ev_dir.mkdir(parents=True)
    ufevt = ev_dir / 'bat_uf.evt'
    cal1 = obs_dir / 'cal1.fits'
    cal2 = obs_dir / 'cal2.fits'
    mask = obs_dir / 'mask.fits'
    att = obs_dir / 'att.fits'
    aux = obs_dir / 'aux.fits'
    write_bat_ufevt(ufevt)
    for p in (cal1, cal2, mask, att, aux):
        p.write_text('dummy')

    cmd_log = []

    def fake_run_commands(self, commands, **kwargs):

        cmd_log.append(list(commands))
        exe = commands[0]
        if exe == 'batbinevt':
            out = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            if any(c == 'outtype=dpi' for c in commands):
                with open(out, 'w') as fh:
                    fh.write('dpi')
            elif any(c == 'outtype=lc' for c in commands):
                # Write a light curve with a gap between [0.2, 1.0] (relative to trigtime=1010)
                times = np.array([1010.0, 1010.1, 1011.0, 1011.1])
                rates = np.array([0.1, 0.2, 5.0, 0.1])
                errs = np.array([0.05, 0.05, 0.1, 0.05])
                hdu = fits.BinTableHDU.from_columns(
                    [
                        fits.Column(name='TIME', format='D', array=times),
                        fits.Column(name='RATE', format='D', array=rates),
                        fits.Column(name='ERROR', format='D', array=errs),
                    ],
                    name='RATE',
                )
                hdu.header['NGOODPIX'] = 1000
                hdu.header['TIMEPIXR'] = 0.0
                hdu.header['TIMEDEL'] = 0.1
                fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(out, overwrite=True)
        elif exe == 'bathotpix':
            out = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            with open(out, 'w') as fh:
                fh.write('mask')

        return '', ''

    monkeypatch.setattr(batPipe, '_run_commands', fake_run_commands)

    # Pre-create non-empty batpipe dir with leftover file (would crash os.rmdir)
    bp_dir = obs_dir / 'batpipe'
    bp_dir.mkdir()
    (bp_dir / 'stale.tmp').write_text('leftover')

    pipe = batPipe(str(ufevt), str(cal1), str(mask), str(att), str(aux))
    init_calls = len(cmd_log)
    assert init_calls == 4
    assert (bp_dir / 'stale.tmp').read_text() == 'leftover'

    # Updating caldbfile MUST re-run general processing (force=True) without removing unrelated files
    pipe.caldbfile = str(cal2)
    assert len(cmd_log) == init_calls + 4
    assert (bp_dir / 'stale.tmp').read_text() == 'leftover'

    # _extract_curve with gap must insert explicit NaN gap bin [0.2, 1.0] preserving 0.1s real bins
    pipe.lc_t1t2 = [0.0, 1.2]
    pipe.lc_binsize = 0.1
    gs1 = pipe.lc_gs
    gs2 = pipe.lc_gs
    # cached property returns the same ggSignal instance; 4 real + 1 gap bin = 6 edges
    assert gs1 is gs2
    assert len(pipe.lc_bins) == 6
    assert np.allclose(pipe.lc_bins, [0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    assert np.isnan(pipe.lc_net_cts[2])
    assert np.allclose(gs1.gap_int, [[0.2, 1.0]])

    # extract_curve(sig=True, std=True) runs batbinevt once (not twice) and respects gap in rebin
    lc_calls_before = sum(1 for c in cmd_log if c[0] == 'batbinevt' and 'outtype=lc' in c)
    pipe.extract_curve(savepath=str(tmp_path / 'bat_lc'), sig=True, std=True)
    lc_calls_after = sum(1 for c in cmd_log if c[0] == 'batbinevt' and 'outtype=lc' in c)
    assert lc_calls_after == lc_calls_before + 1

    pipe.extract_rebin_curve(min_sigma=1.0, savepath=str(tmp_path / 'bat_rebin'))
    assert np.all(
        (pipe.lc_rebin_list[:, 1] <= 0.2 + 1e-9) | (pipe.lc_rebin_list[:, 0] >= 1.0 - 1e-9)
    )

    # filter_energy must invalidate stale lc_* and rebin attributes
    pipe.filter_energy([15, 50])
    assert not hasattr(pipe, 'lc_time')
    assert not hasattr(pipe, 'lc_rebin_list')
    assert not hasattr(pipe, 'lc_net_rects')


def test_batpipe_subprocess_reports_failure():
    """Propagate a nonzero exit code from a BAT command."""

    pipe = object.__new__(batPipe)
    with pytest.raises(RuntimeError, match='exit code 3'):
        pipe._run_commands([sys.executable, '-c', 'import sys; sys.exit(3)'])


def test_batpipe_rejects_empty_rate_table(tmp_path):
    """Reject an empty RATE extension before committing the light curve."""

    pipe = object.__new__(batPipe)
    pipe._timezero = 1000.0
    pipe._lc_t1t2 = [0.0, 1.0]
    pipe._lc_binsize = 0.1
    pipe.general_savepath = str(tmp_path)

    def fake_empty_lc(std=False, outfile=None):

        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name='TIME', format='D', array=np.array([], dtype=float)),
                fits.Column(name='RATE', format='D', array=np.array([], dtype=float)),
                fits.Column(name='ERROR', format='D', array=np.array([], dtype=float)),
            ],
            name='RATE',
        )
        hdu.header['NGOODPIX'] = 1000
        hdu.header['TIMEPIXR'] = 0.0
        hdu.header['TIMEDEL'] = 0.1
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(outfile or pipe.lcfile, overwrite=True)

    pipe._run_batbinevt_curve = fake_empty_lc
    with pytest.raises(ValueError, match='empty'):
        pipe._extract_curve()


@pytest.mark.parametrize('timepixr,raw_offset', [(0.0, 0.0), (0.5, 0.05)])
def test_batpipe_extract_curve_respects_timepixr(tmp_path, timepixr, raw_offset):
    """Verify batPipe._extract_curve builds exact bin edges from FITS TIMEPIXR."""

    pipe = object.__new__(batPipe)
    pipe._timezero = 1000.0
    pipe._lc_t1t2 = [0.0, 0.3]
    pipe._lc_binsize = 0.1
    pipe.general_savepath = str(tmp_path)

    assert np.isclose(pipe.lc_tstart, 1000.0)
    assert np.isclose(pipe.lc_tstop, 1000.3)

    def fake_batbinevt_curve(std=False, outfile=None):

        times = np.array([1000.0, 1000.1, 1000.2]) + raw_offset
        rates = np.array([10.0, 20.0, 30.0])
        errs = np.array([1.0, 2.0, 3.0])
        cols = [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='RATE', format='D', array=rates),
            fits.Column(name='ERROR', format='D', array=errs),
        ]
        hdu = fits.BinTableHDU.from_columns(cols, name='RATE')
        hdu.header['NGOODPIX'] = 1000
        hdu.header['TIMEPIXR'] = timepixr
        hdu.header['TIMEDEL'] = 0.1
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(outfile or pipe.lcfile, overwrite=True)

    pipe._run_batbinevt_curve = fake_batbinevt_curve
    pipe._extract_curve()

    assert np.allclose(pipe.lc_bins, [0.0, 0.1, 0.2, 0.3])
    assert np.allclose(pipe.lc_bin_list[:, 0], [0.0, 0.1, 0.2])
    assert np.allclose(pipe.lc_bin_list[:, 1], [0.1, 0.2, 0.3])
    assert np.allclose(pipe.lc_time, [0.05, 0.15, 0.25])
    assert np.allclose(pipe.lc_net_cts, [1.0, 2.0, 3.0])


def test_batpipe_subms_ulp_tolerance_and_duplicate_time_guard(tmp_path):
    """Allow sub-ms rounding at high MET and reject duplicate BAT bins."""

    t0 = 755748935.3
    pipe = object.__new__(batPipe)
    pipe._timezero = t0
    pipe._lc_t1t2 = [0.0, 0.005]
    pipe._lc_binsize = 1e-4
    pipe.general_savepath = str(tmp_path)

    def fake_subms_lc(std=False, outfile=None):

        t_met = np.float64(755748935.0) + np.arange(50, dtype=np.float64) * 1e-4
        t_met[10] = np.nextafter(t_met[10], -np.inf)
        rates = np.full(50, 0.2, dtype=float)
        errs = np.full(50, 0.05, dtype=float)
        rates[5] = 0.0
        errs[5] = 0.0
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name='TIME', format='D', array=t_met),
                fits.Column(name='RATE', format='D', array=rates),
                fits.Column(name='ERROR', format='D', array=errs),
            ],
            name='RATE',
        )
        hdu.header['NGOODPIX'] = 1000
        hdu.header['TIMEPIXR'] = 0.0
        hdu.header['TIMEDEL'] = 1e-4
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(outfile or pipe.lcfile, overwrite=True)

    pipe._run_batbinevt_curve = fake_subms_lc
    pipe._extract_curve()
    assert len(pipe.lc_time) == 50
    assert np.all(np.isfinite(pipe.lc_net_rate))
    gs = pipe.lc_gs
    assert np.all(np.isfinite(gs.edges))

    def fake_dup_time_lc(std=False, outfile=None):

        t_met = np.array([t0, t0, t0 + 1e-4], dtype=np.float64)
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name='TIME', format='D', array=t_met),
                fits.Column(name='RATE', format='D', array=np.ones(3)),
                fits.Column(name='ERROR', format='D', array=np.full(3, 0.1)),
            ],
            name='RATE',
        )
        hdu.header['NGOODPIX'] = 1000
        hdu.header['TIMEPIXR'] = 0.0
        hdu.header['TIMEDEL'] = 1e-7
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(outfile or pipe.lcfile, overwrite=True)

    pipe._run_batbinevt_curve = fake_dup_time_lc
    with pytest.raises(ValueError, match='duplicate or non-positive-width'):
        pipe._extract_curve()


def test_batpipe_rebin_tranges_step_private_wrappers_and_immutable_params(tmp_path):
    """Check disjoint BAT time ranges, stepped traces and floating-point bounds."""

    assert not hasattr(batPipe, 'batbinevt_spectrum')
    assert not hasattr(batPipe, 'batdrmgen')

    t0 = 755748935.3
    pipe = object.__new__(batPipe)
    pipe._timezero = t0
    pipe._lc_t1t2 = [-0.3, 0.7]
    pipe._lc_binsize = 0.1
    pipe._energy_filter = [15.0, 350.0]
    pipe.general_savepath = str(tmp_path)

    def fake_highmet_lc(std=False, outfile=None):

        t_met = np.float64(t0) + np.arange(-0.3, 0.7 - 1e-9, 0.1, dtype=np.float64)
        hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name='TIME', format='D', array=t_met),
                fits.Column(name='RATE', format='D', array=np.full(10, 1.0)),
                fits.Column(name='ERROR', format='D', array=np.full(10, 0.1)),
            ],
            name='RATE',
        )
        hdu.header['NGOODPIX'] = 1000
        hdu.header['TIMEPIXR'] = 0.0
        hdu.header['TIMEDEL'] = 0.1
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(outfile or pipe.lcfile, overwrite=True)

    hm_uf = tmp_path / 'hm_uf.evt'
    write_bat_ufevt(hm_uf, tstart=t0 - 1.0, tstop=t0 + 2.0, trigtime=t0)
    pipe._ufevtfile = str(hm_uf)
    pipe._run_batbinevt_curve = fake_highmet_lc
    pipe.extract_rebin_curve(
        tranges=[-0.3, 0.7], max_bin=1, step=True, savepath=str(tmp_path / 'hm_bat')
    )
    assert len(pipe.lc_rebin_list) == 10
    assert len(pipe.lc_retime_step) == 20

    # multi-interval tranges merges each window independently
    pipe.extract_rebin_curve(
        tranges=[[-0.3, 0.0], [0.3, 0.7]], max_bin=1, savepath=str(tmp_path / 'hm_bat_multi')
    )
    assert len(pipe.lc_rebin_list) == 7

    params_before = pipe._lc_params
    pipe._lc_t1t2[1] = 0.5
    assert pipe._lc_params != params_before


def test_batpipe_processing_failure_preserves_files_and_paths(tmp_path, monkeypatch):
    """Restore observation paths and previous products after a mask failure."""

    obs_dir = tmp_path / 'obs_fail'
    ev_dir = obs_dir / 'event'
    ev_dir.mkdir(parents=True)
    ufevt = ev_dir / 'sw_uf.evt'
    cal = ev_dir / 'cal.fits'
    dmask = ev_dir / 'det.mask'
    att1 = ev_dir / 'att1.fits'
    att2 = ev_dir / 'att2.fits'
    write_bat_ufevt(ufevt)
    for path in (cal, dmask, att1, att2):
        path.write_text('dummy')

    bp_dir = obs_dir / 'batpipe'
    bp_dir.mkdir()
    user_note = bp_dir / 'user_results.txt'
    user_note.write_text('keep me')

    calls = []
    fail_maskwt = {'enabled': True}

    def fake_cmds(self, commands):

        calls.append(commands[0])
        if commands[0] == 'batbinevt':
            out = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            with open(out, 'w') as fh:
                fh.write('dpi')
        elif commands[0] == 'bathotpix':
            out = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            with open(out, 'w') as fh:
                fh.write('mask')
        elif commands[0] == 'batmaskwtevt' and fail_maskwt['enabled']:
            raise RuntimeError('batmaskwtevt failed')

        return '', ''

    monkeypatch.setattr(batPipe, '_run_commands', fake_cmds)

    with pytest.raises(RuntimeError, match='batmaskwtevt failed'):
        batPipe(str(ufevt), str(cal), str(dmask), str(att1))

    assert user_note.read_text() == 'keep me'
    assert not (bp_dir / 'grb.dpi').exists()
    assert not (bp_dir / 'grb.mask').exists()

    # retry after failure must re-run all 4 steps instead of skipping
    fail_maskwt['enabled'] = False
    calls.clear()
    pipe = batPipe(str(ufevt), str(cal), str(dmask), str(att1))
    assert calls == ['bateconvert', 'batbinevt', 'bathotpix', 'batmaskwtevt']
    assert user_note.read_text() == 'keep me'

    # failed attfile setter must roll back attfile path, restore valid dpi/mask, and keep user files
    fail_maskwt['enabled'] = True
    with pytest.raises(RuntimeError, match='batmaskwtevt failed'):
        pipe.attfile = str(att2)
    assert pipe.attfile == str(att1.resolve())
    assert (bp_dir / 'grb.dpi').exists() and (bp_dir / 'grb.mask').exists()
    assert user_note.read_text() == 'keep me'

    # failed cross-directory ufevtfile switch must roll back all derived paths so obs A/B never mix
    obs_b = tmp_path / 'obs_b'
    ev_b_dir = obs_b / 'event'
    ev_b_dir.mkdir(parents=True)
    ufevt_b = ev_b_dir / 'sw_b_uf.evt'
    write_bat_ufevt(ufevt_b)
    with pytest.raises(RuntimeError, match='batmaskwtevt failed'):
        pipe.ufevtfile = str(ufevt_b)
    assert pipe.ufevtfile == str(ufevt.resolve())
    assert pipe.general_savepath == str(bp_dir)
    assert pipe.dpifile == str(bp_dir / 'grb.dpi')
    assert pipe.maskfile == str(bp_dir / 'grb.mask')
    assert not (obs_b / 'batpipe' / 'grb.dpi').exists()
    assert not (obs_b / 'batpipe' / 'grb.mask').exists()

    captured_lc_cmds = []

    def capture_lc_cmd(self, commands):

        captured_lc_cmds.append(list(commands))

        return '', ''

    monkeypatch.setattr(batPipe, '_run_commands', capture_lc_cmd)
    pipe.lcfile = pipe.general_savepath + '/grb.lc'
    pipe._run_batbinevt_curve()
    assert len(captured_lc_cmds) == 1
    lc_args = ' '.join(captured_lc_cmds[0])
    assert str(obs_dir) in lc_args
    assert str(obs_b) not in lc_args


def test_batpipe_from_batobs_forwards_download_flag(tmp_path, monkeypatch):
    """Verify batPipe.from_batobs forwards the download keyword to swiftRetrieve."""

    from heapy.data.retrieve import Retrieve, swiftRetrieve

    seen = []

    def fake_from_batobs(cls, obsid, datapath=None, *, download=True):

        seen.append((obsid, datapath, download))

        return Retrieve(
            {
                'obsid': obsid,
                'ufevt': str(tmp_path / 'uf.evt'),
                'caldb': str(tmp_path / 'cal.hk.gz'),
                'detmask': str(tmp_path / 'mask.hk.gz'),
                'att': str(tmp_path / 'att.fits.gz'),
                'aux': str(tmp_path / 'aux.fits.gz'),
            }
        )

    init_args = []

    def fake_init(self, ufevtfile, caldbfile, detmaskfile, attfile, auxfile=None):

        init_args.append((ufevtfile, caldbfile, detmaskfile, attfile, auxfile))

    monkeypatch.setattr(swiftRetrieve, 'from_batobs', classmethod(fake_from_batobs))
    monkeypatch.setattr(batPipe, '__init__', fake_init)

    batPipe.from_batobs('01262165000', datapath=str(tmp_path), download=False)
    assert seen == [('01262165000', str(tmp_path), False)]
    assert len(init_args) == 1
    assert init_args[0][0] == str(tmp_path / 'uf.evt')
