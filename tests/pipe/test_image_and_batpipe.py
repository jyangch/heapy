"""Regression tests for heapy.pipe.image and heapy.pipe.batpipe."""

import os

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.batpipe import batPipe
import heapy.pipe.image as image_mod
from heapy.pipe.image import Image, epImage, swiftImage


def _write_img_evt_fits(path, times, pis, gtis, tstart=None, xrtvsub=None):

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
    if xrtvsub is not None:
        ev_hdu.header['XRTVSUB'] = xrtvsub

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

    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='CORRFACT', format='D', array=np.asarray(corrfacts, dtype=np.float64)),
        ],
        name='LCCORRFACT',
    )
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _write_bat_ufevt(path, tstart=1000.0, tstop=1100.0, trigtime=1010.0):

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


def test_swift_image_lc_exps_met_alignment_forward_interval_and_cache_invalidation(
    tmp_path, monkeypatch
):
    """Verify swiftImage.lc_exps aligns MET forward-intervals and invalidates on att/xhd change."""

    t0 = 7.5e8
    evt = tmp_path / 'xrt.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att1 = tmp_path / 'att1.fits'
    att2 = tmp_path / 'att2.fits'
    xhd = tmp_path / 'xhd.fits'
    for p in (reg, bkg, att1, att2, xhd):
        p.write_text('circle(500,500,20)\n')

    src_times = t0 + np.linspace(0.5, 39.5, 80)
    bkg_times = t0 + np.linspace(0.5, 39.5, 40)
    _write_img_evt_fits(evt, src_times, np.full(80, 100), [[t0, t0 + 40.0]], tstart=t0)
    _install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    corr_version = {'factors': [1.0, 1.25, 2.0, 4.0]}

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            _write_corr_fits(
                corrfile, t0 + np.array([0.0, 10.0, 20.0, 30.0]), corr_version['factors']
            )
        return '', ''

    monkeypatch.setattr(swiftImage, '_run_commands', fake_run_commands)

    img = swiftImage(str(evt), str(reg), str(bkg), str(att1), str(xhd), 'pc')
    img.filter_time(timezero=t0)
    # Shift bin centers to t0 + [8, 18, 28, 38] (closer to the NEXT knot 10/20/30 than 0/10/20)
    # so nearest-neighbor argmin fails while forward-interval [TIME[N], TIME[N+1]) succeeds!
    img.lc_t1t2 = [3.0, 43.0]
    img.lc_binsize = 10.0

    exps1 = img.lc_exps
    assert np.allclose(exps1, 10.0 / np.array([1.0, 1.25, 2.0, 4.0]))

    # Updating attfile must remove stale src.corr and invalidate cached lc_exps
    corr_version['factors'] = [2.0, 2.0, 2.0, 2.0]
    img.attfile = str(att2)
    exps2 = img.lc_exps
    assert np.allclose(exps2, np.full(4, 5.0))


def test_swift_image_extract_response_mode_quzcif_and_single_extract_spectrum(
    tmp_path, monkeypatch
):
    """Verify swiftImage.extract_response uses PC vs WT quzcif expr and avoids O(N^2) extract_spectrum."""

    # post-2007 epoch selects XRTVSUB=6
    t0 = 7.5e8
    evt = tmp_path / 'xrt_pc.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    fake_rmf = tmp_path / 'swxpc0to12s6.rmf'
    for p in (reg, bkg, att, xhd, fake_rmf):
        p.write_text('dummy\n')

    src_times = t0 + np.linspace(0.5, 29.5, 30)
    _write_img_evt_fits(evt, src_times, np.full(30, 100), [[t0, t0 + 30.0]], tstart=t0, xrtvsub=6)
    _install_fake_xselect(monkeypatch, swiftImage, src_times, src_times)

    with pytest.raises(ValueError, match='mode'):
        swiftImage(str(evt), str(reg), str(bkg), str(att), str(xhd), 'invalid')

    quzcif_exprs = []
    quzcif_return = {'stdout': f'{fake_rmf} 1\n'}

    def fake_run_commands(self, commands, **kwargs):

        cmd = commands[0]
        if cmd == 'xrtexpomap':
            outdir = next(c.split('=', 1)[1] for c in commands if c.startswith('outdir='))
            stem = next(c.split('=', 1)[1] for c in commands if c.startswith('stemout='))
            (tmp_path / 'spec' / 'exposure').mkdir(parents=True, exist_ok=True)
            with open(os.path.join(outdir, f'{stem}_ex.img'), 'w') as fh:
                fh.write('exp')
        elif cmd == 'xrtmkarf':
            outfile = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            with open(outfile, 'w') as fh:
                fh.write('arf')
        elif cmd == 'quzcif':
            expr = next(c for c in commands if c.startswith('expr='))
            quzcif_exprs.append(expr)
            return quzcif_return['stdout'], ''
        return '', ''

    monkeypatch.setattr(swiftImage, '_run_commands', fake_run_commands)

    img = swiftImage(str(evt), str(reg), str(bkg), str(att), str(xhd), 'pc')
    img.filter_time(timezero=t0)
    img.spec_slices = [[0.0, 10.0], [10.0, 20.0]]

    spec_calls = {'n': 0}
    orig_extract_spectrum = swiftImage.extract_spectrum

    def spy_extract_spectrum(self, savepath='./spectrum', std=False):

        spec_calls['n'] += 1
        return orig_extract_spectrum(self, savepath=savepath, std=std)

    monkeypatch.setattr(swiftImage, 'extract_spectrum', spy_extract_spectrum)

    out_dir = tmp_path / 'spec'
    img.extract_response(savepath=str(out_dir))

    assert spec_calls['n'] == 1
    assert len(quzcif_exprs) == 2
    assert all('datamode.eq.photon.and.grade.eq.G0:12' in e for e in quzcif_exprs)
    assert all('XRTVSUB.eq.6' in e for e in quzcif_exprs)

    # Missing RMF from quzcif must raise RuntimeError clearly
    quzcif_return['stdout'] = ''
    with pytest.raises(RuntimeError, match='quzcif'):
        img.extract_response(savepath=str(out_dir))


def test_image_cache_backscale_exps_gti_slice_and_ep_bkregfile_setter(tmp_path, monkeypatch):
    """Verify epImage bkregfile setter, cache clearing, array lc_exps, empty GTI, slice_time, lc_ps."""

    evt = tmp_path / 'ep.evt'
    reg = tmp_path / 'src.reg'
    bkg1 = tmp_path / 'bkg1.reg'
    bkg2 = tmp_path / 'bkg2.reg'
    for p in (reg, bkg1, bkg2):
        p.write_text('circle(500,500,20)\n')

    # pre-existing unrelated file inside curve/ must NOT be wiped by _init_xselect
    keep_dir = tmp_path / 'curve'
    keep_dir.mkdir()
    keep_file = keep_dir / 'keep_me.txt'
    keep_file.write_text('precious')

    # Put a large burst of photons outside [10, 20] at t=0..5 and steady photons inside [10, 20]
    src_times = np.concatenate([np.linspace(100.0, 105.0, 50), np.linspace(110.5, 119.5, 20)])
    bkg_times = np.linspace(100.0, 120.0, 40)
    _write_img_evt_fits(evt, src_times, np.full(len(src_times), 50), [[100.0, 120.0]], tstart=100.0)
    state = _install_fake_xselect(
        monkeypatch, epImage, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0
    )

    img = epImage(str(evt), str(reg), str(bkg1))
    assert keep_file.exists()

    # lc_exps must be an array matching lc_bin_list so lc_mask_exps works
    img.filter_time(timezero=100.0)
    img.lc_t1t2 = [10.0, 20.0]
    img.lc_binsize = 2.0
    assert img.lc_exps.shape == (5,)
    assert img.lc_mask_exps.shape == (5,)
    assert img.backscale in img.lc_ps_params

    # lc_ps must only use photons within lc_t1t2 (not the 50 photons at t=0..5)
    assert len(img.lc_ps.ts) == 20

    # epImage.bkregfile setter must work and clear cached backscale/lc_ps
    state['bkg_bs'] = 2.0
    img.bkregfile = str(bkg2)
    assert img.backscale == pytest.approx(0.5)
    assert img.lc_ps.backscale == pytest.approx(0.5)

    # slice_time must reset _filter_info['time'] and set timezero
    img.filter_time([0.0, 5.0], timezero=100.0)
    img.slice_time([8.0, 20.0], timezero=100.0)
    assert img.filter_info['time'] is None
    img.filter_pi([0, 1000])
    assert len(img.src_ts) == 20

    # Empty GTI must have shape (0, 2), all-False lc_mask, and fail consistently in extract_rebin_curve
    img._gti = img._gti[:0]
    assert img.gti.shape == (0, 2)
    assert img.lc_mask.shape == (len(img.lc_bin_list),)
    assert not np.any(img.lc_mask)
    with pytest.raises(ValueError, match='no light curve bins'):
        img.extract_rebin_curve(min_evt=1, savepath=str(tmp_path / 'empty_gti_rebin'))

    # epImage.extract_response must raise ValueError (not AssertionError) when rmffile is None
    with pytest.raises(ValueError, match='rmffile'):
        img.extract_response(savepath=str(tmp_path / 'spec'))


def test_image_rebin_gti_exps_and_check_pileup_isolation_and_qdp_no(tmp_path, monkeypatch):
    """Verify extract_rebin_curve splits at GTI gaps using lc_exps and check_pileup isolates cwd/NO."""

    t0 = 7.5e8
    evt = tmp_path / 'xrt_gap.evt'
    reg = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    for p in (reg, bkg, att, xhd):
        p.write_text('dummy\n')

    # Two GTIs separated by a 40 s orbital gap: [0, 10] and [50, 60]
    src_times = t0 + np.concatenate([np.linspace(0.2, 9.8, 40), np.linspace(50.2, 59.8, 40)])
    bkg_times = t0 + np.concatenate([np.linspace(0.5, 9.5, 4), np.linspace(50.5, 59.5, 4)])
    _write_img_evt_fits(
        evt,
        src_times,
        np.full(len(src_times), 100),
        [[t0, t0 + 10.0], [t0 + 50.0, t0 + 60.0]],
        tstart=t0,
    )
    _install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0)

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            _write_corr_fits(corrfile, [t0, t0 + 50.0], [2.0, 2.0])
        return '', ''

    monkeypatch.setattr(swiftImage, '_run_commands', fake_run_commands)

    img = swiftImage(str(evt), str(reg), str(bkg), str(att), str(xhd), 'pc')
    img.filter_time(timezero=t0)
    img.lc_t1t2 = [0.0, 60.0]
    img.lc_binsize = 2.0

    img.extract_rebin_curve(min_evt=10, savepath=str(tmp_path / 'out_curve'))
    # No rebinned bin may cross the [10, 50] orbital gap
    assert np.all(
        (img.lc_rebin_list[:, 1] <= 10.0 + 1e-9) | (img.lc_rebin_list[:, 0] >= 50.0 - 1e-9)
    )
    # Accumulated exposure must reflect CORRFACT=2.0 -> half of geometric width
    assert np.allclose(img.lc_reexps, 0.5 * img.lc_rebinsize)
    assert np.allclose(img.lc_net_rerate, img.lc_net_rects / img.lc_reexps)

    # Empty trange inside the orbital gap must raise ValueError
    with pytest.raises(ValueError, match='no light curve bins'):
        img.extract_rebin_curve(
            tranges=[20.0, 40.0], min_evt=5, savepath=str(tmp_path / 'out_curve')
        )

    # check_pileup must run in an isolated temp cwd (never refs/psf_model) and parse QDP NO lines
    assert not hasattr(image_mod, 'docs_path')
    assert os.path.isdir(Image._PSF_MODEL_DIR)
    seen_cwd = {}
    orig_cwd = os.getcwd()

    def fake_run_ximage(commands, cwd=None, **kwargs):

        seen_cwd['cwd'] = cwd
        assert cwd is not None
        assert os.path.abspath(cwd) != os.path.abspath(Image._PSF_MODEL_DIR)
        assert os.path.exists(os.path.join(cwd, 'xrt_psf.cod'))
        wdata = next(c.split(' ', 1)[1] for c in commands if c.startswith('wdata ')) + '.qdp'
        wmodel = next(c.split(' ', 1)[1] for c in commands if c.startswith('wmodel ')) + '.mod'
        with open(wdata, 'w') as fh:
            fh.write('! QDP header\nREAD SERR 1 2 3\n')
            fh.write('1.0 0.5 0.0 0.0 0.4 0.05 0.38 0.2 0.02 0.19\n')
            fh.write('NO NO NO NO NO NO NO NO NO NO\n')
            fh.write('3.0 0.5 0.0 0.0 0.7 0.05 0.68 0.08 0.01 0.07\n')
            fh.write('10.0 1.0 0.0 0.0 0.9 0.03 0.89 0.01 NO 0.01\n')
        with open(wmodel, 'w') as fh:
            fh.write('! model\n0.25 0.01\n')
        return '', ''

    monkeypatch.setattr(swiftImage, '_run_ximage', staticmethod(fake_run_ximage))
    img.check_pileup(show=False)
    assert os.getcwd() == orig_cwd
    assert (tmp_path / 'psf' / 'psf.html').exists()


def test_batpipe_validation_force_setters_rmtree_gaps_and_caching(tmp_path, monkeypatch):
    """Verify batPipe arg validation, force=True setters, non-empty rmtree, gap handling, lc_gs cache."""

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
    _write_bat_ufevt(ufevt)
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


def test_pipe_subprocess_returncode_env_and_batpipe_empty_rate(tmp_path, monkeypatch):
    """Verify non-zero returncode raises RuntimeError, HEADASNOQUERY is local, and empty BAT lc fails."""

    # Real subprocess returning non-zero exit code must raise RuntimeError with local HEADASNOQUERY
    img = object.__new__(swiftImage)
    with pytest.raises(RuntimeError, match='exit code 2'):
        img._run_commands(['python3', '-c', 'import sys; sys.exit(2)'])

    out, _ = img._run_commands(
        ['python3', '-c', 'import os; print(os.environ.get("HEADASNOQUERY", ""))']
    )
    assert out.strip() == '1'

    pipe = object.__new__(batPipe)
    with pytest.raises(RuntimeError, match='exit code 3'):
        pipe._run_commands(['python3', '-c', 'import sys; sys.exit(3)'])

    # Empty RATE table in batPipe._extract_curve must raise ValueError cleanly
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
    """Verify high-MET (~7.56e8 s) sub-ms BAT curves survive ULP rounding and reject duplicate bins."""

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
    """Verify batPipe.extract_rebin_curve supports tranges+step, private wrappers, and ULP bounds."""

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
    _write_bat_ufevt(hm_uf, tstart=t0 - 1.0, tstop=t0 + 2.0, trigtime=t0)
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


def test_ep_image_high_met_gti_boundary_filter_preservation_and_qdp_comments(tmp_path, monkeypatch):
    """Verify high-MET GTI boundaries, bkregfile filter preservation, and inline QDP comments."""

    t0 = 755748935.3
    evt = tmp_path / 'ep_hm.evt'
    reg = tmp_path / 'src_hm.reg'
    bkg1 = tmp_path / 'bkg1_hm.reg'
    bkg2 = tmp_path / 'bkg2_hm.reg'
    for path in (reg, bkg1, bkg2):
        path.write_text('circle(500,500,20)\n')
    src_t = t0 + np.linspace(-0.25, 0.65, 20)
    bkg_t = t0 + np.linspace(-0.25, 0.65, 10)
    _write_img_evt_fits(evt, src_t, np.full(20, 50), [[t0 - 0.3, t0 + 0.7]], tstart=t0 - 0.3)
    _install_fake_xselect(monkeypatch, epImage, src_t, bkg_t)
    img = epImage(str(evt), str(reg), str(bkg1))
    img.filter_time(timezero=np.float64(t0))
    img.filter_pi([10, 100])
    img.lc_t1t2 = [-0.3, 0.7]
    img.lc_binsize = 0.1
    assert np.all(img.lc_mask)
    img.extract_rebin_curve(tranges=[-0.3, -0.2], max_bin=1, savepath=str(tmp_path / 'hm_ep'))
    assert len(img.lc_rebin_list) == 1

    img.bkregfile = str(bkg2)
    assert img.filter_info['pi'] == '(PI >= 10) & (PI <= 100)'
    qdp_rows = epImage._parse_qdp_data(['1.0 2.0 ! inline comment\n', '3.0 NO ! missing\n'])
    assert qdp_rows.shape == (2, 2)
    assert qdp_rows[0, 1] == 2.0 and np.isnan(qdp_rows[1, 1])


def test_batpipe_failure_cleanup_preserves_user_files_and_image_atomic_filter(
    tmp_path, monkeypatch
):
    """Verify BAT cleans up partial outputs on step-4 failure and Image preserves filter on error."""

    obs_dir = tmp_path / 'obs_fail'
    ev_dir = obs_dir / 'event'
    ev_dir.mkdir(parents=True)
    ufevt = ev_dir / 'sw_uf.evt'
    cal = ev_dir / 'cal.fits'
    dmask = ev_dir / 'det.mask'
    att1 = ev_dir / 'att1.fits'
    att2 = ev_dir / 'att2.fits'
    _write_bat_ufevt(ufevt)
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
    _write_bat_ufevt(ufevt_b)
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

    # Image failed filter must keep previous filter active across event/src/bkg tables
    evt = tmp_path / 'img_atom.evt'
    reg = tmp_path / 'img_src.reg'
    bkg = tmp_path / 'img_bkg.reg'
    for path in (reg, bkg):
        path.write_text('circle(500,500,20)\n')
    _write_img_evt_fits(
        evt,
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([10, 50, 50, 90]),
        [[0.0, 5.0]],
        tstart=0.0,
    )
    _install_fake_xselect(
        monkeypatch, epImage, np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 2.5])
    )
    img = epImage(str(evt), str(reg), str(bkg))
    img.filter('PI == 50')
    n_evt, n_src, n_bkg = len(img.event), len(img.src_event), len(img.bkg_event)
    assert n_evt == 2
    with pytest.raises(ValueError):
        img.filter('PI')
    assert (len(img.event), len(img.src_event), len(img.bkg_event)) == (n_evt, n_src, n_bkg)
    assert img.filter_info['tag'] == 'PI == 50'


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
