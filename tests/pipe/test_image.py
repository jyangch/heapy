"""Check image filtering, exposure corrections and response extraction."""

import os
import sys

import numpy as np
import pytest

import heapy.pipe.image as image_mod
from heapy.pipe.image import Image, epImage, swiftImage

from ._fits import install_fake_xselect, write_corr_fits, write_img_evt_fits


def test_swift_image_lc_exps_met_alignment_forward_interval_and_cache_invalidation(
    tmp_path, monkeypatch
):
    """Match Swift corrections to MET intervals and invalidate changed inputs."""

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
    write_img_evt_fits(evt, src_times, np.full(80, 100), [[t0, t0 + 40.0]], tstart=t0)
    install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    corr_version = {'factors': [1.0, 1.25, 2.0, 4.0]}

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            write_corr_fits(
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
    """Select mode-specific responses and extract each spectrum once."""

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
    write_img_evt_fits(evt, src_times, np.full(30, 100), [[t0, t0 + 30.0]], tstart=t0, xrtvsub=6)
    install_fake_xselect(monkeypatch, swiftImage, src_times, src_times)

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
    """Refresh background scaling and exposure after region and GTI changes."""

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
    write_img_evt_fits(evt, src_times, np.full(len(src_times), 50), [[100.0, 120.0]], tstart=100.0)
    state = install_fake_xselect(monkeypatch, epImage, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0)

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
    """Split rebinned curves at GTI gaps and isolate pileup analysis."""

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
    write_img_evt_fits(
        evt,
        src_times,
        np.full(len(src_times), 100),
        [[t0, t0 + 10.0], [t0 + 50.0, t0 + 60.0]],
        tstart=t0,
    )
    install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0)

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            write_corr_fits(corrfile, [t0, t0 + 50.0], [2.0, 2.0])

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


def test_ep_image_high_met_gti_boundary_filter_preservation_and_qdp_comments(tmp_path, monkeypatch):
    """Preserve filters at high MET and parse QDP comments."""

    t0 = 755748935.3
    evt = tmp_path / 'ep_hm.evt'
    reg = tmp_path / 'src_hm.reg'
    bkg1 = tmp_path / 'bkg1_hm.reg'
    bkg2 = tmp_path / 'bkg2_hm.reg'
    for path in (reg, bkg1, bkg2):
        path.write_text('circle(500,500,20)\n')
    src_t = t0 + np.linspace(-0.25, 0.65, 20)
    bkg_t = t0 + np.linspace(-0.25, 0.65, 10)
    write_img_evt_fits(evt, src_t, np.full(20, 50), [[t0 - 0.3, t0 + 0.7]], tstart=t0 - 0.3)
    install_fake_xselect(monkeypatch, epImage, src_t, bkg_t)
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


def test_image_failed_filter_preserves_all_event_tables(tmp_path, monkeypatch):
    """Keep the source, background and full event selection on filter failure."""

    evt = tmp_path / 'img_atom.evt'
    reg = tmp_path / 'img_src.reg'
    bkg = tmp_path / 'img_bkg.reg'
    for path in (reg, bkg):
        path.write_text('circle(500,500,20)\n')
    write_img_evt_fits(
        evt,
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([10, 50, 50, 90]),
        [[0.0, 5.0]],
        tstart=0.0,
    )
    install_fake_xselect(monkeypatch, epImage, np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 2.5]))
    img = epImage(str(evt), str(reg), str(bkg))
    img.filter('PI == 50')
    n_evt, n_src, n_bkg = len(img.event), len(img.src_event), len(img.bkg_event)
    assert n_evt == 2
    with pytest.raises(ValueError):
        img.filter('PI')
    assert (len(img.event), len(img.src_event), len(img.bkg_event)) == (n_evt, n_src, n_bkg)
    assert img.filter_info['tag'] == 'PI == 50'


def test_image_subprocess_exit_code_and_environment():
    """Report XSELECT errors and suppress interactive prompts in the child."""

    img = object.__new__(swiftImage)
    with pytest.raises(RuntimeError, match='exit code 2'):
        img._run_commands([sys.executable, '-c', 'import sys; sys.exit(2)'])

    out, _ = img._run_commands(
        [sys.executable, '-c', 'import os; print(os.environ.get("HEADASNOQUERY", ""))']
    )
    assert out.strip() == '1'
