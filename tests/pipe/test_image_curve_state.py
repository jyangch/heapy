"""Verify image and Swift light-curve caches and correction products."""

from dataclasses import fields
import os
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.image import epImage, swiftImage
from heapy.pipe.pipe_util import ExposureRebinCurveResult

from ._fits import install_fake_xselect, write_corr_fits, write_img_evt_fits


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
    write_img_evt_fits(evt1, src_times, src_pis, [[100.0, 110.0]], tstart=100.0)
    write_img_evt_fits(evt2, src_times[:16], src_pis[:16], [[100.0, 110.0]], tstart=100.0)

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
                    write_img_evt_fits(out, bkg_times, np.full(len(bkg_times), 50), [[100, 110]])
                else:
                    write_img_evt_fits(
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
    old_src_evt_bytes = Path(img.src_evtfile).read_bytes()
    old_rebin = img.lc_rebin_list.copy()

    xselect_state['fail'] = True
    with pytest.raises(RuntimeError, match='xselect failed'):
        img.file = str(evt2)

    assert img.file == str(evt1.resolve())
    assert Path(img.src_evtfile).read_bytes() == old_src_evt_bytes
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
    write_img_evt_fits(evt, src_times, np.full(40, 100), [[t0, t0 + 10.0]], tstart=t0)
    write_img_evt_fits(evt2, src_times[:20], np.full(20, 100), [[t0, t0 + 10.0]], tstart=t0)
    xselect_state = install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    corr_state = {'calls': 0, 'factors': [1.0, 2.0]}

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corr_state['calls'] += 1
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            write_corr_fits(corrfile, [t0, t0 + 5.0], corr_state['factors'])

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
    write_img_evt_fits(evt, src_times, np.full(40, 100), [[t0, t0 + 10.0]], tstart=t0)
    install_fake_xselect(monkeypatch, swiftImage, src_times, bkg_times)

    def fake_run_commands(self, commands, **kwargs):

        if commands[0] == 'xrtlccorr':
            corrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('corrfile='))
            outfile = next(c.split('=', 1)[1] for c in commands if c.startswith('outfile='))
            instrfile = next(c.split('=', 1)[1] for c in commands if c.startswith('outinstrfile='))
            write_corr_fits(corrfile, [t0, t0 + 5.0], [1.0, 2.0])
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


def test_image_time_and_pi_ranges_are_independent_copies(tmp_path, monkeypatch):
    """Protect time and PI selections from mutations through returned lists."""

    evt = tmp_path / 'ep_iso.evt'
    reg = tmp_path / 'src_iso.reg'
    bkg = tmp_path / 'bkg_iso.reg'
    for path in (reg, bkg):
        path.write_text('circle(500,500,20)\n')
    ts = 100.0 + np.linspace(0.2, 9.8, 20)
    pis = np.linspace(10, 200, 20, dtype=np.int16)
    write_img_evt_fits(evt, ts, pis, [[100.0, 110.0]], tstart=100.0)
    install_fake_xselect(monkeypatch, epImage, ts, ts)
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
