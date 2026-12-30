"""Integration tests for Image region-selector workflows and atomic rollbacks."""

import http.client
import json
import os
import threading

from astropy.io import fits
import numpy as np
import pytest

from heapy.region import app as ra
from heapy.region.app import RegionHTTPServer, RegionSession
from heapy.region.geometry import RegionSet, RegionShape


def _http_request(port, method, path, *, headers=None, body=None):
    """Send a raw HTTP request to ``127.0.0.1:port`` and return status/headers/body."""

    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        req_headers = dict(headers or {})
        payload = body
        if isinstance(payload, dict):
            payload = json.dumps(payload).encode('utf-8')
            req_headers.setdefault('Content-Type', 'application/json')
        elif isinstance(payload, str):
            payload = payload.encode('utf-8')
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}

        return resp.status, hdrs, raw
    finally:
        conn.close()


def _start_test_server(session):
    """Start a background ``RegionHTTPServer`` bound to an ephemeral port."""

    server = RegionHTTPServer(('127.0.0.1', 0), session)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02})
    thread.daemon = True
    thread.start()

    return server, thread


def _stop_test_server(server, thread):
    """Shut down and close a test ``RegionHTTPServer`` cleanly."""

    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)


def _write_test_evt(path, *, instrument='FXT', datamode='PHOTON', with_wcs=True):
    """Write a minimal synthetic EVENTS FITS file for HTTP server tests."""

    rng = np.random.default_rng(42)
    n_src = 80
    n_bkg = 120
    x = np.concatenate([rng.normal(300.0, 4.0, n_src), rng.uniform(50.0, 550.0, n_bkg)])
    y = np.concatenate([rng.normal(300.0, 4.0, n_src), rng.uniform(50.0, 550.0, n_bkg)])
    t = np.linspace(100.0, 200.0, x.size)
    pi = rng.integers(50, 500, size=x.size, dtype=np.int32)

    evt_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='X', format='E', array=x.astype(np.float32)),
            fits.Column(name='Y', format='E', array=y.astype(np.float32)),
            fits.Column(name='TIME', format='D', array=t.astype(np.float64)),
            fits.Column(name='PI', format='J', array=pi),
        ],
        name='EVENTS',
    )
    hdr = evt_hdu.header
    hdr['INSTRUME'] = instrument
    hdr['TELESCOP'] = 'EP' if instrument == 'FXT' else 'SWIFT'
    hdr['DATAMODE'] = datamode
    hdr['TSTART'] = 100.0
    hdr['TLMIN1'] = 0.5
    hdr['TLMAX1'] = 600.5
    hdr['TLMIN2'] = 0.5
    hdr['TLMAX2'] = 600.5
    if with_wcs:
        cdelt = 9.67 / 3600.0
        hdr['TCTYP1'] = 'RA---TAN'
        hdr['TCRPX1'] = 300.5
        hdr['TCRVL1'] = 120.0
        hdr['TCDLT1'] = -cdelt
        hdr['TCUNI1'] = 'deg'
        hdr['TCTYP2'] = 'DEC--TAN'
        hdr['TCRPX2'] = 300.5
        hdr['TCRVL2'] = 25.0
        hdr['TCDLT2'] = cdelt
        hdr['TCUNI2'] = 'deg'
        hdr['RADESYS'] = 'ICRS'

    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([100.0])),
            fits.Column(name='STOP', format='D', array=np.array([200.0])),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), evt_hdu, gti_hdu]).writeto(path, overwrite=True)

    return path


def _make_circle_set(cx, cy, r):
    """Build a single-circle RegionSet in physical pixels."""

    return RegionSet(shapes=(RegionShape('circle', (cx, cy, r)),), coord_sys='physical')


def _read_bytes(path):
    """Read raw bytes from ``path`` using a context manager."""

    with open(path, 'rb') as handle:
        data = handle.read()

    return data


def _write_pi_stub(path, backscal):
    """Write a minimal SPECTRUM FITS file with the requested BACKSCAL keyword."""

    sp_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.array([0, 1], dtype=np.int16)),
            fits.Column(name='COUNTS', format='J', array=np.array([5, 10], dtype=np.int32)),
        ],
        name='SPECTRUM',
    )
    sp_hdu.header['BACKSCAL'] = float(backscal)
    fits.HDUList([fits.PrimaryHDU(), sp_hdu]).writeto(path, overwrite=True)


def _write_image_evt_stub(path, times, pis, *, tstart=100.0, gtis=None, xs=None, ys=None):
    """Write a minimal EVENTS+GTI FITS file compatible with Image/epImage/swiftImage."""

    times = np.asarray(times, dtype=np.float64)
    pis = np.asarray(pis, dtype=np.int16)
    x_arr = np.full(len(times), 500.0, dtype=np.float32) if xs is None else np.asarray(xs, 'f4')
    y_arr = np.full(len(times), 500.0, dtype=np.float32) if ys is None else np.asarray(ys, 'f4')
    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='PI', format='I', array=pis),
            fits.Column(name='X', format='E', array=x_arr),
            fits.Column(name='Y', format='E', array=y_arr),
        ],
        name='EVENTS',
    )
    ev_hdu.header['TSTART'] = float(tstart)
    ev_hdu.header['UTCFINIT'] = -20.0
    gti_bounds = [[tstart, float(times[-1])]] if gtis is None else gtis
    gti_arr = np.asarray(gti_bounds, dtype=np.float64).reshape(-1, 2)
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=gti_arr[:, 0]),
            fits.Column(name='STOP', format='D', array=gti_arr[:, 1]),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), ev_hdu, gti_hdu]).writeto(path, overwrite=True)


def _install_image_fake_xselect(
    monkeypatch, cls, src_times, bkg_times, *, src_pis=None, bkg_pis=None, src_bs=1.0, bkg_bs=4.0
):
    """Install a mock _run_xselect that records commands and writes synthetic products."""

    state = {
        'calls': [],
        'src_times': src_times,
        'bkg_times': bkg_times,
        'src_pis': src_pis,
        'bkg_pis': bkg_pis,
        'src_bs': src_bs,
        'bkg_bs': bkg_bs,
        'fail': False,
        'tag': b'old',
    }

    def fake_run_xselect(commands, **kwargs):

        state['calls'].append(list(commands))

        if state['fail']:
            return '', 'simulated xselect failure'

        for cmd in commands:
            if cmd.startswith('save spectrum '):
                out = cmd[len('save spectrum ') :]
                is_bkg = out.endswith('bkg.pi') or out.endswith('.bkg')
                bs = state['bkg_bs'] if is_bkg else state['src_bs']
                _write_pi_stub(out, bs)
            elif cmd.startswith('save events ') or cmd.startswith('save event '):
                out = cmd.split()[-1]
                is_bkg = out.endswith('bkg.evt')
                ts = state['bkg_times'] if is_bkg else state['src_times']
                pis = state['bkg_pis'] if is_bkg else state['src_pis']
                if pis is None:
                    pis = np.full(len(ts), 100, dtype=np.int16)
                _write_image_evt_stub(out, ts, pis, tstart=float(ts[0]))
            elif cmd.startswith('save curve '):
                out = cmd[len('save curve ') :]
                pri = fits.PrimaryHDU()
                pri.header['HEAPYTAG'] = state['tag'].decode('ascii')
                fits.HDUList([pri]).writeto(out, overwrite=True)

        return '', ''

    monkeypatch.setattr(cls, '_run_xselect', staticmethod(fake_run_xselect))

    return state


def test_from_region_selector_creates_image_and_raises_on_cancel(tmp_path, monkeypatch):
    """Construct epImage/swiftImage from saved selector snapshot and raise on cancel."""

    from heapy.pipe.image import epImage, swiftImage

    evt = tmp_path / 'obs.evt'
    src_reg = tmp_path / 'src.reg'
    bkg_reg = tmp_path / 'bkg.reg'
    arm_reg = tmp_path / 'arm.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    rmf = tmp_path / 'resp.rmf'
    arf = tmp_path / 'resp.arf'
    for path in (src_reg, bkg_reg, att, xhd, rmf, arf):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')
    arm_reg.write_text('physical\n-box(100,100,10,10,0)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0)
    _install_image_fake_xselect(monkeypatch, epImage, ts, ts)
    _install_image_fake_xselect(monkeypatch, swiftImage, ts, ts)

    seen_calls = []
    selector_result = {
        'value': {
            'saved': True,
            'completed': True,
            'regfile': str(src_reg),
            'bkregfile': str(bkg_reg),
            'arm': True,
            'coord_sys': 'physical',
            'src_regions': {},
            'bkg_regions': {},
            'warnings': [],
        }
    }

    def fake_select_region(*args, **kwargs):

        seen_calls.append((args, kwargs))

        return dict(selector_result['value'])

    monkeypatch.setattr(ra, 'select_region', fake_select_region)

    ep_img = epImage.from_region_selector(
        str(evt),
        regfile=str(src_reg),
        bkregfile=str(bkg_reg),
        armregfile=str(arm_reg),
        rmffile=str(rmf),
        arffile=str(arf),
        selector_kwargs={'open_browser': False},
    )
    assert ep_img.regfile == str(src_reg.resolve())
    assert ep_img._bkregfile == str(bkg_reg.resolve())
    assert ep_img.arm is True
    assert ep_img.armregfile == str(arm_reg.resolve())
    assert seen_calls[-1][1]['armregfile'] == str(arm_reg)
    assert 'psf_params' not in seen_calls[-1][1]

    sw_wt = swiftImage.from_region_selector(
        str(evt),
        attfile=str(att),
        xhdfile=str(xhd),
        mode='wt',
        selector_kwargs={'open_browser': False},
    )
    assert sw_wt.mode == 'wt'
    assert seen_calls[-1][1]['psf_params'] is None

    selector_result['value'] = {
        'saved': False,
        'completed': False,
        'regfile': None,
        'bkregfile': None,
        'arm': False,
    }
    with pytest.raises(RuntimeError, match='region selection was cancelled before saving'):
        epImage.from_region_selector(str(evt))


def test_edit_region_atomic_commit_replays_slice_filters_and_clears_all_caches(
    tmp_path, monkeypatch
):
    """Commit edit_region atomically, replay state, clear caches, and warn."""

    from heapy.pipe.image import epImage, swiftImage

    ep_dir = tmp_path / 'ep'
    ep_dir.mkdir()
    ep_evt = ep_dir / 'ep.evt'
    src1 = ep_dir / 'src1.reg'
    src2 = ep_dir / 'src2.reg'
    bkg1 = ep_dir / 'bkg1.reg'
    bkg2 = ep_dir / 'bkg2.reg'
    arm_reg = ep_dir / 'arm.reg'
    arf = ep_dir / 'ep.arf'
    for path in (src1, src2, bkg1, bkg2, arf):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')
    arm_reg.write_text('physical\n-box(100,100,10,10,0)\n', encoding='utf-8')

    times = np.linspace(100.0, 120.0, 21)
    pis = np.linspace(50, 250, 21, dtype=np.int16)
    _write_image_evt_stub(ep_evt, times, pis, tstart=100.0, gtis=[[100.0, 120.0]])
    ep_state = _install_image_fake_xselect(
        monkeypatch, epImage, times, times, src_pis=pis, bkg_pis=pis, src_bs=1.0, bkg_bs=4.0
    )

    ep_img = epImage(
        str(ep_evt),
        str(src1),
        str(bkg1),
        armregfile=str(arm_reg),
        arm=True,
        arffile=str(arf),
    )
    # Quoted bkregfile on epImage must NOT be passed to select_region.
    assert '"' in ep_img.bkregfile
    ep_img.slice_time([2.0, 18.0], timezero=100.0)
    ep_img.filter_time([3.0, 15.0], timezero=100.0)
    ep_img.filter_pi([80, 200])
    ep_img.filter('PI != 120')
    ep_img.lc_rebin_list = np.array([[3.0, 5.0]])
    ep_img.lc_net_rerate = np.array([1.2])
    expected_slice = (102.0, 118.0)
    expected_info = dict(ep_img.filter_info)
    expected_n_evt = len(ep_img.event)

    seen_ep_kwargs = {}

    def fake_select_ep(*args, **kwargs):

        seen_ep_kwargs.update(kwargs)

        return {
            'saved': True,
            'completed': False,
            'regfile': str(src2),
            'bkregfile': str(bkg2),
            'arm': True,
            'coord_sys': 'physical',
            'src_regions': {},
            'bkg_regions': {},
            'warnings': [],
        }

    monkeypatch.setattr(ra, 'select_region', fake_select_ep)
    ep_state['calls'].clear()
    ep_state['bkg_bs'] = 2.0

    with pytest.warns(UserWarning, match='ARF|arffile'):
        updated = ep_img.edit_region()

    assert updated is True
    assert len(ep_state['calls']) == 1
    assert 'heapy_xsel_' in next(c for c in ep_state['calls'][0] if c.startswith('save curve '))
    assert seen_ep_kwargs['bkregfile'] == str(bkg1.resolve())
    assert '"' not in seen_ep_kwargs['bkregfile']
    assert ep_img._slice_met_range == expected_slice
    assert ep_img.filter_info == expected_info
    assert ep_img.timezero == pytest.approx(100.0)
    assert len(ep_img.event) == expected_n_evt
    assert ep_img.backscale == pytest.approx(0.5)
    assert not hasattr(ep_img, 'lc_rebin_list')
    assert not hasattr(ep_img, 'lc_net_rerate')

    sw_dir = tmp_path / 'swift'
    sw_dir.mkdir()
    sw_evt = sw_dir / 'sw.evt'
    sw_src1 = sw_dir / 'sw_src1.reg'
    sw_src2 = sw_dir / 'sw_src2.reg'
    sw_bkg = sw_dir / 'sw_bkg.reg'
    att = sw_dir / 'att.fits'
    xhd = sw_dir / 'xhd.fits'
    for path in (sw_src1, sw_src2, sw_bkg, att, xhd):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')
    _write_image_evt_stub(sw_evt, times, pis, tstart=100.0, gtis=[[100.0, 120.0]])
    _install_image_fake_xselect(monkeypatch, swiftImage, times, times, src_pis=pis, bkg_pis=pis)
    sw_img = swiftImage(str(sw_evt), str(sw_src1), str(sw_bkg), str(att), str(xhd), 'pc')
    corr_path = sw_dir / 'pc_curve' / 'src.corr'
    corr_path.write_text('stale corr', encoding='utf-8')
    sw_img.lc_factor = np.array([1.5])
    sw_img.lc_rebin_list = np.array([[0.0, 2.0]])

    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(sw_src2),
            'bkregfile': str(sw_bkg),
            'arm': False,
        },
    )
    assert sw_img.edit_region() is True
    assert not corr_path.exists()
    assert not hasattr(sw_img, 'lc_factor')
    assert not hasattr(sw_img, 'lc_rebin_list')


def test_edit_region_same_path_overwrite_failure_binds_old_region_snapshot(tmp_path, monkeypatch):
    """Preserve user's saved file and bind old object to .prev_src.reg on failure."""

    from heapy.pipe.image import epImage

    evt = tmp_path / 'ep.evt'
    src = tmp_path / 'src.reg'
    src_new = tmp_path / 'src_new.reg'
    bkg = tmp_path / 'bkg.reg'
    arm_reg = tmp_path / 'arm.reg'
    old_content = 'physical\ncircle(500,500,20)\n'
    new_content = 'physical\ncircle(520,520,30)\n'
    src.write_text(old_content, encoding='utf-8')
    src_new.write_text('physical\ncircle(540,540,25)\n', encoding='utf-8')
    bkg.write_text('physical\ncircle(620,620,30)\n', encoding='utf-8')
    arm_reg.write_text('physical\n-box(100,100,10,10,0)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)

    img = epImage(str(evt), str(src), str(bkg), armregfile=str(arm_reg), arm=False)
    img.filter_pi([50, 150])
    img.lc_rebin_list = np.array([[0.0, 5.0]])
    old_evt_bytes = _read_bytes(img.src_evtfile)
    old_lc_bytes = _read_bytes(img.src_curvefile)
    old_pi_bytes = _read_bytes(img.src_specfile)

    def fake_overwrite_save(*args, **kwargs):

        src.write_text(new_content, encoding='utf-8')

        return {
            'saved': True,
            'completed': True,
            'regfile': str(src),
            'bkregfile': str(bkg),
            'arm': False,
        }

    monkeypatch.setattr(ra, 'select_region', fake_overwrite_save)
    state['fail'] = True

    with pytest.raises(RuntimeError) as exc_info:
        img.edit_region()

    err_msg = str(exc_info.value)
    assert str(src.resolve()) in err_msg
    assert '.prev_src.reg' in err_msg
    assert src.read_text(encoding='utf-8') == new_content
    assert _read_bytes(img.src_evtfile) == old_evt_bytes
    assert _read_bytes(img.src_curvefile) == old_lc_bytes
    assert _read_bytes(img.src_specfile) == old_pi_bytes
    assert hasattr(img, 'lc_rebin_list')
    assert img.filter_info['pi'] == '(PI >= 50) & (PI <= 150)'

    snap_path = tmp_path / 'events' / '.prev_src.reg'
    assert snap_path.exists()
    assert img.regfile == str(snap_path.resolve())
    assert snap_path.read_text(encoding='utf-8') == old_content

    state['fail'] = False
    state['calls'].clear()
    img.extract_spectrum(savepath=str(tmp_path / 'spec_after_fail'))
    spec_cmds = state['calls'][0]
    assert f'filter region {snap_path.resolve()}' in spec_cmds

    # (a) Next edit changes only arm while regfile still points at .prev_src.reg -> keep snapshot.
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': img.regfile,
            'bkregfile': str(bkg),
            'arm': True,
        },
    )
    assert img.edit_region() is True
    assert snap_path.exists()
    assert img.arm is True

    # (b) Subsequent edit commits a new regfile no longer referencing .prev_src.reg -> cleanup.
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src_new),
            'bkregfile': str(bkg),
            'arm': True,
        },
    )
    assert img.edit_region() is True
    assert not snap_path.exists()
    assert img.regfile == str(src_new.resolve())


def test_commit_stage_mid_replace_failure_restores_all_live_products(tmp_path, monkeypatch):
    """Roll back the first 3 replaced live files if the 4th replacement fails."""

    from heapy.pipe import image as image_mod
    from heapy.pipe.image import swiftImage

    evt = tmp_path / 'sw.evt'
    src1 = tmp_path / 'src1.reg'
    src2 = tmp_path / 'src2.reg'
    bkg = tmp_path / 'bkg.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    for path in (src1, src2, bkg, att, xhd):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, swiftImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = swiftImage(str(evt), str(src1), str(bkg), str(att), str(xhd), 'pc')
    corr_path = tmp_path / 'pc_curve' / 'src.corr'
    corr_path.write_text('keep corr', encoding='utf-8')
    img.lc_rebin_list = np.array([[0.0, 2.0]])
    img.lc_factor = np.array([1.2])

    live_paths = [
        img.src_curvefile,
        img.bkg_curvefile,
        img.src_specfile,
        img.bkg_specfile,
        img.src_evtfile,
        img.bkg_evtfile,
    ]
    old_bytes = {path: _read_bytes(path) for path in live_paths}

    state['tag'] = b'new'
    state['src_bs'] = 9.0
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src2),
            'bkregfile': str(bkg),
            'arm': False,
        },
    )

    orig_replace = image_mod.os.replace
    replaced_targets = []

    def fail_on_fourth_replace(src_path, dst_path):

        if dst_path.endswith('bkg.pi') and 'bak_' not in src_path:
            raise OSError('simulated 4th-file replace failure')
        replaced_targets.append(dst_path)

        return orig_replace(src_path, dst_path)

    monkeypatch.setattr(image_mod.os, 'replace', fail_on_fourth_replace)

    with pytest.raises(RuntimeError, match='simulated 4th-file replace failure'):
        img.edit_region()

    assert len(replaced_targets) >= 3
    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert img.regfile == str(src1.resolve())
    assert img.src_backscale == pytest.approx(1.0)
    assert corr_path.read_text(encoding='utf-8') == 'keep corr'
    assert hasattr(img, 'lc_rebin_list')
    assert hasattr(img, 'lc_factor')


def test_from_wxtobs_fxtobs_xrtobs_interactive_flag(tmp_path, monkeypatch):
    """Keep interactive=False unchanged and run select_region when True."""

    from heapy.data.retrieve import Retrieve, epRetrieve, swiftRetrieve
    from heapy.pipe.image import epImage, swiftImage

    fxt_dir = tmp_path / 'fxt'
    xrt_dir = tmp_path / 'xrt'
    for d in (fxt_dir, xrt_dir):
        d.mkdir()

    fxt_evt = fxt_dir / 'fxt_A_cl.fits'
    fxt_rmf = fxt_dir / 'fxt_A.rmf'
    fxt_arf = fxt_dir / 'fxt_A.arf'
    for path in (fxt_rmf, fxt_arf):
        path.write_text('dummy\n', encoding='utf-8')

    xrt_evt = xrt_dir / 'sw001xwtpo_cl.evt'
    xrt_att = xrt_dir / 'sw001pat.fits'
    xrt_xhd = xrt_dir / 'sw001xhd.hk'
    for path in (xrt_att, xrt_xhd):
        path.write_text('dummy\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    for evt in (fxt_evt, xrt_evt):
        _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0)
    _install_image_fake_xselect(monkeypatch, epImage, ts, ts)
    _install_image_fake_xselect(monkeypatch, swiftImage, ts, ts)

    # Arrange local WXT directory layout matching epRetrieve.from_wxtobs.
    wxt_obs_root = tmp_path / 'wxt_obs'
    wxt_obs_dir = wxt_obs_root / '001'
    wxt_obs_dir.mkdir(parents=True)
    _write_image_evt_stub(wxt_obs_dir / 'ep250101_001_cl.evt', ts, np.full(20, 100), tstart=100.0)
    (wxt_obs_dir / 'ep250101_001_s1bk.reg').write_text(
        'icrs\ncircle(120.0,25.0,60")\n', encoding='utf-8'
    )
    (wxt_obs_dir / 'ep250101_001_arm.reg').write_text(
        'physical\n-box(100,100,10,10,0)\n', encoding='utf-8'
    )
    (wxt_obs_dir / 'ep.rmf').write_text('dummy\n', encoding='utf-8')
    (wxt_obs_dir / 'ep_s1.arf').write_text('dummy\n', encoding='utf-8')

    # interactive=False preserves existing WXT synthesis ValueError for icrs bkregfile.
    with pytest.raises(ValueError, match='pixel coordinates'):
        epImage.from_wxtobs('001', 's1', datapath=str(wxt_obs_root))

    with pytest.raises(ValueError, match='pixel coordinates'):
        epImage.from_wxtobs('001', 's1', datapath=str(wxt_obs_root), interactive=False)

    selector_calls = []
    selector_mode = {'saved': True}

    def fake_select(*args, **kwargs):

        selector_calls.append(kwargs)

        if not selector_mode['saved']:
            return {'saved': False, 'completed': False, 'regfile': None, 'bkregfile': None}
        reg_out = kwargs['regfile']
        bkg_out = kwargs['bkregfile']
        with open(reg_out, 'w', encoding='utf-8') as fh:
            fh.write('physical\ncircle(500,500,20)\n')
        if not bkg_out.endswith('s1bk.reg'):
            with open(bkg_out, 'w', encoding='utf-8') as fh:
                fh.write('physical\ncircle(600,600,30)\n')

        return {
            'saved': True,
            'completed': True,
            'regfile': reg_out,
            'bkregfile': bkg_out,
            'arm': True,
        }

    monkeypatch.setattr(ra, 'select_region', fake_select)

    wxt_img = epImage.from_wxtobs(
        '001', 's1', datapath=str(wxt_obs_root), interactive=True, selector_kwargs={'port': 8765}
    )
    assert wxt_img.arm is True
    assert selector_calls[-1]['regfile'] == str(wxt_obs_dir / 'ep250101_001_s1.reg')
    assert selector_calls[-1]['bkregfile'] == str(wxt_obs_dir / 'ep250101_001_s1bk.reg')
    assert selector_calls[-1]['armregfile'] == str(wxt_obs_dir / 'ep250101_001_arm.reg')
    assert selector_calls[-1]['port'] == 8765

    selector_mode['saved'] = False
    (wxt_obs_dir / 'ep250101_001_s1.reg').unlink()
    with pytest.raises(RuntimeError, match='region selection was cancelled before saving'):
        epImage.from_wxtobs('001', 's1', datapath=str(wxt_obs_root), interactive=True)

    selector_mode['saved'] = True
    monkeypatch.setattr(
        epRetrieve,
        'from_fxtobs',
        classmethod(
            lambda cls, obsid, module, datapath=None: Retrieve(
                {
                    'evt': str(fxt_evt),
                    'reg': None,
                    'bkreg': None,
                    'rmf': str(fxt_rmf),
                    'arf': str(fxt_arf),
                }
            )
        ),
    )
    epImage.from_fxtobs('001', 'A', interactive=True)
    assert selector_calls[-1]['regfile'] == str(fxt_dir / 'fxt_A_001_src.reg')
    assert selector_calls[-1]['bkregfile'] == str(fxt_dir / 'fxt_A_001_bkg.reg')

    seen_download = []

    def fake_from_xrtobs(cls, obsid, mode, datapath=None, *, download=True):

        seen_download.append((obsid, mode, datapath, download))

        return Retrieve(
            {
                'evt': str(xrt_evt),
                'reg': None,
                'bkreg': None,
                'att': str(xrt_att),
                'xhd': str(xrt_xhd),
                'mode': mode,
            }
        )

    monkeypatch.setattr(swiftRetrieve, 'from_xrtobs', classmethod(fake_from_xrtobs))
    swiftImage.from_xrtobs('001', 'wt', interactive=True)
    assert selector_calls[-1]['regfile'] == str(xrt_dir / 'sw001xwtpo.reg')
    assert selector_calls[-1]['bkregfile'] == str(xrt_dir / 'sw001xwtpobk.reg')
    assert selector_calls[-1]['psf_params'] is None
    assert seen_download[-1] == ('001', 'wt', None, True)

    swiftImage.from_xrtobs('GRB241025A/01262165003', 'pc', interactive=True, download=False)
    assert selector_calls[-1]['regfile'] == str(xrt_dir / 'sw01262165003xpcpo.reg')
    assert selector_calls[-1]['bkregfile'] == str(xrt_dir / 'sw01262165003xpcpobk.reg')
    assert seen_download[-1] == ('GRB241025A/01262165003', 'pc', None, False)


def test_edit_region_rejects_nonpositive_src_backscale_without_mutating_state(
    tmp_path, monkeypatch
):
    """Reject non-positive candidate src_backscale and preserve live state."""

    from heapy.pipe.image import epImage

    evt = tmp_path / 'ep.evt'
    src1 = tmp_path / 'src1.reg'
    src2 = tmp_path / 'src2.reg'
    bkg = tmp_path / 'bkg.reg'
    for path in (src1, src2, bkg):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = epImage(str(evt), str(src1), str(bkg))
    img.lc_rebin_list = np.array([[0.0, 4.0]])

    live_paths = [
        img.src_curvefile,
        img.bkg_curvefile,
        img.src_specfile,
        img.bkg_specfile,
        img.src_evtfile,
        img.bkg_evtfile,
    ]
    old_bytes = {path: _read_bytes(path) for path in live_paths}

    state['src_bs'] = 0.0
    state['tag'] = b'new'
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src2),
            'bkregfile': str(bkg),
            'arm': False,
        },
    )

    with pytest.raises(RuntimeError, match='src_backscale must be positive'):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert img.regfile == str(src1.resolve())
    assert img.src_backscale == pytest.approx(1.0)
    assert hasattr(img, 'lc_rebin_list')


def test_edit_region_rejects_corrupt_candidate_lc_without_mutating_live_files(
    tmp_path, monkeypatch
):
    """Reject unreadable candidate src.lc before replacing live products."""

    from heapy.pipe.image import epImage

    evt = tmp_path / 'ep.evt'
    src1 = tmp_path / 'src1.reg'
    src2 = tmp_path / 'src2.reg'
    bkg = tmp_path / 'bkg.reg'
    for path in (src1, src2, bkg):
        path.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = epImage(str(evt), str(src1), str(bkg))
    img.lc_rebin_list = np.array([[0.0, 4.0]])

    live_paths = [
        img.src_curvefile,
        img.bkg_curvefile,
        img.src_specfile,
        img.bkg_specfile,
        img.src_evtfile,
        img.bkg_evtfile,
    ]
    old_bytes = {path: _read_bytes(path) for path in live_paths}

    orig_run_xselect = epImage._run_xselect

    def corrupt_src_lc(commands, **kwargs):

        stdout, stderr = orig_run_xselect(commands, **kwargs)
        for cmd in commands:
            if cmd.startswith('save curve ') and cmd.endswith('src.lc'):
                out = cmd[len('save curve ') :]
                with open(out, 'wb') as handle:
                    handle.write(b'corrupt-non-fits')

        return stdout, stderr

    monkeypatch.setattr(epImage, '_run_xselect', staticmethod(corrupt_src_lc))
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src2),
            'bkregfile': str(bkg),
            'arm': False,
        },
    )

    with pytest.raises(RuntimeError):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert img.regfile == str(src1.resolve())
    assert hasattr(img, 'lc_rebin_list')


def test_edit_region_cross_path_overwrite_failure_snapshots_displaced_bkg(tmp_path, monkeypatch):
    """Snapshot displaced bkg region on cross-path overwrite and rebind atomically."""

    from heapy.pipe import image as image_mod
    from heapy.pipe.image import epImage

    evt = tmp_path / 'ep.evt'
    reg_a = tmp_path / 'a.reg'
    reg_b = tmp_path / 'b.reg'
    reg_c = tmp_path / 'c.reg'
    content_a = 'physical\ncircle(500,500,20)\n'
    content_b = 'physical\ncircle(620,620,30)\n'
    content_new_src = 'physical\ncircle(510,510,25)\n'
    content_new_bkg = 'physical\ncircle(650,650,35)\n'
    reg_a.write_text(content_a, encoding='utf-8')
    reg_b.write_text(content_b, encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = epImage(str(evt), str(reg_a), str(reg_b))

    # Cross-path overwrite: save new_reg -> b.reg (displacing old bkg) and new_bkg -> c.reg.
    def fake_cross_overwrite(*args, **kwargs):

        reg_b.write_text(content_new_src, encoding='utf-8')
        reg_c.write_text(content_new_bkg, encoding='utf-8')

        return {
            'saved': True,
            'completed': True,
            'regfile': str(reg_b),
            'bkregfile': str(reg_c),
            'arm': False,
        }

    monkeypatch.setattr(ra, 'select_region', fake_cross_overwrite)
    state['fail'] = True

    with pytest.raises(RuntimeError) as exc_info:
        img.edit_region()

    snap_bkg = tmp_path / 'events' / '.prev_bkg.reg'
    assert '.prev_bkg.reg' in str(exc_info.value)
    assert reg_b.read_text(encoding='utf-8') == content_new_src
    assert img.regfile == str(reg_a.resolve())
    assert img.bkregfile == str(snap_bkg.resolve())
    assert snap_bkg.read_text(encoding='utf-8') == content_b

    # Swap overwrite with failure writing the second snapshot must leave bindings untouched.
    orig_write_atomic = image_mod.Image._write_bytes_atomic
    write_count = {'n': 0}

    def fail_second_snapshot(path, data):

        write_count['n'] += 1
        if write_count['n'] == 2:
            raise OSError('simulated snapshot write failure')

        return orig_write_atomic(path, data)

    state['fail'] = False
    img2 = epImage(str(evt), str(reg_a), str(reg_c))
    state['fail'] = True
    reg_a.write_text(content_a, encoding='utf-8')
    reg_c.write_text(content_new_bkg, encoding='utf-8')
    monkeypatch.setattr(image_mod.Image, '_write_bytes_atomic', staticmethod(fail_second_snapshot))
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(reg_c),
            'bkregfile': str(reg_a),
            'arm': False,
        },
    )

    with pytest.raises(OSError, match='simulated snapshot write failure'):
        img2.edit_region()

    assert img2.regfile == str(reg_a.resolve())
    assert img2.bkregfile == str(reg_c.resolve())
    assert not img2._rollback_snapshot_paths


def test_uploaded_arm_warns_on_save_and_epimage_guards_arm_and_armregfile(tmp_path, monkeypatch):
    """Flag browser-uploaded arm.reg and block unsafe ARM/armregfile paths in epImage."""

    from heapy.data.retrieve import Retrieve, epRetrieve
    from heapy.pipe.image import epImage

    evt_path = _write_test_evt(tmp_path / 'wxt.evt', instrument='WXT', datamode='IMAGING')
    src_path = tmp_path / 'src.reg'
    bkg_path = tmp_path / 'bkg.reg'
    arm_path = tmp_path / 'server_arm.reg'
    src_path.write_text('physical\ncircle(300,300,20)\n', encoding='utf-8')
    bkg_path.write_text('physical\nannulus(300,300,40,80)\n', encoding='utf-8')
    arm_path.write_text('physical\n-box(100,100,20,20,0)\n', encoding='utf-8')

    session = RegionSession(
        str(evt_path),
        regfile=str(src_path),
        bkregfile=str(bkg_path),
        armregfile=str(arm_path),
        arm=False,
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(session)
    try:
        headers = {'X-Heapy-Token': session.token}
        session.area_cache[('dummy', None)] = (1.0, True)

        status, _, raw = _http_request(
            server.server_port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={
                'text': 'physical\n-box(200,200,30,30,0)\n',
                'name': 'browser_arm.reg',
                'role': 'arm',
            },
        )
        assert status == 200
        assert session.area_cache == {}

        status, _, raw = _http_request(server.server_port, 'GET', '/api/meta', headers=headers)
        assert status == 200
        meta = json.loads(raw.decode('utf-8'))
        assert meta['arm_uploaded'] is True
        assert meta['armregfile'] == str(arm_path.resolve())

        src_dict = _make_circle_set(300.0, 300.0, 20.0).to_dict()
        bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()
        status, _, raw = _http_request(
            server.server_port,
            'POST',
            '/api/save',
            headers=headers,
            body={'src_regions': src_dict, 'bkg_regions': bkg_dict, 'arm': True},
        )
        assert status == 200
        saved_snap = json.loads(raw.decode('utf-8'))['snapshot']
        assert saved_snap['arm_uploaded'] is True
        assert saved_snap['armregfile'] == str(arm_path.resolve())
        assert any('arm.reg' in msg and 'xselect' in msg for msg in saved_snap['warnings'])
    finally:
        _stop_test_server(server, thread)

    ts = np.linspace(100.0, 120.0, 20)
    img_evt = tmp_path / 'ep_guard.evt'
    _write_image_evt_stub(img_evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)

    img = epImage(str(img_evt), str(src_path), str(bkg_path), armregfile=str(arm_path), arm=False)
    calls_before = len(state['calls'])

    # Reject armregfile overrides in selector_kwargs across epImage entry points.
    with pytest.raises(ValueError, match='armregfile'):
        epImage.from_region_selector(str(img_evt), selector_kwargs={'armregfile': str(arm_path)})
    with pytest.raises(ValueError, match='armregfile'):
        img.edit_region(selector_kwargs={'armregfile': str(arm_path)})

    # Reject browser-uploaded arm.reg in edit_region and from_region_selector without xselect.
    monkeypatch.setattr(ra, 'select_region', lambda *args, **kwargs: dict(saved_snap))
    with pytest.raises(RuntimeError, match=r'arm\.reg'):
        img.edit_region()
    assert len(state['calls']) == calls_before
    assert img.arm is False

    with pytest.raises(RuntimeError, match=r'arm\.reg'):
        epImage.from_region_selector(str(img_evt), armregfile=str(arm_path))
    assert len(state['calls']) == calls_before

    # Reject missing armregfile when arm=True in from_wxtobs(..., interactive=True).
    monkeypatch.setattr(
        epRetrieve,
        'from_wxtobs',
        classmethod(
            lambda cls, obsid, srcid, datapath=None, synthesize_reg=True: Retrieve(
                {
                    'evt': str(img_evt),
                    'reg': None,
                    'bkreg': None,
                    'armreg': None,
                    'rmf': None,
                    'arf': None,
                }
            )
        ),
    )
    with pytest.raises(ValueError, match='armregfile'):
        epImage.from_wxtobs(
            '001',
            's1',
            interactive=True,
            selector_kwargs={'armregfile': str(arm_path)},
        )

    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src_path),
            'bkregfile': str(bkg_path),
            'arm': True,
            'armregfile': None,
            'arm_uploaded': False,
        },
    )
    with pytest.raises(RuntimeError, match=r'arm\.reg'):
        epImage.from_wxtobs('001', 's1', interactive=True)
    assert len(state['calls']) == calls_before


def test_edit_region_binds_snapshots_on_arm_validation_and_two_step_save(tmp_path, monkeypatch):
    """Bind old snapshots on ARM validation error or earlier-Save overwrite."""

    from heapy.pipe.image import epImage

    evt = tmp_path / 'ep.evt'
    src = tmp_path / 'src.reg'
    src_v2 = tmp_path / 'src_v2.reg'
    bkg = tmp_path / 'bkg.reg'
    old_src_text = 'physical\ncircle(300,300,20)\n'
    new_src_text = 'physical\ncircle(330,330,20)\n'
    bkg_text = 'physical\nannulus(300,300,40,80)\n'
    src.write_text(old_src_text, encoding='utf-8')
    bkg.write_text(bkg_text, encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts, src_bs=1.0, bkg_bs=4.0)

    # Case A: browser-uploaded ARM overwrites src.reg then fails _validate_selector_result.
    img_a = epImage(str(evt), str(src), str(bkg))
    session_evt = _write_test_evt(tmp_path / 'session_wxt.evt', instrument='WXT')

    def fake_select_uploaded_arm(*args, **kwargs):

        sess = RegionSession(
            str(session_evt),
            regfile=str(src),
            bkregfile=str(bkg),
            allow_browse_dir=str(tmp_path),
            output_dir=str(tmp_path),
        )
        sess.upload_overlay_text('physical\n-box(310,310,10,10,0)\n', name='arm.reg', role='arm')

        return sess.save_regions(
            {
                'src_regions': {
                    'coord_sys': 'physical',
                    'shapes': [{'kind': 'circle', 'params': [330, 330, 20], 'include': True}],
                },
                'bkg_regions': {
                    'coord_sys': 'physical',
                    'shapes': [{'kind': 'annulus', 'params': [300, 300, 40, 80], 'include': True}],
                },
                'arm': True,
            },
            complete=True,
        )

    monkeypatch.setattr(ra, 'select_region', fake_select_uploaded_arm)
    with pytest.raises(RuntimeError, match='browser-uploaded'):
        img_a.edit_region()

    assert '330' in src.read_text(encoding='utf-8')
    assert '.prev_src.reg' in img_a.regfile
    with open(img_a.regfile, encoding='utf-8') as fh:
        assert fh.read() == old_src_text

    # Case B: 1st Save overwrote src.reg, 2nd Save & Finish targeted src_v2.reg, xselect failed.
    src.write_text(old_src_text, encoding='utf-8')
    bkg.write_text(bkg_text, encoding='utf-8')
    img_b = epImage(str(evt), str(src), str(bkg))
    state['fail'] = True

    def fake_two_step_save(*args, **kwargs):

        src.write_text(new_src_text, encoding='utf-8')
        src_v2.write_text(new_src_text, encoding='utf-8')

        return {
            'saved': True,
            'completed': True,
            'regfile': str(src_v2),
            'bkregfile': str(bkg),
            'arm': False,
        }

    monkeypatch.setattr(ra, 'select_region', fake_two_step_save)
    with pytest.raises(RuntimeError, match=r'\.prev_src\.reg'):
        img_b.edit_region()

    assert src.read_text(encoding='utf-8') == new_src_text
    assert src_v2.read_text(encoding='utf-8') == new_src_text
    assert '.prev_src.reg' in img_b.regfile
    with open(img_b.regfile, encoding='utf-8') as fh:
        assert fh.read() == old_src_text


def test_commit_stage_keyboard_interrupt_and_swift_corr_failure_atomic(tmp_path, monkeypatch):
    """Roll back on KeyboardInterrupt and handle Swift corr failures atomically."""

    from heapy.pipe import image as image_mod
    from heapy.pipe.image import swiftImage

    evt = tmp_path / 'sw.evt'
    src = tmp_path / 'src.reg'
    src2 = tmp_path / 'src2.reg'
    bkg = tmp_path / 'bkg.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    old_src_text = 'physical\ncircle(500,500,20)\n'
    new_src_text = 'physical\ncircle(530,530,20)\n'
    for path in (src, src2, bkg, att, xhd):
        path.write_text(old_src_text, encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, swiftImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = swiftImage(str(evt), str(src), str(bkg), str(att), str(xhd), 'pc')
    corr_path = tmp_path / 'pc_curve' / 'src.corr'
    corr_path.write_text('old corr', encoding='utf-8')
    img.lc_rebin_list = np.array([[0.0, 2.0]])

    live_paths = [
        img.src_curvefile,
        img.bkg_curvefile,
        img.src_specfile,
        img.bkg_specfile,
        img.src_evtfile,
        img.bkg_evtfile,
    ]
    old_bytes = {path: _read_bytes(path) for path in live_paths}

    # Case A: KeyboardInterrupt on 4th live os.replace must restore all 6 files and bind snapshot.
    state['tag'] = b'new'
    state['src_bs'] = 9.0
    orig_replace = image_mod.os.replace

    def interrupt_fourth_replace(src_p, dst_p):

        if dst_p.endswith('bkg.pi') and '.bak_' not in src_p:
            raise KeyboardInterrupt('simulated ctrl-c')

        return orig_replace(src_p, dst_p)

    def overwrite_same_src(*args, **kwargs):

        src.write_text(new_src_text, encoding='utf-8')

        return {
            'saved': True,
            'completed': True,
            'regfile': str(src),
            'bkregfile': str(bkg),
            'arm': False,
        }

    monkeypatch.setattr(image_mod.os, 'replace', interrupt_fourth_replace)
    monkeypatch.setattr(ra, 'select_region', overwrite_same_src)
    with pytest.raises(KeyboardInterrupt):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert corr_path.read_text(encoding='utf-8') == 'old corr'
    assert hasattr(img, 'lc_rebin_list')
    assert '.prev_src.reg' in img.regfile
    with open(img.regfile, encoding='utf-8') as fh:
        assert fh.read() == old_src_text

    # Case B1: failure moving src.corr out of live path rolls back all 6 files atomically.
    def fail_corr_move(src_p, dst_p):

        if src_p == str(corr_path):
            raise PermissionError('corr file locked')

        return orig_replace(src_p, dst_p)

    monkeypatch.setattr(image_mod.os, 'replace', fail_corr_move)
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src2),
            'bkregfile': str(bkg),
            'arm': False,
        },
    )
    with pytest.raises(RuntimeError, match='corr file locked'):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert corr_path.read_text(encoding='utf-8') == 'old corr'
    assert img.src_backscale == pytest.approx(1.0)
    assert hasattr(img, 'lc_rebin_list')

    # Case B2: post-commit temp backup unlink failure warns without rolling back committed state.
    monkeypatch.setattr(image_mod.os, 'replace', orig_replace)
    orig_remove = image_mod.os.remove

    def fail_bak_remove(path):

        if '.src.corr.bak_' in os.path.basename(path):
            raise PermissionError('simulated temp backup unlink failure')

        return orig_remove(path)

    monkeypatch.setattr(image_mod.os, 'remove', fail_bak_remove)
    with pytest.warns(UserWarning, match='temporary commit files'):
        assert img.edit_region() is True

    assert not corr_path.exists()
    assert img.regfile == str(src2.resolve())
    assert img.src_backscale == pytest.approx(9.0)
    assert not hasattr(img, 'lc_rebin_list')


def test_commit_stage_interrupt_after_replace_succeeds_restores_all_files(tmp_path, monkeypatch):
    """Restore all 6 files and Swift corr when interrupted after os.replace."""

    from heapy.pipe import image as image_mod
    from heapy.pipe.image import swiftImage

    evt = tmp_path / 'sw_post_replace.evt'
    src = tmp_path / 'src.reg'
    bkg = tmp_path / 'bkg.reg'
    att = tmp_path / 'att.fits'
    xhd = tmp_path / 'xhd.fits'
    old_src_text = 'physical\ncircle(500,500,20)\n'
    new_src_text = 'physical\ncircle(530,530,20)\n'
    for path in (src, bkg, att, xhd):
        path.write_text(old_src_text, encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(evt, ts, np.full(20, 100), tstart=100.0, gtis=[[100.0, 120.0]])
    state = _install_image_fake_xselect(monkeypatch, swiftImage, ts, ts, src_bs=1.0, bkg_bs=4.0)
    img = swiftImage(str(evt), str(src), str(bkg), str(att), str(xhd), 'pc')
    corr_path = tmp_path / 'pc_curve' / 'src.corr'
    corr_path.write_text('old corr', encoding='utf-8')
    img.lc_rebin_list = np.array([[0.0, 2.0]])

    live_paths = [
        img.src_curvefile,
        img.bkg_curvefile,
        img.src_specfile,
        img.bkg_specfile,
        img.src_evtfile,
        img.bkg_evtfile,
    ]
    old_bytes = {path: _read_bytes(path) for path in live_paths}

    state['tag'] = b'new'
    state['src_bs'] = 2.0
    state['bkg_bs'] = 8.0
    orig_replace = image_mod.os.replace

    # Case 1: real os.replace of 4th target (bkg.pi) SUCCEEDS, then KeyboardInterrupt fires.
    def interrupt_after_fourth_replace(src_p, dst_p):

        orig_replace(src_p, dst_p)
        if dst_p.endswith('bkg.pi') and '.bak_' not in src_p:
            raise KeyboardInterrupt('interrupt immediately after 4th replace')

    def overwrite_src(*args, **kwargs):

        src.write_text(new_src_text, encoding='utf-8')

        return {
            'saved': True,
            'completed': True,
            'regfile': str(src),
            'bkregfile': str(bkg),
            'arm': False,
        }

    monkeypatch.setattr(image_mod.os, 'replace', interrupt_after_fourth_replace)
    monkeypatch.setattr(ra, 'select_region', overwrite_src)
    with pytest.raises(KeyboardInterrupt, match='after 4th replace'):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert corr_path.read_text(encoding='utf-8') == 'old corr'
    assert img.bkg_backscale == pytest.approx(4.0)
    assert hasattr(img, 'lc_rebin_list')
    assert '.prev_src.reg' in img.regfile
    with open(img.regfile, encoding='utf-8') as fh:
        assert fh.read() == old_src_text

    # Case 2: real os.replace moving src.corr out SUCCEEDS, then KeyboardInterrupt fires.
    def interrupt_after_corr_move(src_p, dst_p):

        orig_replace(src_p, dst_p)
        if src_p == str(corr_path):
            raise KeyboardInterrupt('interrupt immediately after corr move')

    monkeypatch.setattr(image_mod.os, 'replace', interrupt_after_corr_move)
    with pytest.raises(KeyboardInterrupt, match='after corr move'):
        img.edit_region()

    for path in live_paths:
        assert _read_bytes(path) == old_bytes[path]
    assert corr_path.read_text(encoding='utf-8') == 'old corr'
    assert img.bkg_backscale == pytest.approx(4.0)
    assert hasattr(img, 'lc_rebin_list')
    for out_dir in {os.path.dirname(path) for path in live_paths}:
        leftovers = [name for name in os.listdir(out_dir) if '.bak_' in name or '.staged_' in name]
        assert leftovers == []


def test_ep_image_wxt_does_not_force_fxt_psf_and_candidate_cwd_isolated(tmp_path, monkeypatch):
    """Do not force FXT PSF for WXT via epImage and isolate candidate xselect cwd."""

    from heapy.pipe.image import epImage

    wxt_evt = _write_test_evt(tmp_path / 'wxt.evt', instrument='WXT', datamode='IMAGING')
    fxt_evt = _write_test_evt(tmp_path / 'fxt.evt', instrument='FXTA', datamode='FF')
    src = tmp_path / 'src.reg'
    src2 = tmp_path / 'src2.reg'
    bkg = tmp_path / 'bkg.reg'
    for path in (src, src2, bkg):
        path.write_text('physical\ncircle(300,300,20)\n', encoding='utf-8')

    ts = np.linspace(100.0, 120.0, 20)
    state = _install_image_fake_xselect(monkeypatch, epImage, ts, ts)
    observed_cwds = []
    orig_fake_xsel = epImage._run_xselect

    def spy_xselect(commands, cwd=None):

        observed_cwds.append(cwd)

        return orig_fake_xsel(commands, cwd=cwd)

    monkeypatch.setattr(epImage, '_run_xselect', staticmethod(spy_xselect))

    wxt_img = epImage(str(wxt_evt), str(src), str(bkg))
    assert 'psf_params' not in wxt_img._get_selector_defaults()
    assert 'psf_params' not in epImage._get_init_selector_defaults({})

    # Opening RegionSession with epImage defaults must disable PSF for WXT and enable for FXT.
    wxt_sess = RegionSession(str(wxt_evt), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    fxt_sess = RegionSession(str(fxt_evt), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    assert wxt_sess.build_meta()['has_default_psf'] is False
    assert fxt_sess.build_meta()['has_default_psf'] is True

    observed_cwds.clear()
    monkeypatch.setattr(
        ra,
        'select_region',
        lambda *args, **kwargs: {
            'saved': True,
            'completed': True,
            'regfile': str(src2),
            'bkregfile': str(bkg),
            'arm': False,
        },
    )
    assert wxt_img.edit_region() is True
    assert len(observed_cwds) == 1
    assert observed_cwds[0] is not None
    assert os.path.basename(observed_cwds[0]).startswith('heapy_xsel_')
    assert state['calls']


def test_from_fxtobs_interactive_save_roundtrips_with_real_ep_retrieve(tmp_path, monkeypatch):
    """Save FXT default region filenames that real epRetrieve.from_fxtobs finds again."""

    from heapy.data.retrieve import epRetrieve
    from heapy.pipe.image import epImage

    obs_root = tmp_path / 'ep_fxt'
    obs_dir = obs_root / '08500000108'
    obs_dir.mkdir(parents=True)

    fxt_evt = obs_dir / 'fxt_a_08500000108_ff_04_po_cl.fits'
    (obs_dir / 'fxt_a_08500000108.rmf').write_text('dummy\n', encoding='utf-8')
    (obs_dir / 'fxt_a_08500000108.arf').write_text('dummy\n', encoding='utf-8')
    ts = np.linspace(100.0, 120.0, 20)
    _write_image_evt_stub(fxt_evt, ts, np.full(20, 100), tstart=100.0)
    _install_image_fake_xselect(monkeypatch, epImage, ts, ts)

    def fake_select(*args, **kwargs):

        reg_out = kwargs['regfile']
        bkg_out = kwargs['bkregfile']
        with open(reg_out, 'w', encoding='utf-8') as fh:
            fh.write('physical\ncircle(300,300,20)\n')
        with open(bkg_out, 'w', encoding='utf-8') as fh:
            fh.write('physical\nannulus(300,300,40,80)\n')

        return {
            'saved': True,
            'completed': True,
            'regfile': reg_out,
            'bkregfile': bkg_out,
            'arm': False,
        }

    monkeypatch.setattr(ra, 'select_region', fake_select)
    img1 = epImage.from_fxtobs('08500000108', 'a', datapath=str(obs_root), interactive=True)
    assert img1.regfile.endswith('fxt_a_08500000108_ff_04_po_src.reg')
    assert img1.bkregfile.endswith('fxt_a_08500000108_ff_04_po_bkg.reg')

    rtv = epRetrieve.from_fxtobs('08500000108', 'a', datapath=str(obs_root))
    assert rtv.rtv_res['reg'] == img1.regfile
    assert rtv.rtv_res['bkreg'] == img1.bkregfile

    img2 = epImage.from_fxtobs('08500000108', 'a', datapath=str(obs_root), interactive=False)
    assert img2.regfile == img1.regfile
    assert img2.bkregfile == img1.bkregfile
