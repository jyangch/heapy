"""Unit and integration tests for the loopback region-selector HTTP app."""

import base64
import gzip
import http.client
import json
import re
import subprocess
import sys
import threading
import urllib.parse

from astropy.io import fits
import numpy as np
import pytest

from heapy.region import app as ra
from heapy.region.__main__ import main
from heapy.region.app import RegionHTTPServer, RegionSession, select_region
from heapy.region.ds9 import read_ds9_region_file
from heapy.region.geometry import RegionSet, RegionShape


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


def _http_request(port, method, path, *, headers=None, body=None, host='127.0.0.1'):
    """Send one raw HTTP request to a loopback test server."""

    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        req_headers = dict(headers or {})
        if 'Host' not in req_headers:
            req_headers['Host'] = f'{host}:{port}'
        payload = body
        if isinstance(body, (dict, list)):
            payload = json.dumps(body).encode('utf-8')
            req_headers.setdefault('Content-Type', 'application/json')
        elif isinstance(body, str):
            payload = body.encode('utf-8')
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}

        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _start_test_server(session):
    """Start a RegionHTTPServer on an ephemeral loopback port in a daemon thread."""

    server = RegionHTTPServer(('127.0.0.1', 0), session)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True
    )
    thread.start()

    return server, thread


def _stop_test_server(server, thread):
    """Cleanly stop and join a test RegionHTTPServer from the caller thread."""

    server.shutdown()
    server.server_close()
    thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_server_rejects_non_loopback_missing_token_and_cross_origin(tmp_path):
    """Enforce loopback, token, Host/Origin checks, and GET without Origin."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    with pytest.raises(ValueError, match='loopback'):
        select_region(str(evt_path), host='0.0.0.0', open_browser=False)

    session = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        token_hdr = {'X-Heapy-Token': session.token}

        status, _, _ = _http_request(port, 'GET', '/api/meta')
        assert status == 403

        status, _, _ = _http_request(port, 'GET', '/api/meta', headers={'X-Heapy-Token': 'bad'})
        assert status == 403

        status, _, _ = _http_request(port, 'GET', '/api/meta', headers={'X-Heapy-Token': '\xe9bad'})
        assert status == 403

        status, _, _ = _http_request(
            port,
            'GET',
            '/api/meta',
            headers={**token_hdr, 'Origin': 'https://evil.example'},
        )
        assert status == 403

        status, _, _ = _http_request(
            port,
            'GET',
            '/api/meta',
            headers={**token_hdr, 'Sec-Fetch-Site': 'cross-site'},
        )
        assert status == 403

        status, _, _ = _http_request(
            port,
            'GET',
            '/api/meta',
            headers={**token_hdr, 'Host': 'evil.example:8765'},
        )
        assert status == 403

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/cancel',
            headers={**token_hdr, 'Origin': f'http://127.0.0.1:{port + 1}'},
            body={},
        )
        assert status == 403

        status, _, raw = _http_request(port, 'GET', '/api/meta', headers=token_hdr)
        assert status == 200
        meta = json.loads(raw.decode('utf-8'))
        assert meta['instrument'] == 'FXT'
        assert meta['n_events'] == 200

        status, _, _ = _http_request(port, 'GET', '/static/../region.py')
        assert status == 403
    finally:
        _stop_test_server(server, thread)


def test_sandbox_separates_read_browse_and_write_and_blocks_overwrite_hazards(tmp_path):
    """Enforce split read/write sandboxes, upload caps, and overwrite protections."""

    browse_dir = tmp_path / 'browse'
    browse_sibling = tmp_path / 'browse_evil'
    out_dir = tmp_path / 'output'
    out_sibling = tmp_path / 'output_evil'
    outside_dir = tmp_path / 'outside'
    for d in (browse_dir, browse_sibling, out_dir, out_sibling, outside_dir):
        d.mkdir()

    evt_path = _write_test_evt(browse_dir / 'obs.evt')
    allowed_ov = browse_dir / 'ref.reg'
    allowed_ov.write_text('physical\ncircle(250,250,15) # text={Ref1}\n', encoding='utf-8')
    secret_reg = outside_dir / 'secret.reg'
    secret_reg.write_text('physical\ncircle(100,100,10)\n', encoding='utf-8')
    sibling_read_reg = browse_sibling / 'sib.reg'
    sibling_read_reg.write_text('physical\ncircle(120,120,10)\n', encoding='utf-8')
    arm_reg = out_dir / 'arm.reg'
    arm_reg.write_text('physical\n-box(100,100,20,20,0)\n', encoding='utf-8')
    explicit_src = outside_dir / 'explicit_src.reg'
    explicit_src.write_text('physical\ncircle(300,300,20)\n', encoding='utf-8')
    startup_ov_in_out = out_dir / 'startup_ov.reg'
    startup_ov_in_out.write_text('physical\ncircle(210,210,10)\n', encoding='utf-8')
    escape_read_link = browse_dir / 'escape_read.reg'
    escape_read_link.symlink_to(secret_reg)
    escape_write_link = out_dir / 'escape_write.reg'
    escape_write_link.symlink_to(outside_dir / 'target_outside.reg')

    session = RegionSession(
        str(evt_path),
        regfile=str(explicit_src),
        overlays=[str(startup_ov_in_out)],
        armregfile=str(arm_reg),
        arm=True,
        allow_browse_dir=str(browse_dir),
        output_dir=str(out_dir),
    )
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}

        status, _, _ = _http_request(port, 'GET', '/api/browse?dir=../outside', headers=headers)
        assert status == 403

        status, _, _ = _http_request(
            port, 'GET', f'/api/browse?dir={browse_sibling}', headers=headers
        )
        assert status == 403

        status, _, raw = _http_request(port, 'GET', '/api/browse', headers=headers)
        assert status == 200
        browse_data = json.loads(raw.decode('utf-8'))
        names = [item['name'] for item in browse_data['files']]
        assert 'ref.reg' in names
        assert 'escape_read.reg' not in names
        assert 'obs.evt' not in names

        for bad_ov in (secret_reg, '../outside/secret.reg', sibling_read_reg, escape_read_link):
            status, _, _ = _http_request(
                port,
                'POST',
                '/api/overlay/load',
                headers=headers,
                body={'path': str(bad_ov)},
            )
            assert status == 403

        status, _, raw = _http_request(
            port,
            'POST',
            '/api/overlay/load',
            headers=headers,
            body={'path': str(allowed_ov)},
        )
        assert status == 200
        ov_data = json.loads(raw.decode('utf-8'))
        assert ov_data['overlay']['regions']['shapes'][0]['label'] == 'Ref1'

        src_dict = _make_circle_set(300.0, 300.0, 20.0).to_dict()
        bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(outside_dir / 'other.reg'),
                'bkregfile': str(out_dir / 'bkg.reg'),
            },
        )
        assert status == 403

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(out_dir / 'src.txt'),
                'bkregfile': str(out_dir / 'bkg.reg'),
            },
        )
        assert status == 400

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(out_dir / 'same.reg'),
                'bkregfile': str(out_dir / 'same.reg'),
            },
        )
        assert status == 400

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(out_dir / 'src.reg'),
                'bkregfile': str(arm_reg),
            },
        )
        assert status == 403

        # startup overlay inside output_dir must be write-protected from /api/save
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(out_dir / 'src.reg'),
                'bkregfile': str(startup_ov_in_out),
            },
        )
        assert status == 403

        # sibling prefix dir and symlink escaping output_dir must be rejected
        for bad_target in (out_sibling / 'sib.reg', escape_write_link):
            status, _, _ = _http_request(
                port,
                'POST',
                '/api/save',
                headers=headers,
                body={
                    'src_regions': src_dict,
                    'bkg_regions': bkg_dict,
                    'regfile': str(bad_target),
                    'bkregfile': str(out_dir / 'bkg.reg'),
                },
            )
            assert status == 403

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': src_dict,
                'bkg_regions': bkg_dict,
                'regfile': str(explicit_src),
                'bkregfile': str(out_dir / 'bkg.reg'),
            },
        )
        assert status == 200
        assert (out_dir / 'bkg.reg').exists()

        big_text = '#' + ('a' * (5 * 1024 * 1024 + 10))
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={'name': 'big.reg', 'text': big_text},
        )
        assert status == 413

        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5.0)
        try:
            conn.putrequest('POST', '/api/overlay/upload')
            conn.putheader('Host', f'127.0.0.1:{port}')
            conn.putheader('X-Heapy-Token', session.token)
            conn.putheader('Content-Type', 'text/plain')
            conn.putheader('X-Overlay-Name', 'raw.reg')
            conn.putheader('Content-Length', str(5 * 1024 * 1024 + 10))
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 413
        finally:
            conn.close()

        many_shapes = 'physical\n' + '\n'.join(f'circle({10 + i % 100},100,1)' for i in range(2001))
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={'name': 'many.reg', 'text': many_shapes},
        )
        assert status == 400

        # valid memory-only upload must succeed without creating any file
        before_files = set(tmp_path.rglob('*'))
        valid_up = 'physical\npoint(10,10)\ncircle(200,200,12) # text={Up}\n'
        status, _, raw = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={'name': 'up.reg', 'text': valid_up},
        )
        assert status == 200
        assert set(tmp_path.rglob('*')) == before_files
        up_data = json.loads(raw.decode('utf-8'))
        assert up_data['overlay']['source'] == 'upload'
        assert up_data['overlay']['regions']['has_unsupported'] is True
    finally:
        _stop_test_server(server, thread)


def test_saved_snapshot_contract_for_save_then_unsaved_edit_then_cancel(tmp_path, monkeypatch):
    """Return saved snapshot A after unsaved preview B and cancel or Ctrl+C."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    src_path = tmp_path / 'src.reg'
    bkg_path = tmp_path / 'bkg.reg'
    state_a = _make_circle_set(300.0, 300.0, 20.0).to_dict()
    state_b = _make_circle_set(350.0, 350.0, 40.0).to_dict()
    bkg_state = _make_circle_set(450.0, 450.0, 30.0).to_dict()

    for exit_mode in ('cancel', 'keyboard_interrupt'):
        session = RegionSession(
            str(evt_path),
            regfile=str(src_path),
            bkregfile=str(bkg_path),
            allow_browse_dir=str(tmp_path),
            output_dir=str(tmp_path),
        )
        server, thread = _start_test_server(session)
        try:
            port = server.server_port
            headers = {'X-Heapy-Token': session.token}

            status, _, _ = _http_request(
                port,
                'POST',
                '/api/save',
                headers=headers,
                body={'src_regions': state_a, 'bkg_regions': bkg_state},
            )
            assert status == 200

            status, _, raw = _http_request(
                port,
                'POST',
                '/api/preview',
                headers=headers,
                body={'src_regions': state_b, 'bkg_regions': bkg_state, 'request_id': 9},
            )
            assert status == 200
            prev = json.loads(raw.decode('utf-8'))
            assert prev['request_id'] == 9

            if exit_mode == 'cancel':
                status, _, _ = _http_request(port, 'POST', '/api/cancel', headers=headers, body={})
                assert status == 200
                assert session.done_event.is_set()
        finally:
            _stop_test_server(server, thread)

        res = session.build_result_snapshot()
        assert res['saved'] is True
        assert res['completed'] is False
        assert res['src_regions']['shapes'] == state_a['shapes']
        assert res['regfile'] == str(src_path)
        assert res['bkregfile'] == str(bkg_path)

    # verify KeyboardInterrupt inside select_region() preserves saved snapshot A and joins cleanly
    captured = {}
    orig_wait = threading.Event.wait

    def fake_wait(self, timeout=None):

        if self is not captured.get('done_event'):
            return orig_wait(self, timeout=timeout)

        port = captured['port']
        headers = {'X-Heapy-Token': captured['token']}
        _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={'src_regions': state_a, 'bkg_regions': bkg_state},
        )
        _http_request(
            port,
            'POST',
            '/api/preview',
            headers=headers,
            body={'src_regions': state_b, 'bkg_regions': bkg_state},
        )
        raise KeyboardInterrupt

    orig_server_cls = ra.RegionHTTPServer

    class SpyServer(orig_server_cls):
        def __init__(self, server_address, session_obj):

            super().__init__(server_address, session_obj)
            captured['port'] = self.server_port
            captured['token'] = session_obj.token
            captured['done_event'] = session_obj.done_event

    monkeypatch.setattr(ra, 'RegionHTTPServer', SpyServer)
    monkeypatch.setattr(threading.Event, 'wait', fake_wait)
    try:
        res_ki = select_region(
            str(evt_path),
            regfile=str(src_path),
            bkregfile=str(bkg_path),
            open_browser=False,
        )
    finally:
        monkeypatch.setattr(threading.Event, 'wait', orig_wait)

    assert res_ki['saved'] is True
    assert res_ki['completed'] is False
    assert res_ki['src_regions']['shapes'] == state_a['shapes']
    live_http = [t for t in threading.enumerate() if t.name == 'heapy-region-http']
    assert live_http == []


def test_complete_and_never_saved_cancel_contracts(tmp_path):
    """Verify complete, unsaved cancel, and idle_timeout exit contracts."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    src_path = tmp_path / 'done_src.reg'
    bkg_path = tmp_path / 'done_bkg.reg'
    src_dict = _make_circle_set(300.0, 300.0, 20.0).to_dict()
    bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()

    session = RegionSession(
        str(evt_path),
        regfile=str(src_path),
        bkregfile=str(bkg_path),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(session)
    try:
        headers = {'X-Heapy-Token': session.token}
        status, _, raw = _http_request(
            server.server_port,
            'POST',
            '/api/complete',
            headers=headers,
            body={'src_regions': src_dict, 'bkg_regions': bkg_dict},
        )
        assert status == 200
        body = json.loads(raw.decode('utf-8'))
        assert body['saved'] is True
        assert body['completed'] is True
        assert session.done_event.is_set()
    finally:
        _stop_test_server(server, thread)

    res = session.build_result_snapshot()
    assert res['saved'] is True
    assert res['completed'] is True
    assert src_path.exists()
    assert bkg_path.exists()
    assert len(read_ds9_region_file(src_path).shapes) == 1

    unsaved_src = tmp_path / 'unsaved_src.reg'
    unsaved_bkg = tmp_path / 'unsaved_bkg.reg'
    cancel_session = RegionSession(
        str(evt_path),
        regfile=str(unsaved_src),
        bkregfile=str(unsaved_bkg),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(cancel_session)
    try:
        headers = {'X-Heapy-Token': cancel_session.token}
        status, _, _ = _http_request(
            server.server_port, 'POST', '/api/cancel', headers=headers, body={}
        )
        assert status == 200
        assert cancel_session.done_event.is_set()
    finally:
        _stop_test_server(server, thread)

    cancel_res = cancel_session.build_result_snapshot()
    assert cancel_res['saved'] is False
    assert cancel_res['completed'] is False
    assert not unsaved_src.exists()
    assert not unsaved_bkg.exists()

    timeout_res = select_region(
        str(evt_path),
        regfile=str(unsaved_src),
        bkregfile=str(unsaved_bkg),
        open_browser=False,
        idle_timeout=0.2,
    )
    assert timeout_res['saved'] is False
    assert timeout_res['completed'] is False
    assert not unsaved_src.exists()
    live_http = [t for t in threading.enumerate() if t.name == 'heapy-region-http']
    assert live_http == []


def test_image_gzip_centroid_arm_purity_and_interleaved_guard(tmp_path):
    """Verify gzip image, centroid, ARM purity, and interleaved save guard."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    bad_arm = tmp_path / 'bad_arm.reg'
    bad_arm.write_text('physical\ncircle(100,100,10)\n-box(100,100,20,20,0)\n', encoding='utf-8')
    with pytest.raises(ValueError, match='exclusion'):
        RegionSession(str(evt_path), armregfile=str(bad_arm))

    interleaved_src = tmp_path / 'interleaved.reg'
    interleaved_src.write_text(
        'physical\ncircle(300,300,30)\n-circle(300,300,5)\ncircle(320,320,10)\n',
        encoding='utf-8',
    )
    bkg_path = tmp_path / 'bkg.reg'
    session = RegionSession(
        str(evt_path),
        regfile=str(interleaved_src),
        bkregfile=str(bkg_path),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}

        status, resp_headers, raw = _http_request(
            port,
            'POST',
            '/api/image',
            headers={**headers, 'Accept-Encoding': 'gzip'},
            body={'max_grid': 64, 'bin_factor': 'auto', 'request_id': 42},
        )
        assert status == 200
        assert resp_headers.get('content-encoding') == 'gzip'
        img_json = json.loads(gzip.decompress(raw).decode('utf-8'))
        assert img_json['request_id'] == 42
        decoded = np.frombuffer(
            gzip.decompress(base64.b64decode(img_json['counts_b64'])), dtype=np.float32
        )
        assert decoded.size == img_json['nx'] * img_json['ny']

        status, _, raw = _http_request(
            port,
            'POST',
            '/api/centroid',
            headers=headers,
            body={'x': 302.0, 'y': 298.0, 'radius': 15.0, 'request_id': 5},
        )
        assert status == 200
        cent = json.loads(raw.decode('utf-8'))
        assert cent['request_id'] == 5
        assert abs(cent['x'] - 300.0) < 5.0
        assert abs(cent['y'] - 300.0) < 5.0

        status, _, raw = _http_request(port, 'GET', '/api/meta', headers=headers)
        meta = json.loads(raw.decode('utf-8'))
        assert meta['src_interleaved_locked'] is True

        bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': meta['src_regions'],
                'bkg_regions': bkg_dict,
                'confirm_canonicalize': False,
            },
        )
        assert status == 409

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': meta['src_regions'],
                'bkg_regions': bkg_dict,
                'confirm_canonicalize': True,
            },
        )
        assert status == 200
        saved_src = read_ds9_region_file(interleaved_src)
        assert saved_src.has_interleaved_order is False
    finally:
        _stop_test_server(server, thread)


def test_cli_help_and_ssh_headless_auto_browser_detection(tmp_path, monkeypatch, capsys):
    """Verify CLI --help, fragment token URL printing, and SSH browser suppression."""

    with pytest.raises(SystemExit) as exc_info:
        main(['--help'])
    assert exc_info.value.code == 0

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    opened = []
    monkeypatch.setattr(ra.webbrowser, 'open', lambda url: opened.append(url))
    monkeypatch.setenv('SSH_CONNECTION', '10.0.0.1 12345 10.0.0.2 22')

    res = select_region(str(evt_path), open_browser='auto', idle_timeout=0.1)
    assert res['saved'] is False
    assert opened == []

    stdout = capsys.readouterr().out
    assert '#token=' in stdout
    assert '?token=' not in stdout
    match = re.search(r'http://127\.0\.0\.1:\d+/#token=([A-Za-z0-9_-]+)', stdout)
    assert match is not None
    parsed = urllib.parse.urlsplit(match.group(0))
    assert parsed.query == ''
    assert parsed.fragment.startswith('token=')


def test_extra_validation_guards_and_strict_json(tmp_path):
    """Verify vertex cap, ARM upload purity, save rejection, and strict JSON."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    session = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}

        status, _, _ = _http_request(port, 'GET', '/')
        assert status in (200, 404)

        coords = ','.join(f'{100.0 + (i % 50):.1f},{100.0 + (i // 50):.1f}' for i in range(501))
        too_many_verts = 'physical\n' + '\n'.join(f'polygon({coords})' for _ in range(200))
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={'name': 'verts.reg', 'text': too_many_verts},
        )
        assert status == 400

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={
                'name': 'bad_arm.reg',
                'role': 'arm',
                'text': 'physical\ncircle(100,100,10)\n',
            },
        )
        assert status == 400

        status, _, raw = _http_request(
            port,
            'POST',
            '/api/overlay/upload',
            headers=headers,
            body={
                'name': 'good_arm.reg',
                'role': 'arm',
                'text': 'physical\n-box(100,100,10,10,0)\n',
            },
        )
        assert status == 200
        assert json.loads(raw.decode('utf-8'))['role'] == 'arm'

        pure_excl = RegionSet(
            shapes=(RegionShape('circle', (300.0, 300.0, 10.0), include=False),),
            coord_sys='physical',
        ).to_dict()
        bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()
        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={'src_regions': pure_excl, 'bkg_regions': bkg_dict},
        )
        assert status == 400

        status, _, raw = _http_request(
            port,
            'POST',
            '/api/preview',
            headers=headers,
            body={'src_regions': pure_excl, 'bkg_regions': bkg_dict, 'request_id': 1},
        )
        assert status == 200
        # strict RFC 8259 parser rejects NaN/Infinity tokens
        parsed = json.loads(
            raw.decode('utf-8'),
            parse_constant=lambda tok: (_ for _ in ()).throw(
                ValueError(f'non-JSON constant {tok}')
            ),
        )
        assert parsed['summary']['significance'] is None
    finally:
        _stop_test_server(server, thread)


def test_runtime_loaded_overlay_is_write_protected_in_shared_dir(tmp_path):
    """Block /api/save from overwriting an overlay loaded via /api/overlay/load."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    ov_path = tmp_path / 'loaded_ref.reg'
    ov_path.write_text('physical\ncircle(220,220,12)\n', encoding='utf-8')
    session = RegionSession(
        str(evt_path),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}
        status, _, _ = _http_request(
            port, 'POST', '/api/overlay/load', headers=headers, body={'path': str(ov_path)}
        )
        assert status == 200

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={
                'src_regions': _make_circle_set(300.0, 300.0, 20.0).to_dict(),
                'bkg_regions': _make_circle_set(450.0, 450.0, 30.0).to_dict(),
                'regfile': str(tmp_path / 'src.reg'),
                'bkregfile': str(ov_path),
            },
        )
        assert status == 403
        assert 'circle(220,220,12)' in ov_path.read_text(encoding='utf-8')
    finally:
        _stop_test_server(server, thread)


def test_non_physical_coord_sys_rejected_and_save_after_complete_conflict(tmp_path):
    """Reject non-physical RegionSet inputs and block /api/save after /api/complete."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    src_path = tmp_path / 'src.reg'
    bkg_path = tmp_path / 'bkg.reg'
    icrs_set = {
        'shapes': [{'kind': 'circle', 'params': [120.0, 25.0, 0.01], 'include': True}],
        'coord_sys': 'icrs',
    }
    phys_src = _make_circle_set(300.0, 300.0, 20.0).to_dict()
    phys_src_alt = _make_circle_set(320.0, 320.0, 25.0).to_dict()
    phys_bkg = _make_circle_set(450.0, 450.0, 30.0).to_dict()

    session = RegionSession(
        str(evt_path),
        regfile=str(src_path),
        bkregfile=str(bkg_path),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/preview',
            headers=headers,
            body={'src_regions': icrs_set, 'bkg_regions': phys_bkg},
        )
        assert status == 400

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={'src_regions': icrs_set, 'bkg_regions': phys_bkg},
        )
        assert status == 400

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/complete',
            headers=headers,
            body={'src_regions': phys_src, 'bkg_regions': phys_bkg},
        )
        assert status == 200

        status, _, _ = _http_request(
            port,
            'POST',
            '/api/save',
            headers=headers,
            body={'src_regions': phys_src_alt, 'bkg_regions': phys_bkg},
        )
        assert status == 409
    finally:
        _stop_test_server(server, thread)

    snapshot = session.build_result_snapshot()
    assert snapshot['saved'] is True
    assert snapshot['completed'] is True
    assert snapshot['src_regions']['shapes'] == phys_src['shapes']


def test_disconnect_on_complete_and_cancel_still_sets_done_event(tmp_path, monkeypatch):
    """Ensure done_event is set even if _send_json raises BrokenPipeError."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    src_dict = _make_circle_set(300.0, 300.0, 20.0).to_dict()
    bkg_dict = _make_circle_set(450.0, 450.0, 30.0).to_dict()

    def raise_broken_pipe(self, *args, **kwargs):

        raise BrokenPipeError('simulated client disconnect')

    monkeypatch.setattr(ra._RegionRequestHandler, '_send_json', raise_broken_pipe)

    complete_session = RegionSession(
        str(evt_path),
        regfile=str(tmp_path / 'c_src.reg'),
        bkregfile=str(tmp_path / 'c_bkg.reg'),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(complete_session)
    try:
        headers = {'X-Heapy-Token': complete_session.token}
        with pytest.raises((ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
            _http_request(
                server.server_port,
                'POST',
                '/api/complete',
                headers=headers,
                body={'src_regions': src_dict, 'bkg_regions': bkg_dict},
            )
    finally:
        _stop_test_server(server, thread)

    assert complete_session.done_event.is_set() is True
    res_complete = complete_session.build_result_snapshot()
    assert res_complete['saved'] is True
    assert res_complete['completed'] is True

    cancel_session = RegionSession(
        str(evt_path),
        regfile=str(tmp_path / 'x_src.reg'),
        bkregfile=str(tmp_path / 'x_bkg.reg'),
        allow_browse_dir=str(tmp_path),
        output_dir=str(tmp_path),
    )
    server, thread = _start_test_server(cancel_session)
    try:
        headers = {'X-Heapy-Token': cancel_session.token}
        with pytest.raises((ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
            _http_request(server.server_port, 'POST', '/api/cancel', headers=headers, body={})
    finally:
        _stop_test_server(server, thread)

    assert cancel_session.done_event.is_set() is True
    assert cancel_session.build_result_snapshot()['saved'] is False


def test_static_ui_assets_served_and_bootstrap_clears_fragment_token(tmp_path):
    """Serve zero-CDN ES module UI assets with CSP and fragment-token bootstrap."""

    evt_path = _write_test_evt(tmp_path / 'obs.evt')
    session = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    server, thread = _start_test_server(session)
    try:
        port = server.server_port

        expected = (
            ('/', 'text/html'),
            ('/static/style.css', 'text/css'),
            ('/static/app.js', 'application/javascript'),
            ('/static/state.js', 'application/javascript'),
            ('/static/api.js', 'application/javascript'),
            ('/static/geometry.js', 'application/javascript'),
            ('/static/canvas.js', 'application/javascript'),
            ('/static/charts.js', 'application/javascript'),
            ('/static/editor.js', 'application/javascript'),
        )
        bodies = {}
        for route, mime_prefix in expected:
            status, headers, raw = _http_request(port, 'GET', route)
            assert status == 200
            assert headers.get('content-type', '').startswith(mime_prefix)
            text = raw.decode('utf-8')
            bodies[route] = text
            if route == '/':
                assert 'content-security-policy' in headers
                assert '<script type="module" src="/static/app.js"></script>' in text
                assert not re.search(
                    r'<(script|link)\b[^>]*\b(?:src|href)\s*=\s*["\']https?://',
                    text,
                    flags=re.IGNORECASE,
                )
                assert not re.search(r'\bon[a-z]+\s*=', text, flags=re.IGNORECASE)
                assert not re.search(r'<script\b(?![^>]*\bsrc=)', text, flags=re.IGNORECASE)

        for text in bodies.values():
            assert 'http://' not in text.lower()
            assert 'https://' not in text.lower()

        api_js = bodies['/static/api.js']
        app_js = bodies['/static/app.js']
        assert 'history.replaceState' in api_js
        assert 'X-Heapy-Token' in api_js
        assert 'DecompressionStream' in api_js
        assert 'request_id' in app_js
    finally:
        _stop_test_server(server, thread)


def test_heapy_region_exports_select_region_and_pipe_init_stays_lazy():
    """Export select_region from heapy.region without eager imports in heapy.pipe."""

    from heapy.region import select_region as exported_select_region

    assert exported_select_region is select_region

    lazy_check = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, heapy.pipe.filter; '
                "assert 'heapy.region' not in sys.modules; "
                "assert 'heapy.region.app' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lazy_check.returncode == 0, lazy_check.stderr or lazy_check.stdout

    module_cli = subprocess.run(
        [sys.executable, '-W', 'error::RuntimeWarning', '-m', 'heapy.region', '--help'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert module_cli.returncode == 0, module_cli.stderr or module_cli.stdout


def test_region_ui_assets_present_and_cli_entry_callable():
    """Verify packaged region UI assets are readable and CLI --help exits 0."""

    from pathlib import Path

    import heapy

    ui_dir = Path(heapy.__file__).resolve().parent / 'region' / 'ui'
    expected_assets = (
        'index.html',
        'style.css',
        'app.js',
        'state.js',
        'api.js',
        'geometry.js',
        'canvas.js',
        'charts.js',
        'editor.js',
    )
    for name in expected_assets:
        asset_path = ui_dir / name
        assert asset_path.is_file(), f'missing region UI asset: {asset_path}'
        content = asset_path.read_text(encoding='utf-8')
        assert len(content) > 0, f'empty region UI asset: {asset_path}'

    assert not (Path(heapy.__file__).resolve().parent / 'refs' / 'region_ui').exists()

    with pytest.raises(SystemExit) as exc_info:
        main(['--help'])
    assert exc_info.value.code == 0


def test_heartbeat_keeps_short_idle_timeout_session_alive(tmp_path, monkeypatch):
    """Verify POST /api/heartbeat auth and idle-timeout keepalive behavior."""

    import time

    evt_path = _write_test_evt(tmp_path / 'hb.evt')
    ready = threading.Event()
    banner_info = {}

    def capture_banner(url, host, port):

        parsed = urllib.parse.urlsplit(url)
        token = urllib.parse.parse_qs(parsed.fragment)['token'][0]
        banner_info['port'] = port
        banner_info['token'] = token
        ready.set()

    monkeypatch.setattr(ra, '_print_session_banner', capture_banner)

    result_holder = {}

    def run_selector():

        result_holder['res'] = select_region(
            str(evt_path),
            open_browser=False,
            idle_timeout=0.3,
        )

    worker = threading.Thread(target=run_selector, daemon=True)
    worker.start()
    assert ready.wait(timeout=3.0)

    port = banner_info['port']
    headers = {'X-Heapy-Token': banner_info['token']}

    status, _, _ = _http_request(port, 'POST', '/api/heartbeat', body={})
    assert status == 403

    status, _, raw = _http_request(port, 'GET', '/api/meta', headers=headers)
    assert status == 200
    assert json.loads(raw.decode('utf-8'))['idle_timeout'] == pytest.approx(0.3)

    # Keep session alive past 0.45 s (> 0.3 s idle_timeout) via periodic heartbeats.
    start = time.monotonic()
    while time.monotonic() - start < 0.5:
        status, _, raw = _http_request(port, 'POST', '/api/heartbeat', headers=headers, body={})
        assert status == 200
        assert json.loads(raw.decode('utf-8')) == {'ok': True}
        assert worker.is_alive()
        time.sleep(0.1)

    status, _, _ = _http_request(port, 'POST', '/api/cancel', headers=headers, body={})
    assert status == 200
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert result_holder['res']['saved'] is False


def test_custom_psf_params_enabled_in_meta_and_disabled_in_wt(tmp_path):
    """Enable PSF overlay metadata when custom psf_params is supplied outside WT mode."""

    wxt_evt = _write_test_evt(tmp_path / 'wxt_psf.evt', instrument='WXT', datamode='IMAGING')
    wt_evt = _write_test_evt(tmp_path / 'xrt_wt_psf.evt', instrument='XRT', datamode='WT')
    custom_psf = (5.0, 1.5, 8.0, 0.1)

    for evt_path, expected_has_psf in ((wxt_evt, True), (wt_evt, False)):
        session = RegionSession(
            str(evt_path),
            psf_params=custom_psf,
            allow_browse_dir=str(tmp_path),
            output_dir=str(tmp_path),
        )
        server, thread = _start_test_server(session)
        try:
            status, _, raw = _http_request(
                server.server_port,
                'GET',
                '/api/meta',
                headers={'X-Heapy-Token': session.token},
            )
            assert status == 200
            meta = json.loads(raw.decode('utf-8'))
            assert meta['has_default_psf'] is expected_has_psf
        finally:
            _stop_test_server(server, thread)


def test_parse_host_header_rejects_non_ascii_digits_with_403(tmp_path):
    """Reject non-ASCII Unicode digits in Host port with 403 instead of 500."""

    assert ra._RegionRequestHandler._parse_host_header('127.0.0.1:\xb2\xb2') == (None, None)

    evt_path = _write_test_evt(tmp_path / 'host.evt')
    session = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    server, thread = _start_test_server(session)
    try:
        status, _, _ = _http_request(
            server.server_port,
            'GET',
            '/api/meta',
            headers={
                'Host': '127.0.0.1:\xb2\xb2',
                'X-Heapy-Token': session.token,
            },
        )
        assert status == 403
    finally:
        _stop_test_server(server, thread)


def test_standalone_region_session_reloads_existing_default_regfiles(tmp_path):
    """Reload already-saved default region files when regfile/bkregfile are omitted."""

    evt_path = _write_test_evt(tmp_path / 'reopen.evt')
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    sess1 = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(out_dir))
    assert len(sess1.src_regions.shapes) == 0
    sess1.save_regions(
        {
            'src_regions': {
                'coord_sys': 'physical',
                'shapes': [{'kind': 'circle', 'params': [301.0, 302.0, 18.0], 'include': True}],
            },
            'bkg_regions': {
                'coord_sys': 'physical',
                'shapes': [
                    {'kind': 'annulus', 'params': [301.0, 302.0, 40.0, 70.0], 'include': True}
                ],
            },
        }
    )

    sess2 = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(out_dir))
    assert len(sess2.src_regions.shapes) == 1
    assert sess2.src_regions.shapes[0].params == pytest.approx((301.0, 302.0, 18.0))
    assert len(sess2.bkg_regions.shapes) == 1
    assert sess2.bkg_regions.shapes[0].params == pytest.approx((301.0, 302.0, 40.0, 70.0))


def test_wcs_meta_canonical_axes_convert_shape_api_and_favicon(tmp_path):
    """Normalize swapped WCS meta, test /api/convert_shape, and serve 204 icon."""

    # Write EVENTS FITS with Y=col 1 (DEC--TAN) and X=col 2 (RA---TAN).
    evt_path = tmp_path / 'swapped_wcs.evt'
    n_evt = 20
    col_y = fits.Column(name='Y', format='1E', array=np.full(n_evt, 300.0, dtype=np.float32))
    col_x = fits.Column(name='X', format='1E', array=np.full(n_evt, 250.0, dtype=np.float32))
    col_t = fits.Column(name='TIME', format='1D', array=np.linspace(1.0, 20.0, n_evt))
    col_pi = fits.Column(name='PI', format='1J', array=np.full(n_evt, 120, dtype=np.int32))
    evt_hdu = fits.BinTableHDU.from_columns([col_y, col_x, col_t, col_pi], name='EVENTS')
    evt_hdu.header['TCTYP1'] = 'DEC--TAN'
    evt_hdu.header['TCRPX1'] = 300.0
    evt_hdu.header['TCRVL1'] = -8.0
    evt_hdu.header['TCDLT1'] = 0.002
    evt_hdu.header['TLMIN1'] = 1
    evt_hdu.header['TLMAX1'] = 600
    evt_hdu.header['TCTYP2'] = 'RA---TAN'
    evt_hdu.header['TCRPX2'] = 250.0
    evt_hdu.header['TCRVL2'] = 75.0
    evt_hdu.header['TCDLT2'] = -0.002
    evt_hdu.header['TLMIN2'] = 1
    evt_hdu.header['TLMAX2'] = 600
    evt_hdu.header['RADESYS'] = 'ICRS'
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='1D', array=np.array([0.0])),
            fits.Column(name='STOP', format='1D', array=np.array([25.0])),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), evt_hdu, gti_hdu]).writeto(evt_path, overwrite=True)

    session = RegionSession(str(evt_path), allow_browse_dir=str(tmp_path), output_dir=str(tmp_path))
    server, thread = _start_test_server(session)
    try:
        port = server.server_port
        headers = {'X-Heapy-Token': session.token}

        # P2-1: /favicon.ico returns 204 instead of 404.
        fav_status, _, _ = _http_request(port, 'GET', '/favicon.ico')
        assert fav_status == 204

        # P1-4A: /api/meta normalizes crpix to [X, Y] and crval to [RA, Dec].
        status, _, raw = _http_request(port, 'GET', '/api/meta', headers=headers)
        assert status == 200
        meta = json.loads(raw.decode('utf-8'))
        assert meta['wcs']['crpix'] == pytest.approx([250.0, 300.0])
        assert meta['wcs']['crval'] == pytest.approx([75.0, -8.0])

        # P1-8B: /api/convert_shape round-trips circle with HMS/DMS + arcsec and polygon/box.
        status, _, raw = _http_request(
            port,
            'POST',
            '/api/convert_shape',
            headers=headers,
            body={
                'mode': 'to_physical',
                'kind': 'circle',
                'coord_sys': 'icrs',
                'sky': {'ra': '05:00:00.00', 'dec': '-08:00:00.0', 'r_arcsec': '36"'},
                'include': True,
                'label': 'src1',
            },
        )
        assert status == 200
        conv = json.loads(raw.decode('utf-8'))
        assert conv['shape']['params'] == pytest.approx([250.0, 300.0, 5.0], abs=1e-3)
        assert conv['sky']['ra_deg'] == pytest.approx(75.0, abs=1e-5)
        assert conv['sky']['dec_deg'] == pytest.approx(-8.0, abs=1e-5)
        assert conv['sky']['r_arcsec'] == pytest.approx(36.0, abs=1e-2)

        status, _, raw = _http_request(
            port,
            'POST',
            '/api/convert_shape',
            headers=headers,
            body={
                'mode': 'to_sky',
                'coord_sys': 'fk5',
                'shape': {'kind': 'box', 'params': [250.0, 300.0, 10.0, 20.0, 15.0]},
            },
        )
        assert status == 200
        box_sky = json.loads(raw.decode('utf-8'))
        assert box_sky['sky']['w_arcsec'] == pytest.approx(72.0, rel=1e-2)
        assert box_sky['sky']['h_arcsec'] == pytest.approx(144.0, rel=1e-2)

        # Invalid declination must return HTTP 400.
        bad_status, _, _ = _http_request(
            port,
            'POST',
            '/api/convert_shape',
            headers=headers,
            body={
                'mode': 'to_physical',
                'kind': 'circle',
                'coord_sys': 'icrs',
                'sky': {'ra': '75.0', 'dec': '120.0', 'r_arcsec': 30.0},
            },
        )
        assert bad_status == 400
    finally:
        _stop_test_server(server, thread)
