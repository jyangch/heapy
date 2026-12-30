"""Regression tests for heapy.data.retrieve."""

from contextlib import contextmanager
import gzip
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import warnings

import pytest

import heapy.data.filefinder as filefinder_mod
import heapy.data.retrieve as rtv_mod
from heapy.data.retrieve import (
    Retrieve,
    epRetrieve,
    gbmRetrieve,
    gecamRetrieve,
    gridRetrieve,
    swiftRetrieve,
)


def test_retrieve_uses_heapy_data_dir_and_drops_pandas(tmp_path, monkeypatch):
    """Verify default datapath honors HEAPY_DATA_DIR/~/Data without pandas."""

    assert not hasattr(rtv_mod, 'pd')

    monkeypatch.setenv('HEAPY_DATA_DIR', str(tmp_path))
    obs_dir = tmp_path / 'ep' / 'FXT' / 'obs001'
    obs_dir.mkdir(parents=True)
    (obs_dir / 'fxt_A_001_cl.fits').write_bytes(b'evt')

    rtv = epRetrieve.from_fxtobs('obs001', 'A')
    assert 'satellite' not in rtv.rtv_res and 'satelite' not in rtv.rtv_res
    assert rtv.rtv_res['evt'] == str(obs_dir / 'fxt_A_001_cl.fits')

    monkeypatch.delenv('HEAPY_DATA_DIR', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    obs_dir2 = tmp_path / 'Data' / 'ep' / 'FXT' / 'obs002'
    obs_dir2.mkdir(parents=True)
    (obs_dir2 / 'fxt_A_002_cl.fits').write_bytes(b'evt2')
    rtv2 = epRetrieve.from_fxtobs('obs002', 'A')
    assert rtv2.rtv_res['evt'] == str(obs_dir2 / 'fxt_A_002_cl.fits')


def test_grid_cross_midnight_gecam_burst_and_t1_t2_validation(tmp_path):
    """Verify midnight grid spans, GECAM burst parsing, and t1 > t2 errors."""

    for day in ('01', '02'):
        day_dir = tmp_path / 'grid' / '2024' / '01' / day
        day_dir.mkdir(parents=True)
        (day_dir / f'grid_tte_2401{day}_00.fits').write_bytes(b'tte')
        (day_dir / f'grid_det0_2401{day}.rsp').write_bytes(b'rsp')

    rtv = gridRetrieve.from_utc(
        '2024-01-02T00:00:00', t1=-300, t2=300, det='0', datapath=str(tmp_path / 'grid')
    )
    assert len(rtv.rtv_res['tte']) == 2
    assert all(path is not None for path in rtv.rtv_res['tte'])
    assert len(rtv.rtv_res['rsp']) == 2

    with pytest.raises(ValueError, match='detector'):
        gridRetrieve.from_utc(
            '2024-01-02T00:00:00', t1=-10, t2=10, det='9', datapath=str(tmp_path / 'grid')
        )

    with pytest.raises(ValueError, match='t1'):
        gridRetrieve.from_utc(
            '2024-01-02T00:00:00', t1=100, t2=-100, det='0', datapath=str(tmp_path / 'grid')
        )
    with pytest.raises(ValueError, match='t1'):
        gbmRetrieve.from_utc(
            '2024-01-02T00:00:00',
            t1=100,
            t2=-100,
            datapath=str(tmp_path),
            skip_tte=True,
            skip_poshist=True,
        )
    with pytest.raises(ValueError, match='t1'):
        gecamRetrieve.from_utc('2024-01-02T00:00:00', t1=100, t2=-100, datapath=str(tmp_path))

    gecam_dir = tmp_path / 'gecam' / '2024' / '01' / 'GRB240101A'
    gecam_dir.mkdir(parents=True)
    evt_path = gecam_dir / 'g_evt_GRB240101A_v01.fits'
    evt_path.write_bytes(b'gecam')
    grtv = gecamRetrieve.from_burst('GRB240101A', datapath=str(tmp_path / 'gecam'))
    assert grtv.rtv_res['grd_evt'] == str(evt_path)


def test_ep_wxt_ds9_header_parsing_and_swift_atomic_decompression(tmp_path):
    """Verify epRetrieve DS9 comments/None handling and swift atomic gunzip."""

    empty_wxt = tmp_path / 'wxt_empty' / 'obs0'
    empty_wxt.mkdir(parents=True)
    with pytest.warns(UserWarning):
        rtv_empty = epRetrieve.from_wxtobs('obs0', 'src1', datapath=str(tmp_path / 'wxt_empty'))
    assert 'satellite' not in rtv_empty.rtv_res and 'satelite' not in rtv_empty.rtv_res
    assert rtv_empty.rtv_res['bkreg'] is None
    assert rtv_empty.rtv_res['reg'] is None

    wxt_dir = tmp_path / 'wxt' / 'obs1'
    wxt_dir.mkdir(parents=True)
    bkreg = wxt_dir / 'ep_src1bk.reg'
    bkreg.write_text(
        '# Region file format: DS9 version 4.1\n'
        'global color=green\n'
        'image\n'
        'annulus(512.5, 480.25, 100, 200)\n'
    )
    with pytest.warns(UserWarning):
        rtv = epRetrieve.from_wxtobs('obs1', 'src1', datapath=str(tmp_path / 'wxt'))
    reg_text = Path(rtv.rtv_res['reg']).read_text()
    assert '512.5' in reg_text and '480.25' in reg_text
    assert '67' in reg_text
    assert 'Region' not in reg_text

    with pytest.raises(ValueError, match='mode'):
        swiftRetrieve.from_xrtobs('0001', 'invalid', datapath=str(tmp_path))

    with pytest.warns(UserWarning):
        xrt_empty = swiftRetrieve.from_xrtobs('0001', 'pc', datapath=str(tmp_path / 'sw_empty'))
    assert 'satellite' not in xrt_empty.rtv_res and 'satelite' not in xrt_empty.rtv_res
    assert xrt_empty.rtv_res['evt'] is None

    with pytest.warns(UserWarning):
        bat_empty = swiftRetrieve.from_batobs('0001', datapath=str(tmp_path / 'sw_empty'))
    assert 'satellite' not in bat_empty.rtv_res and 'satelite' not in bat_empty.rtv_res
    assert bat_empty.rtv_res['ufevt'] is None

    sw_ev_dir = tmp_path / 'sw_bad' / '0002' / 'xrt' / 'event'
    sw_ev_dir.mkdir(parents=True)
    bad_gz = sw_ev_dir / 'sw0002xpcw3po_cl.evt.gz'
    bad_gz.write_bytes(b'not-a-valid-gzip-stream')
    with pytest.raises(OSError):
        swiftRetrieve.from_xrtobs('0002', 'pc', datapath=str(tmp_path / 'sw_bad'))
    assert not (sw_ev_dir / 'sw0002xpcw3po_cl.evt').exists()

    sw_ok_dir = tmp_path / 'sw_ok' / '0003' / 'xrt' / 'event'
    sw_ok_dir.mkdir(parents=True)
    ok_gz = sw_ok_dir / 'sw0003xpcw3po_cl.evt.gz'
    with gzip.open(ok_gz, 'wb') as fh:
        fh.write(b'FITS_PAYLOAD')
    with pytest.warns(UserWarning):
        xrt_ok = swiftRetrieve.from_xrtobs('0003', 'pc', datapath=str(tmp_path / 'sw_ok'))
    assert xrt_ok.rtv_res['evt'] == str(sw_ok_dir / 'sw0003xpcw3po_cl.evt')
    assert Path(xrt_ok.rtv_res['evt']).read_bytes() == b'FITS_PAYLOAD'


def test_wxt_ds9_parser_handles_exclusions_semicolons_and_rejects_sky_coords(tmp_path):
    """Verify WXT DS9 parser skips exclusions and rejects sky coordinates."""

    reg_excl = tmp_path / 'excl_bk.reg'
    reg_excl.write_text('physical\n-circle(100.0, 200.0, 25)\nannulus(512.5, 480.25, 134, 268)\n')
    out_excl = tmp_path / 'excl_src.reg'
    epRetrieve._write_wxt_src_region(str(reg_excl), str(out_excl))
    assert out_excl.read_text() == 'physical\ncircle(512.5,480.25,67)\n'

    reg_semi = tmp_path / 'semi_bk.reg'
    reg_semi.write_text('physical; annulus(512.5, 480.25, 134, 268) # bg comment\n')
    out_semi = tmp_path / 'semi_src.reg'
    epRetrieve._write_wxt_src_region(str(reg_semi), str(out_semi))
    assert out_semi.read_text() == 'physical\ncircle(512.5,480.25,67)\n'

    reg_fk5 = tmp_path / 'fk5_bk.reg'
    reg_fk5.write_text('fk5\nannulus(80.016, 25.541, 900", 1800")\n')
    with pytest.raises(ValueError, match='pixel coordinates'):
        epRetrieve._write_wxt_src_region(str(reg_fk5), str(tmp_path / 'fk5_src.reg'))


def test_burst_yymm_parsing_and_gbm_utc_dets_validation(tmp_path):
    """Verify burst date parsing, NaN window checks, and GBM det normalization."""

    assert Retrieve._extract_burst_year_month('GRB20240101A') == ('2024', '01')
    assert Retrieve._extract_burst_year_month('GRB240101A') == ('2024', '01')
    assert Retrieve._extract_burst_year_month('bn180703949') == ('2018', '07')
    assert Retrieve._extract_burst_year_month('bn200405123') == ('2020', '04')

    with pytest.raises(ValueError, match='finite'):
        gbmRetrieve.from_utc(
            '2024-01-02T00:00:00',
            t1=float('nan'),
            t2=10.0,
            datapath=str(tmp_path),
            skip_tte=True,
            skip_poshist=True,
        )

    rtv_det = gbmRetrieve.from_utc(
        '2024-01-02T00:00:00',
        t1=0,
        t2=10,
        datapath=str(tmp_path),
        skip_tte=True,
        skip_poshist=True,
        dets='N0',
    )
    assert list(rtv_det.rtv_res['tte'].keys()) == ['n0']

    with pytest.raises(ValueError, match='invalid GBM detector'):
        gbmRetrieve.from_utc(
            '2024-01-02T00:00:00',
            t1=0,
            t2=10,
            datapath=str(tmp_path),
            skip_tte=True,
            skip_poshist=True,
            dets='z9',
        )


def test_ep_retrieve_from_wxtobs_skip_synthesize_allows_icrs_bkreg(tmp_path):
    """Verify synthesize_reg=False skips sky-coord synthesis and keeps reg as None."""

    obs_dir = tmp_path / '001'
    obs_dir.mkdir(parents=True)
    (obs_dir / 'ep001_cl.evt').write_bytes(b'evt')
    bkreg = obs_dir / 'ep001s1bk.reg'
    bkreg.write_text('icrs\nannulus(74.6,-8.0,60",120")\n')
    src_reg = obs_dir / 'ep001s1.reg'

    with pytest.warns(UserWarning), pytest.raises(ValueError, match='pixel coordinates'):
        epRetrieve.from_wxtobs('001', 's1', datapath=str(tmp_path))

    with pytest.warns(UserWarning):
        rtv = epRetrieve.from_wxtobs('001', 's1', datapath=str(tmp_path), synthesize_reg=False)

    assert rtv.rtv_res['reg'] is None
    assert rtv.rtv_res['bkreg'] == str(bkreg)
    assert not src_reg.exists()


@contextmanager
def _serve_archive_tree(tree):
    """Serve an in-memory archive directory tree over a local loopback HTTP server."""

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):

            requests.append(self.path)

            if self.path.endswith('/'):
                prefix = self.path
                entries = sorted(
                    {
                        key[len(prefix) :].split('/', 1)[0]
                        for key in tree
                        if key.startswith(prefix) and '/' not in key[len(prefix) :]
                    }
                )
                if not entries and not any(key.startswith(prefix) for key in tree):
                    self.send_response(404)
                    self.end_headers()

                    return
                links = ''.join(f'<a href="{escape(name)}">{escape(name)}</a>' for name in entries)
                body = f'<html><body>{links}</body></html>'.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

                return

            payload = tree.get(self.path)

            if payload is None:
                self.send_response(404)
                self.end_headers()

                return

            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):

            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f'http://127.0.0.1:{server.server_port}/archive/reproc'
        yield base_url, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _gzip_bytes(payload):
    """Compress raw bytes into a gzip payload."""

    return gzip.compress(payload)


def test_swift_index_snapshot():
    """Check the reviewed catalog size, alias map and unique Target ID ownership."""

    with open(swiftRetrieve._GRB_INDEX_FILE, encoding='utf-8') as handle:
        index_data = json.load(handle)

    meta = index_data['meta']
    aliases = index_data['aliases']
    grbs = index_data['grbs']
    assert meta['grb_count'] == len(grbs) == 2177
    assert aliases == {
        'GRB050714': 'GRB050714A',
        'GRB081028': 'GRB081028A',
        'GRB081109': 'GRB081109A',
        'GRB081211': 'GRB081211A',
        'GRB090307': 'GRB090307A',
        'GRB090308': 'GRB090308A',
        'GRB090309': 'GRB090309A',
        'GRB090516': 'GRB090516A',
    }
    for alias_name, canonical_name in aliases.items():
        assert alias_name not in grbs
        assert canonical_name in grbs

    seen_tids = {}
    all_obsids = set()
    for grb_name, obsids in grbs.items():
        assert obsids
        assert len(obsids) == len(set(obsids))
        for obsid in obsids:
            assert re.fullmatch(r'\d{11}', obsid)
            tid = obsid[:8]
            if tid in seen_tids:
                assert seen_tids[tid] == grb_name
            seen_tids[tid] = grb_name
            all_obsids.add(obsid)
    assert meta['obsid_count'] == len(all_obsids) == 12449
    assert len(seen_tids) == 2525


def test_swift_query_obsids_offline(monkeypatch):
    """Resolve GRB names, historical aliases and target IDs without network access."""

    def forbid_network(*args, **kwargs):

        raise AssertionError('query_obsids must stay strictly offline')

    monkeypatch.setattr(filefinder_mod, 'urlopen', forbid_network)

    with open(swiftRetrieve._GRB_INDEX_FILE, encoding='utf-8') as handle:
        aliases = json.load(handle)['aliases']
    for alias_name, canonical_name in aliases.items():
        alias_obs = swiftRetrieve.query_obsids(alias_name)
        assert alias_obs and alias_obs == swiftRetrieve.query_obsids(canonical_name)

    obs_241025 = swiftRetrieve.query_obsids('GRB241025A')
    assert obs_241025[0] == '01262165000'
    assert '01262165003' in obs_241025
    assert '01262165004' not in obs_241025
    assert swiftRetrieve.query_obsids('GRB 241025A') == obs_241025
    assert swiftRetrieve.query_obsids('grb_241025a') == obs_241025
    assert swiftRetrieve.query_obsids('241025A') == obs_241025

    # Mutating returned list must not affect cached lookup state.
    obs_241025.append('99999999999')
    assert '99999999999' not in swiftRetrieve.query_obsids('GRB241025A')

    # Verified conflict resolutions, historical aliases, and excluded non-GRBs.
    obs_070612a = swiftRetrieve.query_obsids('GRB070612A')
    obs_070612b = swiftRetrieve.query_obsids('GRB070612B')
    assert obs_070612a and all(obs.startswith('00282066') for obs in obs_070612a)
    assert obs_070612b and all(obs.startswith('00282073') for obs in obs_070612b)
    assert swiftRetrieve.query_obsids('GRB190515A') == []
    obs_190515b = swiftRetrieve.query_obsids('GRB190515B')
    assert obs_190515b and '00903845000' in obs_190515b
    assert all(obs.startswith('00903845') for obs in obs_190515b)
    assert swiftRetrieve.query_obsids('GRB060614H') == []
    assert swiftRetrieve.query_obsids('GRB230824A') == []

    # Verified historical bare-YYMMDD aliases resolve without global 'A' guessing.
    assert swiftRetrieve.query_obsids('050714') == swiftRetrieve.query_obsids('GRB050714A')
    assert swiftRetrieve.query_obsids('081028') == swiftRetrieve.query_obsids('GRB081028A')
    assert swiftRetrieve.query_obsids('090516') == swiftRetrieve.query_obsids('GRB090516A')
    assert swiftRetrieve.query_obsids('241025') == []

    # Confirmed XRT afterglow follow-up tile 00020934 for GRB190823A must be retained.
    obs_190823 = swiftRetrieve.query_obsids('GRB190823A')
    assert obs_190823 == ['00020932007', '00020934001', '00020932008', '00020934002']
    assert swiftRetrieve.query_obsids('00020934') == ['00020934001', '00020934002']

    # Early bare 6-digit GRB, BAT-only GRB, SVOM ToO, and a late Swift trigger.
    assert swiftRetrieve.query_obsids('050126') == ['00103780000']
    assert swiftRetrieve.query_obsids('GRB050202') == ['00104298000']
    assert swiftRetrieve.query_obsids('GRB261007A') == ['00021917001', '00021917002']
    assert swiftRetrieve.query_obsids('GRB261017A') == ['01519536000', '01519536001']

    # Multi-Target-ID GRB and isolated 8-digit Target-ID reverse lookup.
    obs_221009 = swiftRetrieve.query_obsids('GRB221009A')
    assert {'01126853', '01126854', '00089601'}.issubset({obs[:8] for obs in obs_221009})
    assert swiftRetrieve.query_obsids('00089601') == ['00089601001']
    tid_main = swiftRetrieve.query_obsids('01126853')
    assert len(tid_main) > 50 and all(obs.startswith('01126853') for obs in tid_main)

    # Misses and type validation.
    assert swiftRetrieve.query_obsids('') == []
    assert swiftRetrieve.query_obsids('   ') == []
    assert swiftRetrieve.query_obsids('GRB999999Z') == []
    assert swiftRetrieve.query_obsids('99999999') == []
    with pytest.raises(TypeError, match='query'):
        swiftRetrieve.query_obsids(1262165)


def test_swift_retrieve_offline_and_validation_guards(tmp_path, monkeypatch):
    """Verify download=False, non-standard IDs, and argument checks never hit network."""

    def forbid_network(*args, **kwargs):

        raise AssertionError('unexpected network request')

    monkeypatch.setattr(filefinder_mod, 'urlopen', forbid_network)

    with pytest.warns(UserWarning):
        xrt_off = swiftRetrieve.from_xrtobs(
            '01262165003', 'pc', datapath=str(tmp_path), download=False
        )
    assert xrt_off.rtv_res['evt'] is None
    assert xrt_off.rtv_res['xhd'] is None
    assert xrt_off.rtv_res['att'] is None

    with pytest.warns(UserWarning):
        bat_off = swiftRetrieve.from_batobs('01262165000', datapath=str(tmp_path), download=False)
    assert bat_off.rtv_res['ufevt'] is None
    assert bat_off.rtv_res['caldb'] is None

    # Non-standard local obsids never trigger remote fetches even with download=True.
    with pytest.warns(UserWarning):
        local_only = swiftRetrieve.from_batobs('custom_obs_1', datapath=str(tmp_path))
    assert local_only.rtv_res['ufevt'] is None

    with pytest.raises(TypeError, match='download'):
        swiftRetrieve.from_batobs('01262165000', datapath=str(tmp_path), download='yes')
    with pytest.raises(TypeError, match='obsid'):
        swiftRetrieve.from_batobs(1262165000, datapath=str(tmp_path), download=False)
    with pytest.raises(ValueError, match='obsid'):
        swiftRetrieve.from_batobs('  ', datapath=str(tmp_path), download=False)
    with pytest.raises(TypeError, match='datapath'):
        swiftRetrieve.from_xrtobs('01262165003', 'pc', datapath=123, download=False)


def test_swift_retrieve_xrt_downloads_only_required_files_and_keeps_regions_local(
    tmp_path, monkeypatch
):
    """Verify XRT PC/WT downloads exclude unrelated files and keep reg/bkreg local."""

    obsid = '01262165000'
    tree = {
        f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xpcw3po_cl.evt.gz': _gzip_bytes(b'XRT_PC_EVT'),
        f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xwtw2po_cl.evt.gz': _gzip_bytes(b'XRT_WT_EVT'),
        f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xpcw3po_uf.evt.gz': _gzip_bytes(b'UNUSED_UF'),
        f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xpcw3po_ex.img.gz': _gzip_bytes(b'UNUSED_IMG'),
        f'/archive/reproc/{obsid}/xrt/hk/sw{obsid}xhd.hk.gz': b'XRT_XHD',
        f'/archive/reproc/{obsid}/xrt/hk/sw{obsid}xen.hk.gz': b'UNUSED_XEN',
        f'/archive/reproc/{obsid}/auxil/sw{obsid}pat.fits.gz': b'XRT_PAT',
        f'/archive/reproc/{obsid}/auxil/sw{obsid}sat.fits.gz': b'UNUSED_SAT',
        f'/archive/reproc/{obsid}/uvot/image/sw{obsid}u_sk.img.gz': b'UNUSED_UVOT',
    }

    with _serve_archive_tree(tree) as (base_url, requests):
        monkeypatch.setattr(swiftRetrieve, '_UKSSDC_REPROC_URL', base_url)

        # Pre-create local region files to verify local discovery without remote lookup.
        ev_dir = tmp_path / obsid / 'xrt' / 'event'
        ev_dir.mkdir(parents=True)
        local_reg = ev_dir / f'sw{obsid}xpcpo.reg'
        local_bkreg = ev_dir / f'sw{obsid}xpcpobk.reg'
        local_reg.write_text('physical\ncircle(500,500,20)\n', encoding='utf-8')
        local_bkreg.write_text('physical\nannulus(500,500,40,80)\n', encoding='utf-8')

        rtv_pc = swiftRetrieve.from_xrtobs(obsid, 'pc', datapath=str(tmp_path))
        assert Path(rtv_pc.rtv_res['evt']).read_bytes() == b'XRT_PC_EVT'
        assert rtv_pc.rtv_res['reg'] == str(local_reg)
        assert rtv_pc.rtv_res['bkreg'] == str(local_bkreg)
        assert Path(rtv_pc.rtv_res['xhd']).read_bytes() == b'XRT_XHD'
        assert Path(rtv_pc.rtv_res['att']).read_bytes() == b'XRT_PAT'

        fetched_files = [path for path in requests if not path.endswith('/')]
        assert fetched_files == [
            f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xpcw3po_cl.evt.gz',
            f'/archive/reproc/{obsid}/xrt/hk/sw{obsid}xhd.hk.gz',
            f'/archive/reproc/{obsid}/auxil/sw{obsid}pat.fits.gz',
        ]
        assert not any('uvot' in path or '.reg' in path for path in requests)

        # Second call with full local cache must make zero network requests.
        requests.clear()
        rtv_pc_cached = swiftRetrieve.from_xrtobs(obsid, 'pc', datapath=str(tmp_path))
        assert rtv_pc_cached.rtv_res == rtv_pc.rtv_res
        assert requests == []

        # WT mode downloads only WT cleaned events and reuses cached xhd/att.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            rtv_wt = swiftRetrieve.from_xrtobs(obsid, 'wt', datapath=str(tmp_path))
        assert Path(rtv_wt.rtv_res['evt']).read_bytes() == b'XRT_WT_EVT'
        assert rtv_wt.rtv_res['reg'] is None
        assert rtv_wt.rtv_res['bkreg'] is None
        wt_files = [path for path in requests if not path.endswith('/')]
        assert wt_files == [f'/archive/reproc/{obsid}/xrt/event/sw{obsid}xwtw2po_cl.evt.gz']


def test_swift_retrieve_bat_downloads_partial_cache_protects_evt_and_handles_nested_paths(
    tmp_path, monkeypatch
):
    """Verify BAT download, partial cache, .evt protection, and nested paths."""

    obsid = '01262165000'
    tree = {
        f'/archive/reproc/{obsid}/bat/event/sw{obsid}bevshsp_uf.evt.gz': _gzip_bytes(b'RAW_BAT'),
        f'/archive/reproc/{obsid}/bat/event/sw{obsid}bevtr.fits.gz': b'BAT_AUX',
        f'/archive/reproc/{obsid}/bat/hk/sw{obsid}bgocb.hk.gz': b'BAT_CALDB',
        f'/archive/reproc/{obsid}/bat/hk/sw{obsid}bdecb.hk.gz': b'BAT_DETMASK',
        f'/archive/reproc/{obsid}/bat/hk/sw{obsid}bhd.hk.gz': b'UNUSED_BHD',
        f'/archive/reproc/{obsid}/auxil/sw{obsid}sat.fits.gz': b'BAT_SAT',
        f'/archive/reproc/{obsid}/auxil/sw{obsid}pat.fits.gz': b'UNUSED_PAT',
    }

    with _serve_archive_tree(tree) as (base_url, requests):
        monkeypatch.setattr(swiftRetrieve, '_UKSSDC_REPROC_URL', base_url)
        monkeypatch.setenv('HOME', str(tmp_path))

        # Pre-seed caldb and att under ~/swift_cache/GRB241025A/<obsid> to test partial hit and ~.
        nested_root = tmp_path / 'swift_cache'
        obs_root = nested_root / 'GRB241025A' / obsid
        (obs_root / 'bat' / 'hk').mkdir(parents=True)
        (obs_root / 'auxil').mkdir(parents=True)
        (obs_root / 'bat' / 'hk' / f'sw{obsid}bgocb.hk.gz').write_bytes(b'LOCAL_CALDB')
        (obs_root / 'auxil' / f'sw{obsid}sat.fits.gz').write_bytes(b'LOCAL_SAT')

        rtv = swiftRetrieve.from_batobs(f'GRB241025A/{obsid}', datapath='~/swift_cache')
        assert rtv.rtv_res['obsid'] == f'GRB241025A/{obsid}'
        assert Path(rtv.rtv_res['ufevt']).read_bytes() == b'RAW_BAT'
        assert Path(rtv.rtv_res['aux']).read_bytes() == b'BAT_AUX'
        assert Path(rtv.rtv_res['caldb']).read_bytes() == b'LOCAL_CALDB'
        assert Path(rtv.rtv_res['detmask']).read_bytes() == b'BAT_DETMASK'
        assert Path(rtv.rtv_res['att']).read_bytes() == b'LOCAL_SAT'

        # Each remote directory listed at most once; pre-cached caldb/att never fetched.
        fetched_files = [path for path in requests if not path.endswith('/')]
        assert fetched_files == [
            f'/archive/reproc/{obsid}/bat/event/sw{obsid}bevshsp_uf.evt.gz',
            f'/archive/reproc/{obsid}/bat/event/sw{obsid}bevtr.fits.gz',
            f'/archive/reproc/{obsid}/bat/hk/sw{obsid}bdecb.hk.gz',
        ]
        assert requests.count(f'/archive/reproc/{obsid}/bat/event/') == 1
        assert requests.count(f'/archive/reproc/{obsid}/bat/hk/') == 1
        assert f'/archive/reproc/{obsid}/auxil/' not in requests

        # Simulate in-place BAT calibration modifying .evt; newer .evt.gz must NOT overwrite it.
        evt_path = Path(rtv.rtv_res['ufevt'])
        gz_path = Path(str(evt_path) + '.gz')
        evt_path.write_bytes(b'CALIBRATED_IN_PLACE_BAT')
        newer_mtime = evt_path.stat().st_mtime + 100.0
        os.utime(gz_path, (newer_mtime, newer_mtime))

        requests.clear()
        rtv_calibrated = swiftRetrieve.from_batobs(f'GRB241025A/{obsid}', datapath='~/swift_cache')
        assert Path(rtv_calibrated.rtv_res['ufevt']).read_bytes() == b'CALIBRATED_IN_PLACE_BAT'
        assert requests == []

        # Deleting .evt.gz while keeping .evt must still reuse .evt with zero network requests.
        gz_path.unlink()
        rtv_evt_only = swiftRetrieve.from_batobs(f'GRB241025A/{obsid}', datapath='~/swift_cache')
        assert Path(rtv_evt_only.rtv_res['ufevt']).read_bytes() == b'CALIBRATED_IN_PLACE_BAT'
        assert not gz_path.exists()
        assert requests == []
