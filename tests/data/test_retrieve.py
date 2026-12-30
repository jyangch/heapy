"""Regression tests for heapy.data.retrieve."""

import gzip
from pathlib import Path

import pytest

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
    """Verify default datapath honors HEAPY_DATA_DIR/~/Data and retrieve.py does not import pandas."""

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
    """Verify gridRetrieve spans midnight, gecamRetrieve parses GRB240101A, and t1 > t2 fails."""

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
    """Verify DS9 region parser skips exclusions, keeps pixel coord_sys, and rejects sky coords."""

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
    """Verify burst ID date parsing, NaN window rejection, and GBM detector normalization."""

    assert Retrieve._extract_burst_yymm('GRB20240101A') == ('2024', '01')
    assert Retrieve._extract_burst_yymm('GRB240101A') == ('2024', '01')
    assert Retrieve._extract_burst_yymm('bn180703949') == ('2018', '07')
    assert Retrieve._extract_burst_yymm('bn200405123') == ('2020', '04')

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
