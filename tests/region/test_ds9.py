"""Unit tests for DS9 region parsing, formatting, and paired atomic I/O."""

import math
import os

from astropy.io import fits
import pytest

from heapy.region.ds9 import (
    _split_ds9_comment,
    format_ds9_regions,
    parse_ds9_regions,
    read_ds9_region_file,
    write_ds9_region_file,
    write_region_pair,
)
from heapy.region.geometry import RegionSet, RegionShape
from heapy.region.wcs import build_event_wcs


def _make_events_wcs_header(
    *,
    crpix=(5000.5, 5000.5),
    crval=(325.0903, 27.04877),
    cdelt=(-0.002273928, 0.002273928),
    tcrot=None,
    radesys_key='RADECSYS',
    radesys='FK5',
    equinox=2000.0,
    ctype=('RA---TAN', 'DEC--TAN'),
    pc=None,
):
    """Build a synthetic EVENTS binary-table header with pixel-list WCS."""

    header = fits.Header()
    header['TCTYP9'] = ctype[0]
    header['TCTYP10'] = ctype[1]
    header['TCRPX9'] = crpix[0]
    header['TCRVL9'] = crval[0]
    header['TCDLT9'] = cdelt[0]
    header['TCRPX10'] = crpix[1]
    header['TCRVL10'] = crval[1]
    header['TCDLT10'] = cdelt[1]
    if tcrot is not None:
        header['TCROT10'] = tcrot
    if pc is not None:
        header['TPC9_9'] = pc[0][0]
        header['TPC9_10'] = pc[0][1]
        header['TPC10_9'] = pc[1][0]
        header['TPC10_10'] = pc[1][1]
    if radesys_key is not None and radesys is not None:
        header[radesys_key] = radesys
    if equinox is not None:
        header['EQUINOX'] = equinox

    return header


def test_parse_real_world_ds9_variants(tmp_path):
    """Verify WXT, FXT, catalog, sexagesimal, unit suffix, and image-frame parsing."""

    wxt_text = 'circle (4294.248, 5348.168, 67)\n'
    wxt_set = parse_ds9_regions(wxt_text)
    assert wxt_set.coord_sys == 'physical'
    assert wxt_set.has_interleaved_order is False
    assert wxt_set.is_pure_exclusion is False
    assert len(wxt_set.shapes) == 1
    assert wxt_set.shapes[0] == RegionShape('circle', (4294.248, 5348.168, 67.0))

    arm_text = (
        'physical\n'
        '-polygon(100,100,200,100,200,110,100,110)\n'
        'physical\n'
        '-polygon(300,300,400,300,400,310,300,310)\n'
    )
    arm_set = parse_ds9_regions(arm_text)
    assert arm_set.is_pure_exclusion is True
    assert arm_set.has_interleaved_order is False
    assert len(arm_set.excludes) == 2

    fxt_hdr = _make_events_wcs_header(
        crpix=(300.5, 300.5),
        crval=(74.59789, -8.01441),
        cdelt=(-9.67 / 3600.0, 9.67 / 3600.0),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    fxt_wcs = build_event_wcs(fxt_hdr, 9, 10)
    fxt_text = (
        '# Region file format: DS9 version 4.1\n'
        'global color=green dashlist=8 3 width=1\n'
        'icrs\n'
        'annulus(74.59789,-8.01441,60.000",120.000")\n'
    )
    fxt_set = parse_ds9_regions(fxt_text, event_wcs=fxt_wcs)
    assert len(fxt_set.shapes) == 1
    ann = fxt_set.shapes[0]
    assert ann.kind == 'annulus'
    assert math.isclose(ann.params[0], 300.5, abs_tol=1e-4)
    assert math.isclose(ann.params[1], 300.5, abs_tol=1e-4)
    assert math.isclose(ann.params[2], 60.0 / 9.67, rel_tol=1e-3)
    assert math.isclose(ann.params[3], 120.0 / 9.67, rel_tol=1e-3)

    cat_hdr = _make_events_wcs_header(
        crpix=(500.5, 500.5),
        crval=(79.010662, 66.991641),
        cdelt=(-0.01, 0.01),
        radesys_key='RADECSYS',
        radesys='FK5',
        equinox=2000.0,
    )
    cat_wcs = build_event_wcs(cat_hdr, 9, 10)
    cat_text = (
        'fk5\ncircle(79.010662d,66.991641d,0.748260d) # text={SWIFT J0515} color=blue select=0\n'
    )
    cat_set = parse_ds9_regions(cat_text, event_wcs=cat_wcs)
    assert len(cat_set.shapes) == 1
    cat_shape = cat_set.shapes[0]
    assert cat_shape.label == 'SWIFT J0515'
    assert cat_shape.color == 'blue'
    assert math.isclose(cat_shape.params[0], 500.5, abs_tol=1e-4)
    assert math.isclose(cat_shape.params[2], 74.826, rel_tol=1e-3)

    sex_hdr = _make_events_wcs_header(
        crpix=(500.5, 500.5),
        crval=(188.73625, 12.5824166667),
        cdelt=(-0.001, 0.001),
        radesys_key='RADECSYS',
        radesys='FK5',
        equinox=2000.0,
    )
    sex_wcs = build_event_wcs(sex_hdr, 9, 10)
    sex_text = (
        'fk5;circle(12:34:56.7,+12:34:56.7,30");'
        "circle(12:34:56.7,+12:34:56.7,0.5');"
        'circle(12:34:56.7,+12:34:56.7,0.001r)\n'
        'physical;circle(100p,200p,15p)\n'
    )
    sex_set = parse_ds9_regions(sex_text, event_wcs=sex_wcs)
    assert len(sex_set.shapes) == 4
    assert math.isclose(sex_set.shapes[0].params[2], 30.0 / 3.6, rel_tol=1e-3)
    assert math.isclose(sex_set.shapes[1].params[2], 30.0 / 3.6, rel_tol=1e-3)
    assert math.isclose(sex_set.shapes[2].params[2], math.degrees(0.001) / 0.001, rel_tol=1e-3)
    assert sex_set.shapes[3] == RegionShape('circle', (100.0, 200.0, 15.0))

    img_set = parse_ds9_regions('image\ncircle(10, 20, 5)\n')
    assert len(img_set.shapes) == 1
    assert any('image' in msg.lower() and 'ltm' in msg.lower() for msg in img_set.warnings)

    reg_path = tmp_path / 'sample.reg'
    reg_path.write_text(wxt_text, encoding='utf-8')
    loaded = read_ds9_region_file(str(reg_path))
    assert loaded == wxt_set

    with pytest.raises(ValueError):
        parse_ds9_regions('icrs\ncircle(10, 20, 30")\n', event_wcs=None)


def test_interleaved_and_unsupported_region_guards(tmp_path):
    """Verify interleaved order preservation, unsupported shape guards, and limits."""

    interleaved_text = '+circle(100,100,50)\n-circle(100,100,20)\n+circle(100,100,10)\n'
    interleaved = parse_ds9_regions(interleaved_text)
    assert interleaved.has_interleaved_order is True
    assert [shape.include for shape in interleaved.shapes] == [True, False, True]
    assert [shape.params[2] for shape in interleaved.shapes] == [50.0, 20.0, 10.0]
    assert [shape.include for shape in interleaved.canonical_shapes] == [True, True, False]
    assert [shape.params[2] for shape in interleaved.canonical_shapes] == [50.0, 10.0, 20.0]

    with pytest.raises(ValueError, match='interleaved'):
        format_ds9_regions(interleaved, coord_sys='physical')
    with pytest.raises(ValueError, match='interleaved'):
        write_ds9_region_file(str(tmp_path / 'blocked.reg'), interleaved)

    formatted, warnings_out = format_ds9_regions(
        interleaved, coord_sys='physical', allow_canonicalize=True
    )
    assert warnings_out == []
    assert '# Region file format: DS9 version 4.1' in formatted
    reparsed = parse_ds9_regions(formatted)
    assert [shape.include for shape in reparsed.shapes] == [True, True, False]
    assert reparsed.has_interleaved_order is False

    leading_exc = parse_ds9_regions('-circle(100,100,20)\n+circle(100,100,50)\n')
    assert leading_exc.has_interleaved_order is True
    assert [shape.include for shape in leading_exc.shapes] == [False, True]

    unsupported_text = 'physical\npanda(100,100,0,90,1,10,20,1)\ncircle(100,100,10)\n'
    with pytest.raises(ValueError, match='panda'):
        parse_ds9_regions(unsupported_text, allow_unsupported=False)

    skipped = parse_ds9_regions(unsupported_text, allow_unsupported=True)
    assert skipped.has_unsupported is True
    assert len(skipped.shapes) == 1
    assert any('panda' in msg.lower() for msg in skipped.warnings)
    with pytest.raises(ValueError, match='unsupported'):
        format_ds9_regions(skipped, coord_sys='physical')
    with pytest.raises(ValueError, match='unsupported'):
        write_ds9_region_file(str(tmp_path / 'skipped.reg'), skipped)
    with pytest.raises(ValueError, match='unsupported'):
        write_region_pair(
            str(tmp_path / 'skipped_src.reg'),
            skipped,
            str(tmp_path / 'skipped_bkg.reg'),
            reparsed,
        )

    with pytest.raises(ValueError):
        parse_ds9_regions('circle(1,1,1)\ncircle(2,2,2)\ncircle(3,3,3)\n', max_shapes=2)
    with pytest.raises(ValueError):
        parse_ds9_regions('polygon(0,0,10,0,10,10,5,15,0,10)\n', max_vertices=4)

    with pytest.raises(ValueError):
        format_ds9_regions(RegionSet(()))
    with pytest.raises(ValueError):
        format_ds9_regions(RegionSet((RegionShape('circle', (1, 1, 5), include=False),)))

    single_path = tmp_path / 'single.reg'
    write_ds9_region_file(str(single_path), interleaved, allow_canonicalize=True)
    assert read_ds9_region_file(str(single_path)).shapes == interleaved.canonical_shapes


def test_write_region_pair_rolls_back_first_file_if_second_replace_fails(tmp_path, monkeypatch):
    """Verify paired atomic write rolls back file 1 when replacing file 2 fails."""

    src_path = tmp_path / 'src.reg'
    bkg_path = tmp_path / 'bkg.reg'
    orig_src = b'# original src\ncircle(10,10,5)\n'
    orig_bkg = b'# original bkg\nannulus(10,10,10,20)\n'
    src_path.write_bytes(orig_src)
    bkg_path.write_bytes(orig_bkg)

    new_src = RegionSet((RegionShape('circle', (50.0, 50.0, 12.0)),))
    new_bkg = RegionSet((RegionShape('annulus', (50.0, 50.0, 20.0, 40.0)),))

    real_replace = os.replace
    call_count = {'n': 0}

    def flaky_replace(src, dst):

        call_count['n'] += 1
        if call_count['n'] == 2:
            raise OSError('simulated replace failure on second file')
        real_replace(src, dst)

    monkeypatch.setattr(os, 'replace', flaky_replace)
    with pytest.raises(OSError, match='simulated replace failure'):
        write_region_pair(str(src_path), new_src, str(bkg_path), new_bkg)

    assert src_path.read_bytes() == orig_src
    assert bkg_path.read_bytes() == orig_bkg
    leftovers = [name for name in os.listdir(tmp_path) if name.endswith('.tmp')]
    assert leftovers == []

    monkeypatch.setattr(os, 'replace', real_replace)
    with pytest.raises(ValueError):
        write_region_pair(str(src_path), new_src, str(src_path), new_bkg)

    write_region_pair(str(src_path), new_src, str(bkg_path), new_bkg)
    assert read_ds9_region_file(str(src_path)).shapes == new_src.shapes
    assert read_ds9_region_file(str(bkg_path)).shapes == new_bkg.shapes


def test_unsupported_shape_variants_checked_before_caps_and_multi_ring_arity():
    """Verify unsupported variants are skipped before caps including 9-token rings."""

    capped_text = 'circle(1,1,1)\nannulus(1,1,2,3,4)\n'
    parsed_cap = parse_ds9_regions(capped_text, allow_unsupported=True, max_shapes=1)
    assert len(parsed_cap.shapes) == 1
    assert parsed_cap.shapes[0] == RegionShape('circle', (1.0, 1.0, 1.0))
    assert parsed_cap.has_unsupported is True
    assert any('annulus' in msg.lower() for msg in parsed_cap.warnings)

    for variant in (
        'ellipse(10,20,2,1,4,2,6,3,30)\n',
        'box(10,20,2,1,4,2,6,3,30)\n',
    ):
        with pytest.raises(ValueError, match='variant'):
            parse_ds9_regions(variant, allow_unsupported=False)
        skipped = parse_ds9_regions(variant, allow_unsupported=True)
        assert skipped.shapes == ()
        assert skipped.has_unsupported is True
        assert len(skipped.warnings) == 1


def test_split_ds9_comment_ignores_arcsec_arcmin_inside_parens():
    """Keep DS9 inline comments intact when arcsec/arcmin quotes appear in parens."""

    hdr = _make_events_wcs_header(
        crpix=(300.5, 300.5),
        crval=(74.59789, -8.01441),
        cdelt=(-0.001, 0.001),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs = build_event_wcs(hdr, 9, 10)

    cases = [
        ('circle(74.59789,-8.01441,60") # text={RefICRS} color=cyan', 'RefICRS', 'cyan', 'circle'),
        ("circle(74.59789,-8.01441,1') # text={Arcmin}", 'Arcmin', '', 'circle'),
        ('annulus(74.59789,-8.01441,60",2\') # text={Mixed}', 'Mixed', '', 'annulus'),
    ]
    for line, expected_label, expected_color, expected_kind in cases:
        code, comment = _split_ds9_comment(line)
        assert '#' not in code
        assert f'text={{{expected_label}}}' in comment

        parsed = parse_ds9_regions(f'icrs\n{line}\n', event_wcs=ewcs)
        assert len(parsed.shapes) == 1
        assert parsed.shapes[0].kind == expected_kind
        assert parsed.shapes[0].label == expected_label
        assert parsed.shapes[0].color == expected_color

    global_line = 'global font="helvetica # 10"'
    assert _split_ds9_comment(global_line) == (global_line, '')


def test_detector_and_linear_frames_rejected_or_skipped():
    """Reject detector/linear frames in formal mode and skip in overlay mode."""

    for frame in ('detector', 'linear'):
        text = f'{frame}\ncircle(300,270,10)\n'
        with pytest.raises(ValueError, match=frame):
            parse_ds9_regions(text, allow_unsupported=False)

        skipped = parse_ds9_regions(text, allow_unsupported=True)
        assert skipped.shapes == ()
        assert skipped.has_unsupported is True
        assert any(frame in msg.lower() for msg in skipped.warnings)
