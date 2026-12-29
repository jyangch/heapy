"""Unit tests for EVENTS pixel-list WCS, Jacobian transforms, and distortion."""

import math

from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
import numpy as np
import pytest

from heapy.region.ds9 import parse_ds9_regions, shape_physical_to_sky
from heapy.region.geometry import (
    RegionSet,
    RegionShape,
    estimate_region_area,
    evaluate_shape_mask,
)
from heapy.region.wcs import (
    EventWCS,
    _evaluate_polygon_curvature,
    _point_to_ellipse_dists,
    build_event_wcs,
    shape_sky_to_physical,
)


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


def _parse_sky_clause_numbers(clause):
    """Extract numeric parameter values from a formatted DS9 sky clause."""

    start = clause.index('(') + 1
    end = clause.index(')')
    values = []
    for raw_tok in clause[start:end].split(','):
        tok = raw_tok.strip()
        if tok.endswith('"'):
            values.append(float(tok[:-1]) / 3600.0)
        elif tok.endswith("'"):
            values.append(float(tok[:-1]) / 60.0)
        elif tok.endswith('d'):
            values.append(float(tok[:-1]))
        else:
            values.append(float(tok))

    return values


def test_build_event_wcs_preserves_legacy_radecsys_fk5_and_origin_one():
    """Verify legacy RADECSYS='FK5', origin=1, and genuine FK5<->ICRS transforms."""

    header = _make_events_wcs_header()
    ewcs = build_event_wcs(header, 9, 10)
    assert isinstance(ewcs, EventWCS)
    assert ewcs.is_celestial is True
    assert ewcs.radesys == 'FK5'
    assert ewcs.equinox == 2000.0
    assert math.isclose(ewcs.pixel_scale_arcsec, 0.002273928 * 3600.0, rel_tol=1e-6)

    ra0, dec0 = ewcs.pix_to_world(5000.5, 5000.5)
    assert math.isclose(float(ra0), 325.0903, abs_tol=1e-9)
    assert math.isclose(float(dec0), 27.04877, abs_tol=1e-9)

    x_fk5, y_fk5 = ewcs.world_to_pix(325.0903, 27.04877, frame='fk5')
    assert math.isclose(float(x_fk5), 5000.5, abs_tol=1e-6)
    assert math.isclose(float(y_fk5), 5000.5, abs_tol=1e-6)

    sc_icrs = SkyCoord(325.0903, 27.04877, unit='deg', frame='fk5', equinox='J2000.0').icrs
    x_conv, y_conv = ewcs.world_to_pix(sc_icrs.ra.deg, sc_icrs.dec.deg, frame='icrs')
    assert math.isclose(float(x_conv), 5000.5, abs_tol=1e-6)
    assert math.isclose(float(y_conv), 5000.5, abs_tol=1e-6)

    x_raw, y_raw = ewcs.world_to_pix(325.0903, 27.04877, frame='icrs')
    shift_px = math.hypot(float(x_raw) - 5000.5, float(y_raw) - 5000.5)
    assert math.isclose(shift_px, 0.00387, abs_tol=5e-4)

    ra_icrs, dec_icrs = ewcs.pix_to_world(5000.5, 5000.5, frame='icrs')
    assert math.isclose(float(ra_icrs), sc_icrs.ra.deg, abs_tol=1e-8)
    assert math.isclose(float(dec_icrs), sc_icrs.dec.deg, abs_tol=1e-8)

    assert build_event_wcs(fits.Header(), 9, 10) is None

    swapped = _make_events_wcs_header(
        crpix=(100.5, 100.5),
        crval=(27.0, 325.0),
        cdelt=(0.001, -0.001),
        ctype=('DEC--TAN', 'RA---TAN'),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs_swapped = build_event_wcs(swapped, 9, 10)
    ra_sw, dec_sw = ewcs_swapped.pix_to_world(100.5, 100.5)
    assert math.isclose(float(ra_sw), 325.0, abs_tol=1e-9)
    assert math.isclose(float(dec_sw), 27.0, abs_tol=1e-9)
    x_sw, y_sw = ewcs_swapped.world_to_pix(325.0, 27.0)
    assert math.isclose(float(x_sw), 100.5, abs_tol=1e-6)
    assert math.isclose(float(y_sw), 100.5, abs_tol=1e-6)

    linear_hdr = _make_events_wcs_header(
        crpix=(1.0, 1.0),
        crval=(0.0, 0.0),
        cdelt=(1.0, 1.0),
        ctype=('LINEAR', 'LINEAR'),
        radesys_key=None,
        equinox=None,
    )
    ewcs_lin = build_event_wcs(linear_hdr, 9, 10)
    assert ewcs_lin is not None
    assert ewcs_lin.is_celestial is False
    assert ewcs_lin.pixel_scale_arcsec is None


def test_rotated_and_mirrored_wcs_box_ellipse_roundtrip_and_distortion_warning():
    """Verify Jacobian transforms, independent sky endpoints, and distortion warnings."""

    rot_hdr = _make_events_wcs_header(
        crpix=(300.5, 300.5),
        crval=(180.0, 10.0),
        cdelt=(-0.001, 0.001),
        tcrot=35.0,
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs = build_event_wcs(rot_hdr, 9, 10)

    shapes = [
        RegionShape('circle', (300.0, 300.0, 10.0)),
        RegionShape('annulus', (300.0, 300.0, 5.0, 12.0)),
        RegionShape('ellipse', (300.0, 300.0, 12.0, 5.0, 25.0)),
        RegionShape('box', (300.0, 300.0, 20.0, 8.0, 60.0)),
        RegionShape('polygon', (290.0, 290.0, 315.0, 295.0, 310.0, 312.0, 292.0, 308.0)),
    ]

    grid_x, grid_y = np.meshgrid(np.linspace(275.0, 325.0, 201), np.linspace(275.0, 325.0, 201))
    for shape in shapes:
        clause, diag_fwd = shape_physical_to_sky(shape, 'icrs', ewcs)
        assert diag_fwd['max_pix_err'] < 0.05
        assert diag_fwd['rel_area_err'] < 0.005
        assert diag_fwd['warnings'] == []

        sky_vals = _parse_sky_clause_numbers(clause)
        back, diag_inv = shape_sky_to_physical(shape.kind, sky_vals, 'icrs', ewcs)
        assert diag_inv['max_pix_err'] < 0.05
        assert diag_inv['rel_area_err'] < 0.005
        assert diag_inv['warnings'] == []

        area_orig, _ = estimate_region_area(RegionSet((shape,)))
        area_back, _ = estimate_region_area(RegionSet((back,)))
        assert math.isclose(area_back, area_orig, rel_tol=0.005)

        mask_orig = evaluate_shape_mask(shape, grid_x, grid_y)
        mask_back = evaluate_shape_mask(back, grid_x, grid_y)
        mismatch = np.count_nonzero(mask_orig != mask_back)
        assert mismatch / mask_orig.size < 0.002

    ellipse = RegionShape('ellipse', (300.0, 300.0, 12.0, 5.0, 25.0))
    clause, _ = shape_physical_to_sky(ellipse, 'icrs', ewcs)
    sky_ra0, sky_dec0, sky_rx_deg, sky_ry_deg, sky_angle_deg = _parse_sky_clause_numbers(clause)

    ang_rad = math.radians(25.0)
    ra_c, dec_c = ewcs.pix_to_world(300.0, 300.0, frame='icrs')
    ra_p, dec_p = ewcs.pix_to_world(
        300.0 + 12.0 * math.cos(ang_rad),
        300.0 + 12.0 * math.sin(ang_rad),
        frame='icrs',
    )
    ra_m, dec_m = ewcs.pix_to_world(
        300.0 - 12.0 * math.cos(ang_rad),
        300.0 - 12.0 * math.sin(ang_rad),
        frame='icrs',
    )
    cos_dec = math.cos(math.radians(float(dec_c)))
    east_p = ((float(ra_p) - float(ra_c) + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
    north_p = (float(dec_p) - float(dec_c)) * 3600.0
    true_angle_deg = math.degrees(math.atan2(north_p, -east_p)) % 180.0
    angle_diff = abs(((sky_angle_deg - true_angle_deg) + 90.0) % 180.0 - 90.0)
    assert angle_diff < 0.05

    sc_center = SkyCoord(sky_ra0, sky_dec0, unit='deg', frame='icrs')
    sky_th = math.radians(sky_angle_deg)
    pa_pos = math.atan2(-math.cos(sky_th), math.sin(sky_th)) * u.rad
    pa_neg = (pa_pos.to_value(u.rad) + math.pi) * u.rad
    ep1 = sc_center.directional_offset_by(pa_pos, sky_rx_deg * u.deg)
    ep2 = sc_center.directional_offset_by(pa_neg, sky_rx_deg * u.deg)
    true_ep1 = SkyCoord(float(ra_p), float(dec_p), unit='deg', frame='icrs')
    true_ep2 = SkyCoord(float(ra_m), float(dec_m), unit='deg', frame='icrs')
    dist_pair_a = max(ep1.separation(true_ep1).arcsec, ep2.separation(true_ep2).arcsec)
    dist_pair_b = max(ep1.separation(true_ep2).arcsec, ep2.separation(true_ep1).arcsec)
    assert min(dist_pair_a, dist_pair_b) < 0.02
    assert math.isclose(sky_ry_deg * 3600.0, 5.0 * 3.6, rel_tol=0.005)

    gal_clause, gal_diag = shape_physical_to_sky(ellipse, 'galactic', ewcs)
    gal_back, gal_inv = shape_sky_to_physical(
        'ellipse', _parse_sky_clause_numbers(gal_clause), 'galactic', ewcs
    )
    assert gal_diag['max_pix_err'] < 0.05
    assert gal_inv['max_pix_err'] < 0.05
    assert math.isclose(gal_back.params[2], 12.0, abs_tol=0.05)

    sheared_hdr = _make_events_wcs_header(
        crpix=(100.5, 100.5),
        crval=(180.0, 0.0),
        cdelt=(-0.001, 0.0015),
        pc=((1.0, 0.45), (0.0, 1.0)),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs_shear = build_event_wcs(sheared_hdr, 9, 10)
    _, diag_circle = shape_physical_to_sky(
        RegionShape('circle', (100.0, 100.0, 15.0)), 'icrs', ewcs_shear
    )
    assert diag_circle['max_pix_err'] > 0.5
    assert len(diag_circle['warnings']) >= 1

    _, diag_box = shape_physical_to_sky(
        RegionShape('box', (100.0, 100.0, 20.0, 12.0, 15.0)), 'icrs', ewcs_shear
    )
    assert diag_box['max_pix_err'] > 0.5 or diag_box['rel_area_err'] > 0.01
    assert len(diag_box['warnings']) >= 1


def test_eccentric_ellipse_point_distance_and_distortion_diag():
    """Verify Newton distance accuracy and no false warnings on eccentric ellipses."""

    sheared_hdr = _make_events_wcs_header(
        crpix=(100.5, 100.5),
        crval=(180.0, 0.0),
        cdelt=(-0.001, 0.0015),
        pc=((1.0, 0.45), (0.0, 1.0)),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs_shear = build_event_wcs(sheared_hdr, 9, 10)

    for rx, ry, angle in [(50.0, 2.0, 20.0), (5.0, 15.0, 35.0)]:
        ellipse = RegionShape('ellipse', (100.0, 100.0, rx, ry, angle))
        _, diag = shape_physical_to_sky(ellipse, 'icrs', ewcs_shear)
        assert diag['max_pix_err'] < 0.05
        assert diag['rel_area_err'] < 0.01
        assert diag['warnings'] == []

        theta = math.radians(angle)
        t_vals = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        px = 100.0 + (rx + 0.3) * np.cos(t_vals) * math.cos(theta)
        px -= (ry + 0.2) * np.sin(t_vals) * math.sin(theta)
        py = 100.0 + (rx + 0.3) * np.cos(t_vals) * math.sin(theta)
        py += (ry + 0.2) * np.sin(t_vals) * math.cos(theta)
        dists = _point_to_ellipse_dists(px, py, 100.0, 100.0, rx, ry, angle)

        dense_t = np.linspace(0.0, 2.0 * math.pi, 20000, endpoint=False)
        gx = 100.0 + rx * np.cos(dense_t) * math.cos(theta)
        gx -= ry * np.sin(dense_t) * math.sin(theta)
        gy = 100.0 + rx * np.cos(dense_t) * math.sin(theta)
        gy += ry * np.sin(dense_t) * math.cos(theta)
        ref_dists = np.min(np.hypot(px[:, None] - gx[None, :], py[:, None] - gy[None, :]), axis=1)
        assert np.allclose(dists, ref_dists, atol=1e-3)


def test_build_event_wcs_infers_fk4_fk5_from_equinox_without_radesys():
    """Verify EQUINOX infers FK4/FK5 when RADESYS and RADECSYS are absent."""

    hdr_1950 = _make_events_wcs_header(radesys_key=None, radesys=None, equinox=1950.0)
    ewcs_1950 = build_event_wcs(hdr_1950, 9, 10)
    assert ewcs_1950.radesys == 'FK4'
    assert ewcs_1950.equinox == 1950.0

    hdr_2000 = _make_events_wcs_header(radesys_key=None, radesys=None, equinox=2000.0)
    ewcs_2000 = build_event_wcs(hdr_2000, 9, 10)
    assert ewcs_2000.radesys == 'FK5'
    assert ewcs_2000.equinox == 2000.0

    hdr_icrs = _make_events_wcs_header(radesys_key='RADESYS', radesys='ICRS', equinox=2000.0)
    ewcs_icrs = build_event_wcs(hdr_icrs, 9, 10)
    assert ewcs_icrs.radesys == 'ICRS'
    assert ewcs_icrs.equinox is None


def test_polygon_curvature_nonfinite_midpoint_emits_warning(monkeypatch):
    """Verify non-finite polygon edge midpoints report inf distortion and warn."""

    hdr = _make_events_wcs_header(
        crpix=(300.5, 300.5),
        crval=(180.0, 10.0),
        cdelt=(-0.001, 0.001),
        radesys_key='RADESYS',
        radesys='ICRS',
        equinox=None,
    )
    ewcs = build_event_wcs(hdr, 9, 10)
    antipodal_err, antipodal_area = _evaluate_polygon_curvature(
        np.array([0.0, 180.0, 90.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 1.0, 2.0]),
        'icrs',
        ewcs,
    )
    assert antipodal_err == math.inf
    assert antipodal_area == math.inf

    real_world_to_pix = ewcs.world_to_pix
    call_idx = {'n': 0}

    def nan_on_midpoint(lon, lat, *, frame=None):

        call_idx['n'] += 1
        if call_idx['n'] == 2:
            arr = np.asarray(lon, dtype=float)

            return (np.full(arr.shape, np.nan), np.full(arr.shape, np.nan))

        return real_world_to_pix(lon, lat, frame=frame)

    monkeypatch.setattr(ewcs, 'world_to_pix', nan_on_midpoint)
    poly = RegionShape('polygon', (290.0, 290.0, 310.0, 290.0, 300.0, 310.0))
    _, diag_fwd = shape_physical_to_sky(poly, 'icrs', ewcs)
    assert diag_fwd['max_pix_err'] == math.inf
    assert diag_fwd['rel_area_err'] == math.inf
    assert len(diag_fwd['warnings']) >= 1

    call_idx['n'] = 0

    def nan_on_sky_inv_midpoint(lon, lat, *, frame=None):

        call_idx['n'] += 1
        if call_idx['n'] == 3:
            arr = np.asarray(lon, dtype=float)

            return (np.full(arr.shape, np.nan), np.full(arr.shape, np.nan))

        return real_world_to_pix(lon, lat, frame=frame)

    monkeypatch.setattr(ewcs, 'world_to_pix', nan_on_sky_inv_midpoint)
    _, diag_inv = shape_sky_to_physical(
        'polygon',
        (180.0, 10.0, 180.01, 10.0, 180.0, 10.01),
        'icrs',
        ewcs,
    )
    assert diag_inv['max_pix_err'] == math.inf
    assert diag_inv['rel_area_err'] == math.inf
    assert len(diag_inv['warnings']) >= 1


def test_build_event_wcs_swapped_yx_columns_and_dec_ra_axes():
    """Respect Astropy colax order when Y precedes X and DEC precedes RA."""

    hdr = fits.Header()
    hdr['TCTYP1'] = 'DEC--TAN'
    hdr['TCRPX1'] = 300.0
    hdr['TCRVL1'] = -8.0
    hdr['TCDLT1'] = 0.002
    hdr['TCTYP2'] = 'RA---TAN'
    hdr['TCRPX2'] = 250.0
    hdr['TCRVL2'] = 75.0
    hdr['TCDLT2'] = -0.002
    hdr['RADESYS'] = 'ICRS'

    ewcs = build_event_wcs(hdr, 2, 1)
    assert ewcs is not None
    assert ewcs.crpix_xy == pytest.approx((250.0, 300.0))
    assert ewcs.crval_lonlat == pytest.approx((75.0, -8.0))

    lon, lat = ewcs.pix_to_world(250.0, 300.0)
    assert float(lon) == pytest.approx(75.0, abs=1e-9)
    assert float(lat) == pytest.approx(-8.0, abs=1e-9)

    px, py = ewcs.world_to_pix(75.0, -8.0)
    assert float(px) == pytest.approx(250.0, abs=1e-9)
    assert float(py) == pytest.approx(300.0, abs=1e-9)

    circle = RegionShape('circle', (260.0, 290.0, 15.0))
    clause, diag = shape_physical_to_sky(circle, 'icrs', ewcs)
    assert diag['warnings'] == []
    reparsed = parse_ds9_regions(f'icrs\n{clause}\n', event_wcs=ewcs)
    assert reparsed.shapes[0].params == pytest.approx(circle.params, abs=1e-3)
