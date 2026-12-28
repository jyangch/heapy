"""Regression tests for heapy.geos (localization, skymap, geometry, detector)."""

import subprocess
import sys
import warnings

from astropy.io import fits
from astropy.table import Table
import healpy as hp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from heapy.geos.detector import gbmDetector
from heapy.geos.geometry import gbmGeometry
from heapy.geos.localization import HealPix, gbmHealPix
from heapy.geos.skymap import gbmSkyMap
from heapy.util.time import fermi_utc_to_met


def _make_gaussian_healpix(nside=16, center_ra=120.0, center_dec=20.0, sigma_deg=15.0):

    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    ra = np.rad2deg(phi)
    dec = np.rad2deg(0.5 * np.pi - theta)
    # Angular distance on unit sphere
    c0 = np.deg2rad(center_dec)
    c1 = np.deg2rad(dec)
    dra = np.deg2rad(ra - center_ra)
    cos_d = np.clip(np.sin(c0) * np.sin(c1) + np.cos(c0) * np.cos(c1) * np.cos(dra), -1.0, 1.0)
    ang = np.rad2deg(np.arccos(cos_d))
    prob = np.exp(-0.5 * (ang / sigma_deg) ** 2)
    prob /= prob.sum()

    hpx = HealPix()
    hpx._prob = prob
    hpx._sig = 1.0 - HealPix._get_credible_levels(prob)
    return hpx


def _write_gbm_healpix_fits(path, hpx, extra_cards=None):

    prob_nest = hp.reorder(hpx.prob, r2n=True)
    sig_nest = hp.reorder(hpx.sig, r2n=True)
    hp.write_map(
        str(path),
        (prob_nest, sig_nest),
        nest=True,
        coord='C',
        overwrite=True,
        column_names=['PROBABILITY', 'SIGNIFICANCE'],
    )
    with fits.open(str(path), mode='update') as hdul:
        hdul[0].header['TRIGTIME'] = 700000000.0
        hdul[1].name = 'HEALPIX'
        if extra_cards:
            for k, v in extra_cards.items():
                hdul[1].header[k] = v


def _write_tricky_poshist(path):

    met0 = fermi_utc_to_met('2024-06-01T00:00:00')
    n = 10
    mets = met0 + np.arange(n, dtype=float) * 2.0

    # Smooth rotation from 10 deg to 46 deg around Z, with a q -> -q sign flip at index 5
    angles_z = np.linspace(10.0, 46.0, n)
    quats = np.array([Rotation.from_euler('z', a, degrees=True).as_quat() for a in angles_z])
    quats[5:] *= -1.0

    # Orbit where -POS vector crosses RA=360/0 boundary cleanly (POS_X < 0, POS_Y goes + -> -)
    radius = 6.9e6
    orb_ang = np.deg2rad(np.linspace(176.0, 184.0, n))
    pos_x = radius * np.cos(orb_ang)
    pos_y = radius * np.sin(orb_ang)
    pos_z = np.zeros(n)

    # Step function in FLAGS: sun_visible flips from False to True at index 5
    flags = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int16)

    tbl = Table(
        {
            'SCLK_UTC': mets,
            'QSJ_1': quats[:, 0],
            'QSJ_2': quats[:, 1],
            'QSJ_3': quats[:, 2],
            'QSJ_4': quats[:, 3],
            'POS_X': pos_x,
            'POS_Y': pos_y,
            'POS_Z': pos_z,
            'VEL_X': np.zeros(n),
            'VEL_Y': np.full(n, -7500.0),
            'VEL_Z': np.zeros(n),
            'WSJ_1': np.zeros(n),
            'WSJ_2': np.zeros(n),
            'WSJ_3': np.zeros(n),
            'FLAGS': flags,
        }
    )
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(tbl, name='GLAST POS HIST')]).writeto(
        str(path), overwrite=True
    )
    return met0, mets


def test_healpix_contours_mpl310_assert_prob_and_skymap_base_healpix(tmp_path, monkeypatch):
    """Verify Matplotlib 3.10 contours, _assert_prob guards, single meshgrid, and base HealPix plot."""

    hpx = _make_gaussian_healpix(nside=16, center_ra=120.0, center_dec=20.0, sigma_deg=15.0)

    # Matplotlib 3.10 removed contour_set.collections; contours must still work cleanly
    segs = hpx.get_confidence_contours(0.683, numpts_ra=180, numpts_dec=90)
    assert len(segs) >= 1
    assert all(seg.ndim == 2 and seg.shape[1] == 2 for seg in segs)

    # _normalize_prob must not mutate caller array and must reject zero-sum maps
    raw = np.array([-1.0, 2.0, 2.0])
    out = hpx._normalize_prob(raw)
    assert raw[0] == -1.0
    assert np.allclose(out, [0.0, 0.5, 0.5])
    with pytest.raises(ValueError, match='positive'):
        hpx._normalize_prob(np.zeros(12))

    # add_healpix must work with plain base HealPix, compute _build_mesh_grid once, and save cleanly
    mesh_calls = {'n': 0}
    orig_mesh = HealPix._build_mesh_grid

    def counting_mesh(self, num_phi, num_theta):

        mesh_calls['n'] += 1
        return orig_mesh(self, num_phi, num_theta)

    monkeypatch.setattr(HealPix, '_build_mesh_grid', counting_mesh)
    sm = gbmSkyMap()
    sm.add_healpix(hpx, gradient=True, plot_meta=True)
    assert mesh_calls['n'] == 1
    out_pdf = tmp_path / 'base_hpx.pdf'
    sm.save(str(out_pdf))
    assert out_pdf.exists()


def test_gbm_healpix_no_geoloc_fallback_caching_regex_and_to_fits(tmp_path, monkeypatch):
    """Verify gbmHealPix handles missing geo_location, caches occultation, anchors det regex, to_fits."""

    hpx_base = _make_gaussian_healpix(nside=16, center_ra=60.0, center_dec=10.0, sigma_deg=15.0)

    # Case A: missing GEO_RA/GEO_DEC + tricky detector headers
    no_geo_fits = tmp_path / 'no_geo.fit'
    _write_gbm_healpix_fits(
        no_geo_fits,
        hpx_base,
        extra_cards={
            'N0_RA': 10.0,
            'N0_DEC': 20.0,
            'N0_RA_E': 1.0,
            # missing N1_DEC must not abort B0 parsing
            'N1_RA': 30.0,
            'B0_RA': 100.0,
            'B0_DEC': -10.0,
            'NX_RA': 5.0,
            'NX_DEC': 5.0,
        },
    )
    g_nogeo = gbmHealPix(str(no_geo_fits))
    assert g_nogeo.n0_pointing == (10.0, 20.0)
    assert g_nogeo.b0_pointing == (100.0, -10.0)
    assert not hasattr(g_nogeo, 'n1_pointing')
    assert not hasattr(g_nogeo, 'nx_pointing')

    # Missing geo_location must fall back safely instead of crashing
    p_assoc = g_nogeo.get_association_probability(60.0, 10.0)
    assert 0.5 < p_assoc <= 1.0
    p_ov = g_nogeo.get_overlap_association_probability(hpx_base)
    assert 0.5 < p_ov <= 1.0

    # Case B: with GEO_RA/GEO_DEC opposite the source -> cached occultation & clean to_fits
    geo_fits = tmp_path / 'with_geo.fit'
    _write_gbm_healpix_fits(
        geo_fits,
        hpx_base,
        extra_cards={'GEO_RA': 240.0, 'GEO_DEC': -10.0, 'GEO_RAD': 67.5},
    )
    g_geo = gbmHealPix(str(geo_fits))

    occ_calls = {'n': 0}
    orig_apply = gbmHealPix.apply_earth_occultation

    def counting_apply(self):

        occ_calls['n'] += 1
        return orig_apply(self)

    monkeypatch.setattr(gbmHealPix, 'apply_earth_occultation', counting_apply)
    p1 = g_geo.get_association_probability(60.0, 10.0)
    p2 = g_geo.get_association_probability(62.0, 12.0)
    assert occ_calls['n'] == 1
    assert 0.5 < p1 <= 1.0 and 0.0 < p2 <= 1.0
    # Source behind Earth returns 0.0
    assert g_geo.get_association_probability(240.0, -10.0) == 0.0

    # to_fits round-trip
    out_fits = tmp_path / 'roundtrip.fit'
    g_geo.to_fits(str(out_fits))
    g_rt = gbmHealPix(str(out_fits))
    assert np.allclose(g_rt.prob, g_geo.prob, atol=1e-6)
    assert g_rt.geo_location == (240.0, -10.0)


def test_gbm_geometry_slerp_ra_wrap_flags_lazy_read_and_visibility(tmp_path, monkeypatch):
    """Verify SLERP sign-flip immunity, Cartesian RA-wrap/lazy ITRS, step flags, array visibility."""

    poshist_path = tmp_path / 'tricky_poshist.fit'
    _, mets = _write_tricky_poshist(poshist_path)

    itrs_calls = {'n': 0}
    import heapy.geos.geometry as geom_mod

    orig_gcrs_to_itrs = geom_mod.gcrs_to_itrs

    def counting_gcrs_to_itrs(*args, **kwargs):

        itrs_calls['n'] += 1
        return orig_gcrs_to_itrs(*args, **kwargs)

    monkeypatch.setattr(geom_mod, 'gcrs_to_itrs', counting_gcrs_to_itrs)

    geom = gbmGeometry(str(poshist_path))
    # _read() must NOT eagerly convert the whole timeline via gcrs_to_itrs
    assert itrs_calls['n'] == 0

    # Quaternion midpoint across q -> -q sign flip (between index 4 and 5 -> 26 deg and 30 deg -> 28 deg)
    mid_met = 0.5 * (mets[4] + mets[5])
    q_mid = geom.get_quaternion(mid_met)
    q_expected = Rotation.from_euler('z', 28.0, degrees=True).as_quat()
    assert np.linalg.norm(q_mid) == pytest.approx(1.0, abs=1e-12)
    assert abs(np.dot(q_mid, q_expected)) == pytest.approx(1.0, abs=1e-9)

    # Geocenter RA across 360 -> 0 boundary: POS at 180 deg -> geocenter at RA = 0 deg (not 180 deg!)
    geo_mid = geom.get_geocenter_radec(mid_met)
    ra_err = min(geo_mid[0] % 360.0, 360.0 - (geo_mid[0] % 360.0))
    assert ra_err < 0.2
    assert abs(geo_mid[1]) < 0.2

    # Boolean FLAGS must use step/nearest lookup with zero Gibbs ringing
    t_before = np.linspace(mets[0], mets[4] + 0.9, 50)
    t_after = np.linspace(mets[5] - 0.9, mets[-1], 50)
    assert not np.any(geom.get_sun_visible(t_before))
    assert np.all(geom.get_sun_visible(t_after))

    # Array (ra, dec) with scalar met must return a boolean array of matching length
    vis = geom.get_location_visible(np.array([0.0, 180.0]), np.array([0.0, 0.0]), mid_met)
    assert isinstance(vis, np.ndarray)
    assert vis.shape == (2,)
    assert list(vis) == [False, True]

    # Out-of-range met must raise ValueError instead of diverging cubic extrapolation
    with pytest.raises(ValueError, match='outside'):
        geom.get_coords_gcrs(mets[-1] + 500.0)

    # Full-timeline lazy properties still work on demand
    assert geom.geocenter_radec.shape == (len(mets), 2)
    assert geom.coords_itrs.shape == (len(mets), 3)
    assert geom.earth_angular_radius.shape == (len(mets),)
    assert itrs_calls['n'] >= 1

    # get_mcilwain_l is canonical; deprecated get_mcilwaine_l forwards with warning
    mc_l = geom.get_mcilwain_l(mid_met)
    with pytest.warns(DeprecationWarning, match='get_mcilwain_l'):
        mc_l_old = geom.get_mcilwaine_l(mid_met)
    assert mc_l == pytest.approx(mc_l_old)


def test_gbm_geometry_from_utc_lazy_skymap_and_detector_validation(monkeypatch):
    """Verify gbmGeometry.from_utc skip_tte/datapath/None filtering and gbmDetector type checks."""

    calls = {}

    class DummyRtv:
        def __init__(self, rtv_res):

            self.rtv_res = rtv_res

    def fake_from_utc(cls, utc, t1, t2, datapath=None, skip_tte=False, **kwargs):

        calls['datapath'] = datapath
        calls['skip_tte'] = skip_tte
        return DummyRtv({'poshist': [None]})

    monkeypatch.setattr('heapy.geos.geometry.gbmRetrieve.from_utc', classmethod(fake_from_utc))
    with pytest.raises(FileNotFoundError, match='poshist'):
        gbmGeometry.from_utc('2024-06-01T00:00:00', datapath='/tmp/gbm')
    assert calls['skip_tte'] is True
    assert calls['datapath'] == '/tmp/gbm'

    # gbmSkyMap lazy import must keep cartopy unloaded in a clean interpreter process (P1-7)
    proc = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, heapy.geos.geometry, heapy.geos.localization; '
                'assert "cartopy" not in sys.modules; '
                'assert "heapy.geos.skymap" not in sys.modules'
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # gbmDetector type validation
    with pytest.raises(TypeError, match='str'):
        gbmDetector.from_name(123)
    with pytest.raises(TypeError, match='str'):
        gbmDetector.from_name(None)
    with pytest.raises(TypeError, match='int'):
        gbmDetector.from_index(True)


def test_geos_review_regressions_ndarray_clevels_warnings_ulp_and_rollback(tmp_path):
    """Verify P0-9 ndarray clevels and P1-6 skymap warnings, high-MET ULP, vstack, and rollback."""

    hpx = _make_gaussian_healpix(nside=16, center_ra=60.0, center_dec=10.0, sigma_deg=15.0)
    geo_fits = tmp_path / 'geo_hpx.fit'
    _write_gbm_healpix_fits(
        geo_fits,
        hpx,
        extra_cards={
            'GEO_RA': 240.0,
            'GEO_DEC': -10.0,
            'GEO_RAD': 67.5,
            'N0_RA': 10.0,
            'N0_DEC': 20.0,
        },
    )
    ghpx = gbmHealPix(str(geo_fits))

    # P0-9 & P1-6: ndarray clevels works and save() suppresses Cartopy Tissot warnings
    sm = gbmSkyMap()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sm.add_healpix(ghpx, gradient=False, clevels=np.array([0.9, 0.5]), plot_meta=True)
        out_pdf = tmp_path / 'ndarray_clevels.pdf'
        sm.save(str(out_pdf))
    assert out_pdf.exists()
    assert not any('Approximating coordinate system' in str(w.message) for w in caught)

    # P1-6: gbmHealPix.file setter rollback on failure preserves existing prob and pointings
    orig_prob = ghpx.prob.copy()
    with pytest.raises(FileNotFoundError):
        ghpx.file = str(tmp_path / 'missing_hpx.fit')
    assert ghpx.file == str(geo_fits)
    assert np.array_equal(ghpx.prob, orig_prob)
    assert ghpx.n0_pointing == (10.0, 20.0)

    # P1-6: short high-MET poshist accepts nextafter(t_min, -inf); cross-file vstack emits no MergeConflict
    p1 = tmp_path / 'pos1.fit'
    p2 = tmp_path / 'pos2.fit'
    met0, _mets = _write_tricky_poshist(p1)
    # Write a 2-sample short span (0.2 s) poshist with different header metadata
    short_mets = np.array([met0, met0 + 0.2], dtype=float)
    q = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    tbl_s = Table(
        {
            'SCLK_UTC': short_mets,
            'QSJ_1': q[:, 0],
            'QSJ_2': q[:, 1],
            'QSJ_3': q[:, 2],
            'QSJ_4': q[:, 3],
            'POS_X': np.full(2, 6.9e6),
            'POS_Y': np.zeros(2),
            'POS_Z': np.zeros(2),
            'VEL_X': np.zeros(2),
            'VEL_Y': np.full(2, 7500.0),
            'VEL_Z': np.zeros(2),
            'WSJ_1': np.zeros(2),
            'WSJ_2': np.zeros(2),
            'WSJ_3': np.zeros(2),
            'FLAGS': np.zeros(2, dtype=np.int16),
        }
    )
    hdu2 = fits.BinTableHDU(tbl_s, name='GLAST POS HIST')
    hdu2.header['FILENAME'] = 'pos2.fit'
    fits.HDUList([fits.PrimaryHDU(), hdu2]).writeto(str(p2), overwrite=True)

    geom_s = gbmGeometry(str(p2))
    t_edge = float(np.nextafter(short_mets[0], -np.inf))
    assert np.all(np.isfinite(geom_s.get_coords_gcrs(t_edge)))

    with warnings.catch_warnings(record=True) as caught_v:
        warnings.simplefilter('always')
        geom_pair = gbmGeometry([str(p1), str(p2)])
    assert not any('MergeConflictWarning' in w.category.__name__ for w in caught_v)

    # P1-6: gbmGeometry.file setter rollback on failure preserves existing state
    orig_met = geom_pair.met.copy()
    with pytest.raises(FileNotFoundError):
        geom_pair.file = str(tmp_path / 'missing_pos.fit')
    assert np.array_equal(geom_pair.met, orig_met)
    assert len(geom_pair.file) == 2


def test_gbm_detector_from_index_accepts_numpy_integer():
    """Verify gbmDetector.from_index accepts NumPy integer scalars and still rejects bool/float."""

    assert gbmDetector.from_index(np.argmin([1, 2])) is gbmDetector.N0
    assert gbmDetector.from_index(np.int32(12)) is gbmDetector.B0
    assert gbmDetector.from_index(np.uint8(13)) is gbmDetector.B1

    with pytest.raises(TypeError, match='int'):
        gbmDetector.from_index(np.bool_(True))
    with pytest.raises(TypeError, match='int'):
        gbmDetector.from_index(1.0)
