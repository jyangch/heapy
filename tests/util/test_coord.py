"""Regression tests for GCRS/ITRS offline IERS fallback and gbmGeometry initialization."""

import warnings

from astropy.io import fits
from astropy.table import Table
from astropy.utils import iers
import numpy as np
import pytest

from heapy.geos.geometry import gbmGeometry
from heapy.util.coord import (
    calc_mcilwain_l,
    gcrs_to_itrs,
    itrs_to_gcrs,
    radec_to_spacecraft,
    spacecraft_to_radec,
)
from heapy.util.time import fermi_utc_to_met


def make_stale_iers_table():
    """Return a fresh copy of the bundled IERS-A table with predictive_mjd far in the past."""

    table = iers.IERS_Auto.read()
    # Guarantee stale age (> 30 days) regardless of when astropy-iers-data was built.
    table.meta['predictive_mjd'] = 58000.0
    table.meta['data_url'] = iers.conf.iers_auto_url
    return table


def write_synthetic_poshist(path, t0_utc='2026-11-26T12:00:00'):
    """Write a minimal valid GBM poshist FITS file around ``t0_utc``."""

    met0 = fermi_utc_to_met(t0_utc)
    n = 10
    mets = met0 + np.arange(n, dtype=float)

    # Smooth low-Earth orbit (~6900 km radius) and identity attitude quaternions [x, y, z, w].
    angles = np.linspace(0.0, 0.01, n)
    radius = 6.9e6
    tbl = Table(
        {
            'SCLK_UTC': mets,
            'QSJ_1': np.zeros(n),
            'QSJ_2': np.zeros(n),
            'QSJ_3': np.zeros(n),
            'QSJ_4': np.ones(n),
            'POS_X': radius * np.cos(angles),
            'POS_Y': radius * np.sin(angles),
            'POS_Z': np.full(n, 2.0e5),
            'VEL_X': np.full(n, -7500.0),
            'VEL_Y': np.zeros(n),
            'VEL_Z': np.zeros(n),
            'WSJ_1': np.zeros(n),
            'WSJ_2': np.zeros(n),
            'WSJ_3': np.zeros(n),
            'FLAGS': np.ones(n, dtype=np.int16),
        }
    )

    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(tbl, name='GLAST POS HIST')])
    hdul.writeto(path, overwrite=True)
    return met0


def test_gcrs_to_itrs_falls_back_when_cached_iers_refresh_fails(monkeypatch):
    """Cached stale IERS-A should succeed offline without mutating Astropy state."""

    stale_table = make_stale_iers_table()
    monkeypatch.setattr(iers.IERS_Auto, 'iers_table', stale_table)
    monkeypatch.setattr(
        iers.iers,
        'download_file',
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError('offline')),
    )

    scpos = np.array([4.0e6, 5.0e6, 2.5e6])
    utc = '2026-11-26T12:00:00'

    with iers.conf.set_temp('auto_download', True), iers.conf.set_temp('auto_max_age', 30.0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            lla = gcrs_to_itrs(scpos, utc)

        assert any(
            issubclass(w.category, UserWarning) and 'auto_max_age=None' in str(w.message)
            for w in caught
        )
        assert lla.shape == (3,)
        assert np.all(np.isfinite(lla))
        assert -90.0 <= lla[0] <= 90.0
        assert -180.0 <= lla[1] <= 180.0
        assert 400.0 < lla[2] < 700.0

        # Global Astropy configuration and loaded cached table must remain intact.
        assert iers.conf.auto_max_age == 30.0
        assert iers.earth_orientation_table._value is None
        assert iers.IERS_Auto.iers_table is stale_table


def test_gcrs_to_itrs_cold_start_offline_avoids_fallback_redownloads(monkeypatch):
    """Verify cold-start offline fallback reuses bundled IERS without redownloads."""

    calls = []

    def fail_download(url, *args, **kwargs):

        calls.append((url, iers.conf.auto_max_age))
        raise OSError('dns lookup failed')

    original_read = iers.IERS_Auto.read

    def read_stale_table(cls, *args, **kwargs):

        table = original_read(*args, **kwargs)
        table.meta['predictive_mjd'] = 58000.0

        return table

    monkeypatch.setattr(iers.IERS_Auto, 'iers_table', None)
    monkeypatch.setattr(iers.IERS_Auto, 'read', classmethod(read_stale_table))
    monkeypatch.setattr(iers.iers, 'download_file', fail_download)

    scpos = np.array([[4.0e6, 5.0e6, 2.5e6], [4.01e6, 4.99e6, 2.51e6]])
    # Far-future UTC paired with a stale predictive_mjd guarantees IERS_Auto expiry.
    utcs = ['2099-11-26T12:00:00', '2099-11-26T12:00:01']

    with iers.conf.set_temp('auto_download', True), iers.conf.set_temp('auto_max_age', 30.0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            lla = gcrs_to_itrs(scpos, utcs)

        assert lla.shape == (2, 3)
        assert np.all(np.isfinite(lla))
        assert iers.conf.auto_max_age == 30.0
        assert iers.earth_orientation_table._value is None

        loaded_table = iers.IERS_Auto.iers_table
        assert isinstance(loaded_table, (iers.IERS_Auto, iers.IERS_B))
        # Astropy >=7 falls back to bundled IERS_Auto (triggering HEAPY's
        # auto_max_age=None retry); Astropy 6.x falls back directly to IERS_B.
        if isinstance(loaded_table, iers.IERS_Auto):
            assert any('auto_max_age=None' in str(w.message) for w in caught)

    # All download attempts must happen during the initial auto_max_age=30.0 pass;
    # the auto_max_age=None fallback must reuse the loaded table with zero downloads.
    finals_ages = [age for url, age in calls if 'finals2000A' in url]
    assert finals_ages
    assert all(age == 30.0 for age in finals_ages)


def test_itrs_to_gcrs_falls_back_and_roundtrips_offline(monkeypatch):
    """Both gcrs_to_itrs and itrs_to_gcrs should work and round-trip when IERS is stale."""

    stale_table = make_stale_iers_table()
    monkeypatch.setattr(iers.IERS_Auto, 'iers_table', stale_table)

    scpos = np.array([[4.0e6, 5.0e6, 2.5e6], [-3.0e6, 5.5e6, -2.8e6]])
    utcs = ['2026-11-26T12:00:00', '2026-11-26T12:05:00']

    with iers.conf.set_temp('auto_download', False), iers.conf.set_temp('auto_max_age', 30.0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            lla = gcrs_to_itrs(scpos, utcs)
            recovered = itrs_to_gcrs(lla, utcs)
            recovered_single = itrs_to_gcrs(lla[0], utcs[0])

        # itrs_to_gcrs returns Cartesian coordinates in km (EarthLocation default unit).
        assert recovered.shape == scpos.shape
        assert np.allclose(recovered, scpos / 1000.0, atol=1e-6, rtol=0.0)
        assert np.allclose(recovered_single, scpos[0] / 1000.0, atol=1e-6, rtol=0.0)
        assert iers.conf.auto_max_age == 30.0


def test_gcrs_to_itrs_does_not_swallow_invalid_auto_max_age(monkeypatch):
    """Unrelated ValueErrors (such as auto_max_age < 10) must still propagate."""

    stale_table = make_stale_iers_table()
    monkeypatch.setattr(iers.IERS_Auto, 'iers_table', stale_table)

    scpos = np.array([4.0e6, 5.0e6, 2.5e6])

    with (
        iers.conf.set_temp('auto_download', True),
        iers.conf.set_temp('auto_max_age', 5.0),
        pytest.raises(ValueError, match='larger than 10 days'),
    ):
        gcrs_to_itrs(scpos, '2026-11-26T12:00:00')


def test_gbm_geometry_offline_initializes_and_computes_detector_angles(tmp_path, monkeypatch):
    """gbmGeometry should initialize and evaluate detector angles under offline stale IERS."""

    poshist_path = tmp_path / 'glg_poshist_all_261126_v00.fit'
    met0 = write_synthetic_poshist(poshist_path)

    stale_table = make_stale_iers_table()
    monkeypatch.setattr(iers.IERS_Auto, 'iers_table', stale_table)
    monkeypatch.setattr(
        iers.iers,
        'download_file',
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError('offline')),
    )

    with iers.conf.set_temp('auto_download', True), iers.conf.set_temp('auto_max_age', 30.0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            geo = gbmGeometry(file=str(poshist_path))

        angle = geo.get_detector_angle(ra=35.5409, dec=-0.6357, det='n0', met=met0 + 2.5)
        assert 0.0 <= angle <= 180.0
        assert 50.0 < geo.get_earth_angular_radius(met0 + 2.5) < 80.0
        assert np.all(np.isfinite(geo.get_coords_itrs(met0 + 2.5)))


def test_calc_mcilwain_l_handles_tiny_negative_lon_nan_and_caches_coeffs(monkeypatch):
    """Verify calc_mcilwain_l wraps -1e-17 safely, rejects NaN, and caches the npy table."""

    load_calls = 0
    orig_load = np.load

    def counting_load(*args, **kwargs):

        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(np, 'load', counting_load)

    val1 = calc_mcilwain_l(0.0, -1e-17)
    val2 = calc_mcilwain_l(0.0, 0.0)
    assert np.isfinite(val1)
    assert val1 == pytest.approx(val2, rel=1e-12)
    assert load_calls <= 1

    with pytest.raises(ValueError, match=r'finite|range'):
        calc_mcilwain_l(np.nan, 10.0)


def test_spacecraft_radec_rejects_bad_quat_ndim_and_wraps_360():
    """Verify invalid quaternion ranks fail loudly and azimuth/RA stay strictly in [0, 360)."""

    with pytest.raises(ValueError, match='quaternion'):
        spacecraft_to_radec(0.0, 45.0, np.zeros((2, 2, 4)))

    with pytest.raises(ValueError, match='quaternion'):
        radec_to_spacecraft(0.0, 45.0, np.array(1.0))

    quat = np.array([0.0, 0.0, 0.0, 1.0])
    az, zen = radec_to_spacecraft(0.0, 30.0, quat, deg=True)
    assert 0.0 <= az < 360.0
    ra, _ = spacecraft_to_radec(360.0 - 1e-16, zen, quat, deg=True)
    assert 0.0 <= ra < 360.0
