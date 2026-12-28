"""MET/UTC conversion utilities for X-ray and gamma-ray astronomy missions.

Provides bidirectional conversion between Mission Elapsed Time (MET) and UTC
for HXMT, Fermi, GECAM, GRID, EP, LEIA, and Swift. Each mission defines its
own reference epoch and timescale; refer to the individual function pairs for
details.
"""

from astropy.io import fits
from astropy.time import Time, TimeDelta
import numpy as np

# SI units: m^3 kg^-1 s^-2
_GRAVITATIONAL_CONST = 6.67428e-11
_EARTH_MASS_KG = 5.9722e24
_MISSION_UTC_EPOCHS = {
    'hxmt': '2012-01-01T00:00:00.000',
    'fermi': '2001-01-01T00:00:00.00',
    'gecam': '2019-01-01T00:00:00.000',
    'ep': '2020-01-01T00:00:00.000',
    'leia': '2021-01-01T00:00:00.000',
}


def _met_to_utc(met, mission):
    """Convert mission elapsed seconds to an ISO UTC string using a UTC reference epoch."""

    ref_utc = Time(_MISSION_UTC_EPOCHS[mission], format='isot', scale='utc')

    return (ref_utc + TimeDelta(met, format='sec')).value


def _utc_to_met(utc, mission, utc_format='isot'):
    """Convert a UTC timestamp to mission elapsed seconds relative to a UTC reference epoch."""

    ref_utc = Time(_MISSION_UTC_EPOCHS[mission], format='isot', scale='utc')
    now_utc = Time(utc, format=utc_format, scale='utc')

    return (now_utc - ref_utc).sec


def hxmt_met_to_utc(met):
    """Convert HXMT Mission Elapsed Time (MET) to UTC.

    The HXMT MET epoch is 2012-01-01T00:00:00 UTC.  The
    ``hxmt_met_to_utc`` / ``hxmt_utc_to_met`` pair handles all HXMT
    time-system bookkeeping including leap seconds via Astropy UTC scale.

    Args:
        met: float, MET in seconds since 2012-01-01T00:00:00 UTC.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return _met_to_utc(met, 'hxmt')


def hxmt_utc_to_met(utc, format='isot'):
    """Convert UTC time to HXMT Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        HXMT MET in seconds since 2012-01-01T00:00:00 UTC.
    """

    return _utc_to_met(utc, 'hxmt', utc_format=format)


def fermi_met_to_utc(met):
    """Convert Fermi Mission Elapsed Time (MET) to UTC.

    The Fermi MET epoch is 2001-01-01T00:00:00 UTC.  The
    ``fermi_met_to_utc`` / ``fermi_utc_to_met`` pair handles all Fermi
    time-system bookkeeping.

    Args:
        met: float, Fermi MET in seconds since 2001-01-01T00:00:00 UTC.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return _met_to_utc(met, 'fermi')


def fermi_utc_to_met(utc, format='isot'):
    """Convert UTC time to Fermi Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        Fermi MET in seconds since 2001-01-01T00:00:00 UTC.
    """

    return _utc_to_met(utc, 'fermi', utc_format=format)


def fermi_utc_goback(utc, poshist_file):
    r"""Return the UTC time approximately 30 orbital periods before ``utc``.

    Computes the Fermi orbital period from spacecraft position vectors stored
    in ``poshist_file`` using Kepler's third law
    (:math:`T = 2\\pi\\sqrt{r^3 / (GM)}`), then subtracts 30 periods from the
    input time.

    Args:
        utc: str, UTC time in ISO format (YYYY-MM-DDTHH:MM:SS).
        poshist_file: str, path to the Fermi position history FITS file
            containing ``POS_X``, ``POS_Y``, and ``POS_Z`` columns in metres.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS) that is ~30
        orbital periods before ``utc``.
    """

    with fits.open(poshist_file) as hdul:
        poshist = hdul[1].data
        n_samples = np.size(poshist)

        pos = np.zeros((n_samples, 3), float)
        pos[:, 0] = poshist['POS_X']
        pos[:, 1] = poshist['POS_Y']
        pos[:, 2] = poshist['POS_Z']

    orbit_radius = np.sqrt(np.sum(pos**2.0, axis=1))
    mean_radius = np.average(orbit_radius)
    period = 2.0 * np.pi * np.sqrt(mean_radius**3.0 / (_GRAVITATIONAL_CONST * _EARTH_MASS_KG))

    ref_time = Time(utc, scale='utc', format='isot')
    goback_utc = (ref_time - TimeDelta(period * 30, format='sec')).value

    return goback_utc


def gecam_met_to_utc(met):
    """Convert GECAM Mission Elapsed Time (MET) to UTC.

    The GECAM MET epoch is 2019-01-01T00:00:00 UTC.  The
    ``gecam_met_to_utc`` / ``gecam_utc_to_met`` pair handles all GECAM
    time-system bookkeeping including leap seconds via Astropy UTC scale.

    Args:
        met: float, GECAM MET in seconds since 2019-01-01T00:00:00 UTC.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return _met_to_utc(met, 'gecam')


def gecam_utc_to_met(utc, format='isot'):
    """Convert UTC time to GECAM Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        GECAM MET in seconds since 2019-01-01T00:00:00 UTC.
    """

    return _utc_to_met(utc, 'gecam', utc_format=format)


def grid_met_to_utc(met):
    """Convert GRID Mission Elapsed Time (MET) to UTC.

    The GRID MET is Unix time (seconds since 1970-01-01T00:00:00 UTC).  The
    ``grid_met_to_utc`` / ``grid_utc_to_met`` pair handles all GRID
    time-system bookkeeping.

    Args:
        met: float, GRID MET as a Unix timestamp in seconds.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return Time(met, scale='utc', format='unix').to_value('isot')


def grid_utc_to_met(utc, format='isot'):
    """Convert UTC time to GRID Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        GRID MET as a Unix timestamp in seconds.
    """

    return Time(utc, scale='utc', format=format).to_value('unix')


def ep_met_to_utc(met):
    """Convert EP Mission Elapsed Time (MET) to UTC.

    The EP MET epoch is 2020-01-01T00:00:00 UTC.  The
    ``ep_met_to_utc`` / ``ep_utc_to_met`` pair handles all EP
    time-system bookkeeping.

    Args:
        met: float, EP MET in seconds since 2020-01-01T00:00:00 UTC.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return _met_to_utc(met, 'ep')


def ep_utc_to_met(utc, format='isot'):
    """Convert UTC time to EP Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        EP MET in seconds since 2020-01-01T00:00:00 UTC.
    """

    return _utc_to_met(utc, 'ep', utc_format=format)


def leia_met_to_utc(met):
    """Convert LEIA Mission Elapsed Time (MET) to UTC.

    The LEIA MET epoch is 2021-01-01T00:00:00 UTC.  The
    ``leia_met_to_utc`` / ``leia_utc_to_met`` pair handles all LEIA
    time-system bookkeeping.

    Args:
        met: float, LEIA MET in seconds since 2021-01-01T00:00:00 UTC.

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    return _met_to_utc(met, 'leia')


def leia_utc_to_met(utc, format='isot'):
    """Convert UTC time to LEIA Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        LEIA MET in seconds since 2021-01-01T00:00:00 UTC.
    """

    return _utc_to_met(utc, 'leia', utc_format=format)


def swift_met_to_utc(met, utcf):
    """Convert Swift Mission Elapsed Time (MET) to UTC.

    Uses uniform 86400-second calendar arithmetic from 2001-01-01T00:00:00
    (via Astropy ``scale='tt'`` without extra leap-second insertion) because
    Swift's ``utcf`` (``UTCFINIT``) already incorporates the leap-second and
    clock-drift offset between Swift MET and UTC.

    Args:
        met: float, Swift MET in seconds.
        utcf: float, UTC correction factor in seconds (from the FITS header
            keyword ``UTCFINIT`` or equivalent).

    Returns:
        UTC time string in ISO format (YYYY-MM-DDTHH:MM:SS).
    """

    dt = TimeDelta(met + utcf, format='sec')
    ref_tt = Time('2001-01-01T00:00:00.00', scale='tt', format='isot')
    now_utc = (ref_tt + dt).value

    return now_utc


def swift_utc_to_met(utc, utcf, format='isot'):
    """Convert UTC time to Swift Mission Elapsed Time (MET).

    Args:
        utc: str, UTC time string (YYYY-MM-DDTHH:MM:SS).
        utcf: float, UTC correction factor in seconds.
        format: str, ``astropy.time`` format of ``utc``. Default is ``'isot'``.

    Returns:
        Swift MET in seconds since 2001-01-01T00:00:00 TT.
    """

    ref_tt = Time('2001-01-01T00:00:00.00', scale='tt', format='isot')
    now_utc = Time(utc, scale='tt', format=format)
    met = (now_utc - ref_tt).sec - utcf

    return met
