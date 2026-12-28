"""Fermi/GBM spacecraft geometry backed by position-history FITS files.

Provides ``gbmGeometry``, which reads one or more GBM position-history
(poshist) FITS files, stacks them into a single timeline, and exposes
spline-interpolated spacecraft state -- quaternion, GCRS/ITRS position,
velocity, angular velocity, Earth angular radius, geocenter direction,
and Sun/SAA flag -- evaluated at arbitrary Mission Elapsed Time (MET)
values.
"""

import os
import warnings

from astropy import table, units as u
from astropy.coordinates import angular_separation, get_sun
from astropy.io import fits
from astropy.time import Time
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation, Slerp

from ..data.retrieve import gbmRetrieve
from ..util.coord import (
    calc_earth_angular_radius,
    calc_mcilwain_l,
    gcrs_to_itrs,
    get_geocenter_radec,
    radec_to_spacecraft,
    spacecraft_to_radec,
)
from ..util.data import split_bool_mask
from ..util.time import fermi_met_to_utc
from ..util.tools import clear_memoized_property, memoized_property
from .detector import gbmDetector


class gbmGeometry:
    """Read GBM position-history FITS files and provide interpolated spacecraft state.

    Parses the ``GLAST POS HIST`` extension from one or more poshist files,
    merges and deduplicates the timeline, and builds SLERP attitude
    interpolators alongside cubic B-spline interpolators for Cartesian GCRS
    position, velocity, and angular velocity.  Geodetic ITRS coordinates,
    Earth angular radius, and geocenter direction are derived on demand from
    the interpolated Cartesian coordinates, while Sun visibility and SAA
    flags use nearest-neighbor step lookup.
    """

    def __init__(self, file):
        """Initialize by reading one or more poshist FITS files.

        Args:
            file: Path string or list of path strings pointing to GBM
                position-history FITS files.  When a list is given, the
                files are stacked and deduplicated before interpolation.
        """

        self._file = file

        self._read()

    @staticmethod
    def _normalize_quaternions(quats):
        """Unit-normalize spacecraft quaternions and enforce sign continuity along time."""

        quat = np.asarray(quats, dtype=float).copy()
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
            raise ValueError('poshist contains invalid zero-norm or non-finite quaternions')
        quat /= norms

        # enforce sign continuity along the timeline so q -> -q flips never
        # introduce spurious 180-degree rotations
        if len(quat) > 1:
            dots = np.einsum('ij,ij->i', quat[:-1], quat[1:])
            flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
            quat[1:] *= flips[:, None]

        return quat

    def _read(self, file_arg=None):
        """Load poshist tables and build interpolators before mutating instance state."""

        target = self._file if file_arg is None else file_arg
        if isinstance(target, str):
            files = [target]
        elif isinstance(target, (list, tuple)):
            files = [fpath for fpath in target if fpath is not None]
        else:
            raise TypeError('file must be a path string or a sequence of path strings')

        if not files:
            raise ValueError('file list cannot be empty')
        files = list(files)

        poshist_list = []
        for fpath in files:
            with fits.open(fpath) as hdu:
                poshist = table.Table.read(hdu['GLAST POS HIST'])
            poshist_list.append(poshist)

        poshist = (
            table.vstack(poshist_list, metadata_conflicts='silent')
            if len(poshist_list) > 1
            else poshist_list[0]
        )
        poshist = table.unique(poshist, keys=['SCLK_UTC'])
        poshist.sort('SCLK_UTC')

        met = np.asarray(poshist['SCLK_UTC'], dtype=float)
        if len(met) < 2:
            raise ValueError('poshist must contain at least 2 unique time samples')

        k_spline = min(3, len(met) - 1)

        raw_quat = np.column_stack(
            (poshist['QSJ_1'], poshist['QSJ_2'], poshist['QSJ_3'], poshist['QSJ_4'])
        )
        quaternion = self._normalize_quaternions(raw_quat)
        slerp = Slerp(met, Rotation.from_quat(quaternion))

        coords_gcrs = np.column_stack(
            (poshist['POS_X'], poshist['POS_Y'], poshist['POS_Z'])
        ).astype(float)
        coords_gcrs_interp = make_interp_spline(met, coords_gcrs, k=k_spline, axis=0)

        vel = np.column_stack((poshist['VEL_X'], poshist['VEL_Y'], poshist['VEL_Z'])).astype(float)
        vel_interp = make_interp_spline(met, vel, k=k_spline, axis=0)

        angvel = np.column_stack((poshist['WSJ_1'], poshist['WSJ_2'], poshist['WSJ_3'])).astype(
            float
        )
        angvel_interp = make_interp_spline(met, angvel, k=k_spline, axis=0)

        sun_visible = np.asarray((poshist['FLAGS'] == 1) | (poshist['FLAGS'] == 3), dtype=bool)
        saa_passage = np.asarray((poshist['FLAGS'] == 2) | (poshist['FLAGS'] == 3), dtype=bool)

        gti = split_bool_mask(saa_passage, met, selection_value=False)
        sun_occulted = split_bool_mask(sun_visible, met, selection_value=False)

        # commit validated state and clear caches atomically only after loading succeeds
        clear_memoized_property(self)
        self._file = files
        self._poshist = poshist
        self._met = met
        self._quaternion = quaternion
        self._slerp = slerp
        self._coords_gcrs = coords_gcrs
        self._coords_gcrs_interp = coords_gcrs_interp
        self._vel = vel
        self._vel_interp = vel_interp
        self._angvel = angvel
        self._angvel_interp = angvel_interp
        self._sun_visible = sun_visible
        self._saa_passage = saa_passage
        self._gti = gti
        self._sun_occulted = sun_occulted

    @classmethod
    def from_utc(cls, utc, t1=-200, t2=500, datapath=None):
        """Construct a ``gbmGeometry`` by downloading the poshist for a UTC time.

        Retrieves only the GBM position-history file via ``gbmRetrieve``
        (with ``skip_tte=True``), covering ``[utc + t1, utc + t2]`` seconds
        around the trigger time.

        Args:
            utc: UTC trigger time string in ISO 8601 format
                (e.g. ``'2017-08-17T12:41:04'``).
            t1: Start offset in seconds relative to ``utc``.  Defaults to
                ``-200``.
            t2: End offset in seconds relative to ``utc``.  Defaults to
                ``500``.
            datapath: Local directory for retrieved files, or ``None`` to
                use the default retrieval path.

        Returns:
            A ``gbmGeometry`` instance initialised from the downloaded
            poshist file.

        Raises:
            FileNotFoundError: If the retrieval returns no valid poshist file.
        """

        rtv = gbmRetrieve.from_utc(utc=utc, t1=t1, t2=t2, datapath=datapath, skip_tte=True)

        poshist_file = [fpath for fpath in rtv.rtv_res['poshist'] if fpath is not None]

        if not poshist_file:
            raise FileNotFoundError('no retrieved poshist file')

        return cls(poshist_file)

    @property
    def file(self):

        return self._file

    @file.setter
    def file(self, new_file):

        self._read(new_file)

    @property
    def poshist(self):

        return self._poshist

    @property
    def telescope(self):

        return 'GLAST'

    @property
    def met(self):

        return self._met

    @memoized_property()
    def utc(self):
        """Return the full-timeline UTC timestamps corresponding to :attr:`met`."""

        return fermi_met_to_utc(self._met)

    @property
    def quaternion(self):

        return self._quaternion

    @property
    def coords_gcrs(self):

        return self._coords_gcrs

    @memoized_property()
    def coords_itrs(self):
        """Return full-timeline geodetic ``[lat (deg), lon (deg), alt (km)]``."""

        return gcrs_to_itrs(self._coords_gcrs, self.utc)

    @memoized_property()
    def earth_angular_radius(self):
        """Return full-timeline Earth angular radius in degrees."""

        return calc_earth_angular_radius(self.coords_itrs[:, 2])

    @memoized_property()
    def geocenter_radec(self):
        """Return full-timeline geocenter ``[RA, Dec]`` in degrees."""

        return get_geocenter_radec(self._coords_gcrs)

    @property
    def vel(self):

        return self._vel

    @property
    def angvel(self):

        return self._angvel

    @property
    def sun_visible(self):

        return self._sun_visible

    @property
    def saa_passage(self):

        return self._saa_passage

    @property
    def gti(self):

        return self._gti

    @property
    def sun_occulted(self):

        return self._sun_occulted

    def _validate_met(self, met):
        """Validate query MET values against poshist coverage with MET-scaled ULP tolerance."""

        met_arr = np.asarray(met, dtype=float)
        is_scalar = met_arr.ndim == 0
        met_query = np.atleast_1d(met_arr)

        if not np.all(np.isfinite(met_query)):
            raise ValueError('met values must be finite')

        t_min = float(self._met[0])
        t_max = float(self._met[-1])
        ulp_tol = float(16.0 * np.spacing(max(abs(t_min), abs(t_max), 1.0)))
        tol = max(1e-9 * max(1.0, abs(t_max - t_min)), ulp_tol)
        if np.any(met_query < t_min - tol) or np.any(met_query > t_max + tol):
            raise ValueError(f'met is outside poshist coverage [{t_min}, {t_max}]')

        met_query = np.clip(met_query, t_min, t_max)

        return met_query, is_scalar

    def get_quaternion(self, met):
        """Return the SLERP-interpolated spacecraft attitude quaternion at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Unit quaternion array of shape ``(4,)`` for scalar input or
            ``(N, 4)`` for array input, with components
            ``[q1, q2, q3, q4]``.
        """

        met_query, is_scalar = self._validate_met(met)
        quat = self._slerp(met_query).as_quat()

        return quat[0] if is_scalar else quat

    def get_coords_gcrs(self, met):
        """Return the interpolated spacecraft position in the GCRS frame at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Position array of shape ``(3,)`` for scalar input or ``(N, 3)``
            for array input, with Cartesian components ``[X, Y, Z]`` in
            metres.
        """

        met_query, is_scalar = self._validate_met(met)
        pos = self._coords_gcrs_interp(met_query)

        return pos[0] if is_scalar else pos

    def get_coords_itrs(self, met):
        """Return the spacecraft geodetic position in the ITRS frame at ``met``.

        Interpolates smooth Cartesian GCRS coordinates and transforms on
        demand to geodetic coordinates, avoiding 180-degree longitude
        wrap-around spline artifacts.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Geodetic coordinate array of shape ``(3,)`` for scalar input or
            ``(N, 3)`` for array input, containing
            ``[latitude (deg), longitude (deg), altitude (km)]``.
        """

        met_query, is_scalar = self._validate_met(met)
        coords_gcrs = self._coords_gcrs_interp(met_query)
        utc = fermi_met_to_utc(met_query[0] if is_scalar else met_query)
        pos_in = coords_gcrs[0] if is_scalar else coords_gcrs

        return gcrs_to_itrs(pos_in, utc)

    def get_earth_angular_radius(self, met):
        """Return the angular radius of Earth as seen from the spacecraft at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Angular radius in degrees, scalar for scalar input or array of
            shape ``(N,)`` for array input.
        """

        coords_itrs = self.get_coords_itrs(met)
        alt = coords_itrs[2] if coords_itrs.ndim == 1 else coords_itrs[:, 2]

        return calc_earth_angular_radius(alt)

    def get_geocenter_radec(self, met):
        """Return the geocenter direction in sky coordinates at ``met``.

        Derived directly from the interpolated Cartesian GCRS position to
        avoid 0/360-degree RA wrap-around spline artifacts.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Array of shape ``(2,)`` for scalar input or ``(N, 2)`` for array
            input, containing ``[RA, Dec]`` of the geocenter in degrees.
        """

        coords_gcrs = self.get_coords_gcrs(met)

        return get_geocenter_radec(coords_gcrs)

    def get_vel(self, met):
        """Return the interpolated spacecraft velocity vector at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Velocity array of shape ``(3,)`` for scalar input or ``(N, 3)``
            for array input, with Cartesian components ``[Vx, Vy, Vz]`` in
            metres per second.
        """

        met_query, is_scalar = self._validate_met(met)
        vel = self._vel_interp(met_query)

        return vel[0] if is_scalar else vel

    def get_angvel(self, met):
        """Return the interpolated spacecraft angular velocity vector at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Angular velocity array of shape ``(3,)`` for scalar input or
            ``(N, 3)`` for array input, with components
            ``[wx, wy, wz]`` in radians per second.
        """

        met_query, is_scalar = self._validate_met(met)
        angvel = self._angvel_interp(met_query)

        return angvel[0] if is_scalar else angvel

    def get_sun_location(self, met):
        """Return the Sun's sky coordinates (RA, Dec) at ``met``.

        Computes the Sun position via ``astropy.coordinates.get_sun`` after
        converting ``met`` to UTC.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            A tuple ``(ra, dec)`` of the Sun's right ascension and
            declination in degrees.
        """

        utc = fermi_met_to_utc(met)
        utc = Time(utc, scale='utc', format='isot')

        sun = get_sun(utc)

        return sun.ra.degree, sun.dec.degree

    def _lookup_nearest_flag(self, flags, met):
        """Evaluate a boolean timeline flag at ``met`` via nearest-neighbor step lookup."""

        met_query, is_scalar = self._validate_met(met)
        idx = np.searchsorted(self._met, met_query, side='left')
        idx_hi = np.clip(idx, 0, len(self._met) - 1)
        idx_lo = np.clip(idx - 1, 0, len(self._met) - 1)
        use_lo = np.abs(met_query - self._met[idx_lo]) <= np.abs(self._met[idx_hi] - met_query)
        nearest = np.where(use_lo, idx_lo, idx_hi)
        matched_flags = flags[nearest]

        return bool(matched_flags[0]) if is_scalar else matched_flags

    def get_sun_visible(self, met):
        """Return whether the Sun is visible (not occulted) at ``met``.

        Evaluates the nearest-sample Sun-visibility flag derived from the
        poshist ``FLAGS`` column.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Boolean scalar or array; ``True`` when the Sun is not occulted.
        """

        return self._lookup_nearest_flag(self._sun_visible, met)

    def get_saa_passage(self, met):
        """Return whether the spacecraft is in the South Atlantic Anomaly at ``met``.

        Evaluates the nearest-sample SAA flag derived from the poshist
        ``FLAGS`` column.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Boolean scalar or array; ``True`` when the spacecraft is inside
            the SAA.
        """

        return self._lookup_nearest_flag(self._saa_passage, met)

    def get_mcilwain_l(self, met):
        """Return the McIlwain L-shell parameter at the spacecraft position at ``met``.

        Args:
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            McIlwain L value as a scalar or array, dimensionless.
        """

        coords_itrs = self.get_coords_itrs(met)

        if coords_itrs.ndim == 1:
            return calc_mcilwain_l(coords_itrs[0], coords_itrs[1])
        return calc_mcilwain_l(coords_itrs[:, 0], coords_itrs[:, 1])

    def get_mcilwaine_l(self, met):
        """Deprecated alias for :meth:`get_mcilwain_l`."""

        warnings.warn(
            'get_mcilwaine_l is deprecated; use get_mcilwain_l instead',
            DeprecationWarning,
            stacklevel=2,
        )

        return self.get_mcilwain_l(met)

    def to_fermi_frame(self, ra, dec, met):
        """Convert sky coordinates to spacecraft azimuth and zenith at ``met``.

        Args:
            ra: Right ascension of the sky position in degrees.
            dec: Declination of the sky position in degrees.
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            A tuple ``(az, zen)`` of azimuth and zenith angles in the
            spacecraft body frame, in degrees.
        """

        quat = self.get_quaternion(met)
        az, zen = radec_to_spacecraft(ra, dec, quat, deg=True)

        return az, zen

    def to_sky_frame(self, az, zen, met):
        """Convert spacecraft body-frame coordinates to sky (RA, Dec) at ``met``.

        Args:
            az: Azimuth angle in the spacecraft body frame, in degrees.
            zen: Zenith angle in the spacecraft body frame, in degrees.
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            A tuple ``(ra, dec)`` of right ascension and declination in
            degrees.
        """

        quat = self.get_quaternion(met)
        ra, dec = spacecraft_to_radec(az, zen, quat, deg=True)

        return ra, dec

    def get_location_visible(self, ra, dec, met):
        """Check whether sky position(s) are above the Earth limb at ``met``.

        Computes the angular separation between ``(ra, dec)`` and the
        geocenter, then compares it to the Earth angular radius.

        Args:
            ra: Right ascension of the target position(s) in degrees,
                scalar or array-like.
            dec: Declination of the target position(s) in degrees,
                scalar or array-like.
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Boolean scalar when ``ra``, ``dec``, and ``met`` are all
            scalar; otherwise a boolean array matching the broadcasted
            input shape. ``True`` when the position is not occulted by
            Earth.
        """

        ra_arr = np.asarray(ra, dtype=float)
        dec_arr = np.asarray(dec, dtype=float)
        geo = self.get_geocenter_radec(met)
        earth_radius = self.get_earth_angular_radius(met)

        if geo.ndim == 1:
            geo_ra, geo_dec = geo[0], geo[1]
        else:
            geo_ra, geo_dec = geo[:, 0], geo[:, 1]

        separation = angular_separation(
            ra_arr * u.deg, dec_arr * u.deg, geo_ra * u.deg, geo_dec * u.deg
        ).to_value(u.deg)

        visible = separation > earth_radius

        if ra_arr.ndim == 0 and dec_arr.ndim == 0 and geo.ndim == 1:
            return bool(visible)

        return visible

    def get_detector_pointing(self, det, met):
        """Return the sky coordinates of a detector boresight at ``met``.

        Looks up the spacecraft body-frame azimuth and zenith of ``det``
        and converts them to equatorial coordinates using the interpolated
        quaternion.

        Args:
            det: Detector short name string (e.g. ``'n0'``, ``'b1'``).
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            A tuple ``(ra, dec)`` of the detector boresight right ascension
            and declination in degrees.
        """

        detector = gbmDetector.from_name(det)
        det_az, det_zen = detector.azimuth, detector.zenith
        det_ra, det_dec = self.to_sky_frame(det_az, det_zen, met)

        return det_ra, det_dec

    def get_detector_angle(self, ra, dec, det, met):
        """Return the angular separation between a sky position and a detector boresight.

        Args:
            ra: Right ascension of the target position in degrees.
            dec: Declination of the target position in degrees.
            det: Detector short name string (e.g. ``'n0'``, ``'b1'``).
            met: Mission Elapsed Time in seconds, scalar or array-like.

        Returns:
            Angular separation in degrees, scalar or array matching the
            shape of ``met``.
        """

        det_ra, det_dec = self.get_detector_pointing(det, met)

        angle = angular_separation(
            ra * u.deg, dec * u.deg, det_ra * u.deg, det_dec * u.deg
        ).to_value(u.deg)

        return angle

    def extract_skymap(self, met, ra=None, dec=None, savepath='./geometry'):
        """Generate and save a full-sky map PDF for the spacecraft state at ``met``.

        Renders Earth occultation, Sun position, Galactic plane, and all
        detector pointings onto a sky map.  An optional source marker is
        added when both ``ra`` and ``dec`` are provided.  The output PDF is
        written to ``savepath/sky_map_poshist.pdf``.

        Args:
            met: Mission Elapsed Time in seconds at which the map is
                evaluated.
            ra: Right ascension of an optional source marker, in degrees.
                Ignored when ``dec`` is ``None``.
            dec: Declination of an optional source marker, in degrees.
                Ignored when ``ra`` is ``None``.
            savepath: Directory path where the PDF is saved.  Created if it
                does not already exist.  Defaults to ``'./geometry'``.
        """

        from .skymap import gbmSkyMap

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        skymap = gbmSkyMap()
        skymap.plot_earth(self, met)
        skymap.plot_sun(self, met)
        skymap.plot_galactic()
        skymap.plot_all_detectors(self, met)

        if ra is not None and dec is not None:
            skymap.add_source(ra, dec)

        skymap.save(savepath + '/sky_map_poshist.pdf')
